#!/bin/sh
# =============================================================================
# scripts/run-turbo-quant-tests.sh — build + run the standalone TurboQuant
# codec test (tests/test-turbo-quant.c), with an optional thread-sanitizer
# pass, as reproducible MT-safety evidence (hardening plan Action 3).
#
# WHAT IT DOES
# ------------
# 1. Builds the test binary. Two build lines exist for this test (see the
#    header comment in tests/test-turbo-quant.c):
#      a. the full object-list line linking against a matching `make` build
#         (in-tree *.o files) — only usable when those objects exist;
#      b. a minimal SOURCE closure compiled from scratch, which is what this
#         script always builds (it works from a fresh checkout on Linux
#         without make, cmake, or any prebuilt objects, and — crucially for
#         --tsan — guarantees every TU holding turbo lazy state is
#         instrumented):
#           tests/test-turbo-quant.c
#           ggml/src/ggml.c                 ggml/src/ggml-quants.c
#           ggml/src/ggml-turbo-quant.c     ggml/src/ggml-threading.cpp
#           ggml/src/ggml-backend.cpp       ggml/src/ggml-backend-meta.cpp
#           ggml/src/ggml-alloc.c
#         linked with -lm -pthread -lstdc++ (+ the fork's standard ggml
#         defines). Closure verified: zero undefined references; the default
#         run produces identical results to the full-object link.
# 2. Runs the gating modes: default (serial suite incl. determinism +
#    already-primed MT) and --primed-mt. Any failure => non-zero exit.
# 3. With --tsan: additionally builds a -fsanitize=thread instrumented binary
#    (-O1 -g, separate output) and runs:
#         --primed-mt   GATING — must exit 0 AND print zero
#                       "WARNING: ThreadSanitizer" lines (after explicit
#                       priming there must be no race).
#         --cold-mt     REPORT-ONLY — races are EXPECTED (the very first
#                       codec call in the process is concurrent; the fix
#                       would have to land in the byte-identical codec file,
#                       which is refused per plan D4 / DECISIONS #12). The
#                       sanitizer output is printed for the record and does
#                       NOT affect the script's exit code.
#
# TSAN RUNTIME NOTE (graceful degradation): some distros ship a broken GCC
# tsan setup — /usr/lib/gcc/*/libtsan.so is a linker script pointing at a
# libtsan.so.2.0.0 that does not exist. The script probes tsan with a trivial
# threaded program; if linking fails it searches common locations for a usable
# libtsan.so.2.0.0 (e.g. a flatpak/freedesktop runtime), symlinks it into the
# build dir with -L/-rpath, and retries. If no tsan runtime can be found at
# all, the script prints a clear SKIP message and continues with the non-tsan
# gates only — the tsan evidence is then reported as SKIPPED, not FAILED.
#
# HOW TO RUN
# ----------
#   sh scripts/run-turbo-quant-tests.sh           # plain gates only
#   sh scripts/run-turbo-quant-tests.sh --tsan    # gates + tsan runs
#   Build dir: build-turbo-tests/ (gitignored via build*/).
#
# Exit status: 0 = PASS (all gating runs green), 1 = gating failure,
# 2 = usage/build-environment error (missing compiler/sources).
# =============================================================================

set -u

SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
ROOT=$(CDPATH= cd -- "$SCRIPT_DIR/.." && pwd)

usage() {
    echo "usage: $0 [--tsan]" >&2
    exit 2
}

DO_TSAN=0
while [ $# -gt 0 ]; do
    case "$1" in
        --tsan) DO_TSAN=1 ;;
        -h|--help) usage ;;
        *) usage ;;
    esac
    shift
done

TEST_SRC="$ROOT/tests/test-turbo-quant.c"
if [ ! -f "$TEST_SRC" ]; then
    echo "ERROR: $TEST_SRC not found (run from a checkout of the fork)" >&2
    exit 2
fi

CC_BIN="${CC:-gcc}"
CXX_BIN="${CXX:-g++}"
for b in "$CC_BIN" "$CXX_BIN"; do
    if ! command -v "$b" >/dev/null 2>&1; then
        echo "ERROR: compiler '$b' not found; set CC/CXX and re-run" >&2
        exit 2
    fi
done

BUILD_DIR="$ROOT/build-turbo-tests"
mkdir -p "$BUILD_DIR"

# minimal source closure (see header)
CSRC="tests/test-turbo-quant.c ggml/src/ggml.c ggml/src/ggml-quants.c ggml/src/ggml-turbo-quant.c ggml/src/ggml-alloc.c"
CXXSRC="ggml/src/ggml-threading.cpp ggml/src/ggml-backend.cpp ggml/src/ggml-backend-meta.cpp"

for f in $CSRC $CXXSRC; do
    if [ ! -f "$ROOT/$f" ]; then
        echo "ERROR: closure source $f not found" >&2
        exit 2
    fi
done

# standard ggml defines used by this fork's Makefile (see CFLAGS there)
BASE_FLAGS="-fPIC -DLOG_DISABLE_LOGS -D_GNU_SOURCE -DGGML_USE_CPU -DGGML_USE_CPU_REPACK -DGGML_USE_RPC -DGGML_USE_LLAMAFILE -DNDEBUG -pthread -Wno-deprecated -Wno-deprecated-declarations"
INC="-I$ROOT -I$ROOT/ggml/include -I$ROOT/ggml/src -I$ROOT/ggml/src/ggml-cpu"

# compile_closure <obj-suffix> <extra-c-flags>
# Objects land in the build dir with the suffix between name and .o.
compile_closure() {
    suffix=$1
    extra=$2
    objs=""
    for f in $CSRC; do
        obj="$BUILD_DIR/$(basename "$f" .c)$suffix.o"
        echo "  CC  $f"
        if ! "$CC_BIN" $extra -std=c11 $BASE_FLAGS $INC -c "$ROOT/$f" -o "$obj"; then
            echo "ERROR: compile failed for $f" >&2
            return 1
        fi
        objs="$objs $obj"
    done
    for f in $CXXSRC; do
        obj="$BUILD_DIR/$(basename "$f" .cpp)$suffix.o"
        echo "  CXX $f"
        if ! "$CXX_BIN" $extra -std=c++17 $BASE_FLAGS $INC -c "$ROOT/$f" -o "$obj"; then
            echo "ERROR: compile failed for $f" >&2
            return 1
        fi
        objs="$objs $obj"
    done
    # stash the list for the link step
    CLOSURE_OBJS="$objs"
    return 0
}

tsan_link_flags() {
    # Extra -L/-rpath needed when we had to supply our own libtsan.
    if [ -n "$TSAN_LIB_DIR" ]; then
        echo "-L$TSAN_LIB_DIR -Wl,-rpath,$TSAN_LIB_DIR"
    fi
}

# locate a usable libtsan runtime if the toolchain's own is broken
TSAN_LIB_DIR=""
find_tsan_runtime() {
    cand=""
    # cheap candidate dirs first; -readable filter keeps unreadable trees quiet
    for d in /usr/lib64 /usr/lib /usr/lib/gcc/x86_64-redhat-linux \
             /var/lib/flatpak/runtime /home/leo/.local/share/flatpak/runtime; do
        [ -d "$d" ] || continue
        cand=$(find "$d" \
              \( -path '*/overlay.d/*' -o -path '*/extensions/*' \) -prune -o \
              -type f -name 'libtsan.so.2.0.0' -readable -print 2>/dev/null | head -1)
        [ -n "$cand" ] && break
    done
    if [ -n "$cand" ]; then
        TSAN_LIB_DIR="$BUILD_DIR/tsanlib"
        mkdir -p "$TSAN_LIB_DIR"
        ln -sf "$cand" "$TSAN_LIB_DIR/libtsan.so"
        ln -sf "$cand" "$TSAN_LIB_DIR/libtsan.so.2"
        ln -sf "$cand" "$TSAN_LIB_DIR/libtsan.so.2.0.0"
        echo "$cand"
    fi
}

# probe: can we build AND run a tiny threaded tsan binary?
# echoes OK / FAIL[:detail]
probe_tsan() {
    pdir="$BUILD_DIR/tsan-probe"
    mkdir -p "$pdir"
    # NOTE: the probe program must be RACE-FREE: tsan exits non-zero (66)
    # whenever it reports a race, so a deliberately racy probe would make a
    # fully functional tsan look "unavailable". Reading v only after join is
    # properly synchronized and keeps exit 0 under tsan.
    printf '#include <pthread.h>\n#include <stdio.h>\nstatic int v=0;\nstatic void*w(void*a){v++;return 0;}\nint main(void){pthread_t t;pthread_create(&t,0,w,0);pthread_join(t,0);printf("%%d\\n",v);return 0;}\n' > "$pdir/p.c"
    if "$CC_BIN" -O1 -g -fsanitize=thread $INC -pthread "$pdir/p.c" -o "$pdir/p" 2>"$pdir/p.err" && "$pdir/p" >/dev/null 2>&1; then
        echo OK
        return 0
    fi
    # try our own runtime
    found=$(find_tsan_runtime)
    if [ -n "$found" ]; then
        echo "note: toolchain tsan is broken; found runtime $found" >&2
        if "$CC_BIN" -O1 -g -fsanitize=thread $(tsan_link_flags) $INC -pthread "$pdir/p.c" -o "$pdir/p2" 2>"$pdir/p2.err" && "$pdir/p2" >/dev/null 2>&1; then
            echo OK
            return 0
        fi
    fi
    echo FAIL
    return 1
}

echo "=== Building test binary (minimal closure, -O2) ==="
if ! compile_closure "" "-O2"; then
    echo "BUILD FAILED"
    exit 1
fi
BIN="$BUILD_DIR/test-turbo-quant"
# shellcheck disable=SC2086
if ! "$CC_BIN" -O2 $CLOSURE_OBJS -o "$BIN" -lm -pthread -lstdc++; then
    echo "ERROR: link failed for plain build" >&2
    exit 1
fi
echo "  built: $BIN"
echo

gating_fail=0
tsan_status="not requested"

echo "=== Gate 1: default mode (serial suite + determinism + primed MT) ==="
if "$BIN"; then
    echo "  => PASS"
else
    rc=$?
    echo "  => FAIL (exit $rc)"
    gating_fail=1
fi
echo

echo "=== Gate 2: --primed-mt ==="
if "$BIN" --primed-mt; then
    echo "  => PASS"
else
    rc=$?
    echo "  => FAIL (exit $rc)"
    gating_fail=1
fi
echo

if [ "$DO_TSAN" -eq 1 ]; then
    echo "=== TSAN probe ==="
    probe=$(probe_tsan)
    echo "  tsan availability: $probe"
    if [ "$probe" = OK ]; then
        echo
        echo "=== Building tsan-instrumented binary (-O1 -g -fsanitize=thread) ==="
        if ! compile_closure "-tsan" "-O1 -g -fsanitize=thread $(tsan_link_flags)"; then
            echo "ERROR: tsan build failed" >&2
            exit 1
        fi
        TBIN="$BUILD_DIR/test-turbo-quant-tsan"
        # shellcheck disable=SC2086
        if ! "$CC_BIN" -O1 -g -fsanitize=thread $(tsan_link_flags) $INC $CLOSURE_OBJS -o "$TBIN" -lm -pthread -lstdc++; then
            echo "ERROR: link failed for tsan build" >&2
            exit 1
        fi
        echo "  built: $TBIN"
        echo

        echo "=== Gate 3 (tsan): --primed-mt — expect exit 0 and zero races ==="
        tlog="$BUILD_DIR/tsan-primed.log"
        "$TBIN" --primed-mt > "$tlog" 2>&1
        trc=$?
        nw=$(grep -c "WARNING: ThreadSanitizer" "$tlog" || true)
        nw=${nw:-0}
        if [ "$trc" -eq 0 ] && [ "$nw" -eq 0 ]; then
            echo "  => PASS (exit 0, $nw ThreadSanitizer warnings)"
            tsan_status="primed-mt: 0 races"
        else
            echo "  => FAIL (exit $trc, $nw ThreadSanitizer warnings); log:"
            sed 's/^/     /' "$tlog"
            gating_fail=1
            tsan_status="primed-mt: $nw races"
        fi
        echo

        echo "=== REPORT-ONLY (tsan): --cold-mt — races expected, never gates ==="
        clog="$BUILD_DIR/tsan-cold.log"
        "$TBIN" --cold-mt > "$clog" 2>&1
        crc=$?
        nc=$(grep -c "WARNING: ThreadSanitizer" "$clog" || true)
        nc=${nc:-0}
        echo "  exit=$crc (ignored per D4), $nc ThreadSanitizer warning(s) — captured below"
        sed 's/^/     /' "$clog"
        echo "  (also saved to $clog for the PR text)"
        tsan_status="$tsan_status; cold-mt: $nc races reported (report-only)"
        echo
    else
        echo "  SKIP: thread-sanitizer runtime unavailable on this system."
        echo "        Plain gates above still apply. To enable tsan, install"
        echo "        gcc's libtsan (e.g. 'libtsan' package) or run inside a"
        echo "        container/toolchain that ships one."
        tsan_status="SKIPPED (no tsan runtime)"
        echo
    fi
fi

echo "=================================================================="
if [ "$gating_fail" -eq 0 ]; then
    echo "FINAL: PASS  (tsan: $tsan_status)"
    exit 0
else
    echo "FINAL: FAIL  (tsan: $tsan_status)"
    exit 1
fi
