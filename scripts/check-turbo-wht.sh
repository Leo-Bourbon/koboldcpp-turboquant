#!/bin/sh
# =============================================================================
# scripts/check-turbo-wht.sh — TurboQuant WHT graph-block regression check
#
# NOTE: COMMITTED SOURCE-LEVEL GUARD. This script is part of the build: the
# Makefile runs it as a prerequisite of the llama.o unity object, so a dropped
# WHT block fails the build before any binary can ship. It complements the two
# runtime guards added in Phase 9 (2026-08-30):
#   G1 — llama_guard_turbo_wht_graph() in src/llama-model.cpp (graph-build counts)
#   G2 — llama_kv_check_turbo_rotation() in src/llama-kv-cache.cpp (rotation probe)
# This script adds a no-run-needed source check: it catches a dropped block at
# build time even if the broken binary is never executed.
#
# WHY THIS EXISTS
# ---------------
# 2026-08-19: an upstream merge of src/llama-graph.cpp SILENTLY DELETED the
# hand-maintained TurboQuant WHT blocks (garble-from-token-1 — un-rotated Q
# dotted with WHT-rotated K in the FA path = garbage). The fork's
# llama-graph.cpp carries a large diff vs upstream, so a future sync cannot
# `git apply` cleanly and could again drop these blocks without any compile
# error (the blocks are optional runtime paths gated on GGML_TYPE_TURBO*).
# This script turns the content-anchor rule into a runnable, repeatable check.
#
# WHAT IT CHECKS (markers re-recorded 2026-08-27 against this target tree)
# ------------------------------------------------------------------------
# The restored blocks in src/llama-graph.cpp, each pinned by a STABLE marker
# (function invocation form / unique comment), each expected to appear EXACTLY
# the recorded number of times:
#
#   1. `ggml_turbo_wht(ctx0, cur, 1,`                       = 1  (FA-path inverse WHT, ~line 2599)
#   2. `ggml_turbo_wht(ctx0, kqv, 1,`                       = 1  (non-FA inverse WHT, ~line 2677)
#   3. `TurboQuant: inverse WHT on FA output`               = 1  (FA inverse-WHT design comment, ~line 2589)
#   4. `TurboQuant: inverse WHT on attention output (non-FA path)` = 1 (non-FA inverse-WHT comment, ~line 2669)
#   5. `ggml_turbo_wht(ctx0, q, 0, 0,`                      = 2  (Q forward rotation: attn_kv ~line 2872
#                                                                + attn_kv_iswa ~line 3167)
#   6. `original V head_dim after inverse WHT`              = 2  (V head_dim unpadding: attn_kv ~line 2879
#                                                                + attn_kv_iswa ~line 3173)
#      (lowercase marker matches both "Extract original ..." and "extract original ...")
#
# NOTE on counting: llama-graph.cpp contains exactly 4 ggml_turbo_wht() call
# sites. The markers above check 4 call sites (marker 5 covers 2) plus 4
# comment-anchored blocks (markers 3, 4, 6×2) — catching every deleted hunk,
# including blocks with no ggml_turbo_wht call at all.
#
# SECONDARY CHECKS (src/llama-kv-cache.cpp)
# -----------------------------------------
#   - warn-only: rotation-matrix symbols (turbo_rotation / turbo_rotation_inv +
#     TURBO_ROTATION_R(T) tensor sets) must still exist.
#   - FAILING (since Phase 9): `llama_kv_init_turbo_rotation(` must occur EXACTLY 3
#     times = definition + ctor call + clear() refill call. A dropped refill is the
#     F2 failure class (2026-08-19 clear() garbage bug); the runtime probe G2 in
#     llama_kv_check_turbo_rotation() catches it at run time, but the entire
#     clear() tail — probe included — can only be caught at source level, which
#     is why this counter is a hard fail.
#     (the marker includes the '(' so the string mention inside the G2 error
#      message does not count)
#
# HOW TO RUN
# ----------
#   sh scripts/check-turbo-wht.sh          # from the repo root (or: bash scripts/check-turbo-wht.sh)
#   The Makefile also runs it automatically before rebuilding llama.o.
#
# Exit status: 0 = PASS (all markers at expected count), 1 = FAIL (any marker
# under/over-counted — shows which lines differ), 2 = usage/path error.
#
# MUST BE RE-RUN after ANY sync of src/llama-graph.cpp or src/llama-kv-cache.cpp.
# If line numbers in this file's comments drift after a sync, only the comments
# need updating — the markers are content-based, not line-based.
#
# If the tree adds/renames a WHT call site or block marker, update the marker
# and expected count here and re-record the baseline.
# =============================================================================

set -u

# Resolve repo root as the parent of this script's directory, so the check
# works from any CWD.
SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
ROOT=$(CDPATH= cd -- "$SCRIPT_DIR/.." && pwd)

GRAPH="$ROOT/src/llama-graph.cpp"
KVCACHE="$ROOT/src/llama-kv-cache.cpp"

fail=0

if [ ! -f "$GRAPH" ]; then
    echo "ERROR: $GRAPH not found (run from a checkout of the fork)" >&2
    exit 2
fi

# --- helper: grep marker, count, list lines ---------------------------------
# grep_marker <file> <fixed-string> <label> <expected-count>
grep_marker() {
    file=$1
    marker=$2
    label=$3
    expected=$4

    matches=$(grep -nF -- "$marker" "$file" 2>/dev/null || true)
    if [ -z "$matches" ]; then
        count=0
    else
        count=$(printf '%s\n' "$matches" | wc -l | tr -d ' ')
    fi

    rel=${file#"$ROOT"/}
    printf '  %-30s %-52s expect=%s found=%s\n' "$rel" "$label" "$expected" "$count"

    if [ "$count" -ne "$expected" ]; then
        echo "  !! MISMATCH (expected $expected, got $count)"
        if [ -n "$matches" ]; then
            printf '%s\n' "$matches" | sed 's/^/     present: /'
        else
            echo "     present: (none)"
        fi
        fail=1
    else
        if [ -n "$matches" ]; then
            printf '%s\n' "$matches" | sed 's/^/     line:   /'
        fi
    fi
}

echo "=== TurboQuant WHT graph-block regression check (src/llama-graph.cpp) ==="
echo

grep_marker "$GRAPH" 'ggml_turbo_wht(ctx0, cur, 1,'                            'FA-path inverse WHT call'                  1
grep_marker "$GRAPH" 'ggml_turbo_wht(ctx0, kqv, 1,'                           'non-FA inverse WHT call'                   1
grep_marker "$GRAPH" 'TurboQuant: inverse WHT on FA output'                   'FA inverse-WHT design comment'             1
grep_marker "$GRAPH" 'TurboQuant: inverse WHT on attention output (non-FA path)' 'non-FA inverse-WHT design comment'      1
grep_marker "$GRAPH" 'ggml_turbo_wht(ctx0, q, 0, 0,'                          'Q forward rotation call (kv+iswa)'         2
grep_marker "$GRAPH" 'original V head_dim after inverse WHT'                  'V head_dim unpadding block (kv+iswa)'      2
echo

# --- secondary: rotation-matrix init in llama-kv-cache.cpp -------------------
echo "=== Secondary: rotation-matrix init in src/llama-kv-cache.cpp ==="
if [ -f "$KVCACHE" ]; then
    warn=0
    for sym in turbo_rotation TURBO_ROTATION_R ggml_backend_tensor_set; do
        c=$(grep -cF -- "$sym" "$KVCACHE" 2>/dev/null || true)
        c=${c:-0}
        if [ "$c" -lt 1 ]; then
            echo "  WARNING: src/llama-kv-cache.cpp: no occurrences of '$sym' — rotation-matrix init may have been lost in a sync"
            warn=1
        else
            echo "  ok: '$sym' x$c"
        fi
    done
    [ "$warn" -eq 0 ] && echo "  (all warn-only symbols present)"
    # hard-fail counter (F2 guard): definition + ctor call + clear() refill call
    grep_marker "$KVCACHE" 'llama_kv_init_turbo_rotation(' 'rotation re-init (def + ctor + clear)' 3
else
    echo "  FAIL: src/llama-kv-cache.cpp not found"
    fail=1
fi
echo

# --- verdict -----------------------------------------------------------------
if [ "$fail" -eq 0 ]; then
    echo "PASS: all TurboQuant WHT graph blocks present in src/llama-graph.cpp"
    echo "      (baseline: 4 ggml_turbo_wht call sites + 4 comment-anchored blocks)"
    exit 0
else
    echo "FAIL: one or more WHT graph blocks are missing or duplicated."
    echo "      Likely an upstream sync dropped a hand-restored block (see 2026-08-19"
    echo "      garble-from-token-1 incident). Restore the block(s), then re-run"
    echo "      this script and the runtime guard (src/llama-model.cpp)."
    exit 1
fi
