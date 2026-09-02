/* TurboQuant codec round-trip + chunked-dequant invariant + determinism +
 * multi-threading test.
 *
 * Standalone test - deliberately NOT wired into the Makefile. Build and run
 * inside the distrobox build container from the repo root (objects must come
 * from a matching build, e.g. `make main LLAMA_PORTABLE=1`):
 *
 *   cc -O2 -I. -Iggml/include -Iggml/src -Iggml/src/ggml-cpu tests/test-turbo-quant.c \
 *     -Wl,--start-group ggml.o ggml-quants.o ggml-turbo-quant.o ggml-threading.o \
 *     ggml-backend.o ggml-backend-meta.o ggml-backend-reg_default.o ggml-alloc.o \
 *     ggml-cpu.o ggml-cpu-quants.o ggml-cpu-traits.o ggml-cpu-cpp.o ggml-vec.o \
 *     ggml-ops.o ggml-unops.o ggml-binops.o ggml-repack.o kcpp-quantmapper.o \
 *     kcpp-repackmapper.o ggml-rpc.o transport.o hash.o sgemm.o -Wl,--end-group \
 *     -o test-turbo-quant -lm -pthread -lstdc++
 *
 * The object list mirrors the main link line (this fork's ggml.o needs the
 * backend/rpc/repack-mapper objects for static linking).
 *
 * From a fresh checkout without a Makefile build, scripts/run-turbo-quant-tests.sh
 * compiles a minimal source closure instead: the test TU plus
 *   ggml/src/ggml.c  ggml/src/ggml-quants.c  ggml/src/ggml-turbo-quant.c
 *   ggml/src/ggml-threading.cpp  ggml/src/ggml-backend.cpp
 *   ggml/src/ggml-backend-meta.cpp  ggml/src/ggml-alloc.c
 * linked with -lm -pthread -lstdc++. That closure satisfies every symbol the
 * test and ggml.c's quantize path reach (verified: zero undefined refs).
 *
 * MODES (argv-selected; Linux-only, uses pthreads — the link line above
 * carries -pthread):
 *
 *   (no args)        default gating suite: tests 1-4 below (round-trip metrics +
 *                    chunk-boundary invariant), then test 5 (turbo2 round-trip
 *                    metrics), test 6 (determinism: quantize+dequantize the same
 *                    input twice, byte-compare), and test 7 primed variant
 *                    (multi-threaded round-trip — the serial phase has already
 *                    initialized the codec by then). Any failure in the gating
 *                    parts (chunk invariant, determinism, MT byte compare) sets
 *                    a non-zero exit; the round-trip metric tests print
 *                    MSE/cosine but never fail on quality.
 *
 *   --primed-mt      explicit-priming variant of test 7: the main thread primes
 *                    all codec lazy state with one quantize call through the
 *                    turbo4 entry (mirroring what the llama-side eager prime of
 *                    Action 2 / DECISIONS #12 does via ggml_quantize_chunk,
 *                    which the standalone binary bypasses), computes serial
 *                    reference outputs for a set of deterministic rows, then
 *                    releases N=min(8, online CPUs) threads from a
 *                    pthread_barrier to each quantize+dequantize its OWN
 *                    private copy of the inputs into private buffers. After
 *                    join, every thread's quantized bytes and dequantized
 *                    float bytes are byte-compared against the serial
 *                    reference; ANY mismatch = failure, exit non-zero. This
 *                    mode is the thread-sanitizer gate: after priming there
 *                    must be zero tsan reports (see the --tsan flag of
 *                    scripts/run-turbo-quant-tests.sh).
 *
 *   --cold-mt        REPORT-ONLY cold-start race demonstration. Identical
 *                    thread body as --primed-mt, but NO prior codec call in
 *                    the main thread: the very first codec call in the process
 *                    happens concurrently inside worker threads, racing on the
 *                    codec's unsynchronized lazy inits (turbo_init_rotation /
 *                    turbo_init_qjl / turbo_prng_state in ggml-turbo-quant.c —
 *                    the file that is byte-identical to the reference and must
 *                    stay untouched, master-plan DECISIONS row 7). Under tsan
 *                    this is EXPECTED to report data races; a non-tsan run may
 *                    or may not tear (races are UB — absence of tearing is not
 *                    proof of safety). This mode prints findings and ALWAYS
 *                    exits 0. It must never gate CI: gating would demand a
 *                    codec-file fix we refuse to make (plan D4).
 *
 * Run under tsan (separate instrumented binary; every TU holding turbo state
 * must be instrumented — the minimal closure above plus the test TU is
 * sufficient and is what the script builds):
 *
 *   cc -O1 -g -fsanitize=thread <same sources> -o test-turbo-quant-tsan -lm -pthread -lstdc++
 *   ./test-turbo-quant-tsan --primed-mt   # gate: expect exit 0, zero "WARNING: ThreadSanitizer" lines
 *   ./test-turbo-quant-tsan --cold-mt     # report-only: races expected, exit always 0
 */
#include "ggml.h"

#include <stdio.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <pthread.h>
#include <unistd.h>

extern void quantize_row_turbo3_0_ref(const float * x, void * y, long long k);
extern void dequantize_row_turbo3_0(const void * x, float * y, long long k);
extern void quantize_row_turbo4_0_ref(const float * x, void * y, long long k);
extern void dequantize_row_turbo4_0(const void * x, float * y, long long k);
extern void quantize_row_turbo2_0_ref(const float * x, void * y, long long k);
extern void dequantize_row_turbo2_0(const void * x, float * y, long long k);
extern void turbo_cpu_fwht_inverse(float * x, int group_size);

/* Must match GGML_TQ_DOT_CHUNK in ggml/src/ggml-cpu/ggml-cpu.c. */
#define TQ_DOT_CHUNK 256

/* Block-boundary invariant behind the chunked TurboQuant vec_dot kernels.
 *
 * ggml_vec_dot_{turbo,tq}_* stage their dequant through a fixed-size chunk
 * instead of a malloc'd whole-row buffer. That is only correct because every
 * TurboQuant row dequant is a pure per-block loop with no cross-block state:
 * dequantizing [0, k) in one call must be bit-identical to dequantizing it in
 * block-aligned pieces with the source pointer advanced by
 * (piece / blck_size) * type_size.
 *
 * This asserts exactly that, at row lengths that straddle the chunk size, so a
 * future row dequant that carries state across blocks -- or a wrong stride in
 * the vec_dot pointer advance -- fails here rather than silently corrupting a
 * CPU-offloaded matmul. */
static int check_chunked_dequant(enum ggml_type type, const char * name, int64_t k) {
    const struct ggml_type_traits * tr = ggml_get_type_traits(type);

    const int64_t blck = tr->blck_size;
    if (k % blck != 0) {
        printf("  %-9s k=%-5lld SKIP (not a whole number of blocks)\n", name, (long long) k);
        return 0;
    }

    float * src   = malloc((size_t) k * sizeof(float));
    void  * q     = malloc(ggml_row_size(type, k));
    float * whole = malloc((size_t) k * sizeof(float));
    float * piece = malloc((size_t) k * sizeof(float));

    for (int64_t i = 0; i < k; i++) {
        src[i] = sinf((float) i * 0.037f) * 3.0f;
    }
    ggml_quantize_chunk(type, src, q, 0, 1, k, NULL);

    tr->to_float(q, whole, k);

    const int64_t chunk = (TQ_DOT_CHUNK / blck) * blck;
    const char * p = (const char *) q;
    for (int64_t i = 0; i < k; i += chunk) {
        const int64_t nc = (chunk < k - i) ? chunk : (k - i);
        tr->to_float(p, piece + i, nc);
        p += (nc / blck) * tr->type_size;
    }

    int64_t bad = -1;
    for (int64_t i = 0; i < k; i++) {
        if (memcmp(&whole[i], &piece[i], sizeof(float)) != 0) {
            bad = i;
            break;
        }
    }

    if (bad >= 0) {
        printf("  %-9s k=%-5lld FAIL at [%lld]: whole=%.9g chunked=%.9g\n",
               name, (long long) k, (long long) bad,
               (double) whole[bad], (double) piece[bad]);
    } else {
        printf("  %-9s k=%-5lld ok (blck=%lld, chunk=%lld)\n",
               name, (long long) k, (long long) blck, (long long) chunk);
    }

    free(src);
    free(q);
    free(whole);
    free(piece);
    return bad >= 0 ? 1 : 0;
}

/* --------------------------------------------------------------------------
 * Shared helpers for the determinism + multi-threading tests
 *
 * Direct ref-call codecs. Outside the CPU SET_ROWS handler the relay global
 * turbo3_cpu_wht_group_size is untouched (its reset-to-0 fallback picks
 * group_size = 128 for k % 128 == 0), so every test row length below is a
 * multiple of the group size and results are reproducible without ever
 * writing the relay global. turbo4 additionally carries the lazy rotation /
 * QJL state; turbo2/turbo3 use only the fixed Hadamard WHT.
 * -------------------------------------------------------------------------- */

typedef void (*tq_quantize_fn)(const float * x, void * y, long long k);
typedef void (*tq_dequantize_fn)(const void * x, float * y, long long k);

/* Quantized byte size of one 128-element row per codec, from ggml-common.h:
 * turbo2 = 2 + 128/4 = 34 B; turbo3 = 2 + 32 + 16 = 50 B; turbo4 (4-bit) =
 * 2 + 64 = 66 B. All equal ggml_row_size(type, 128) (blck = 128). */
struct tq_codec {
    const char *       name;
    size_t             q_bytes;                                   /* quantized bytes per row */
    tq_quantize_fn     q;
    tq_dequantize_fn   d;
};

static const struct tq_codec TQ_CODECS[] = {
    { "turbo2", 34, quantize_row_turbo2_0_ref, dequantize_row_turbo2_0 },
    { "turbo3", 50, quantize_row_turbo3_0_ref, dequantize_row_turbo3_0 },
    { "turbo4", 66, quantize_row_turbo4_0_ref, dequantize_row_turbo4_0 },
};
#define TQ_N_CODECS ((int) (sizeof(TQ_CODECS) / sizeof(TQ_CODECS[0])))

#define TQ_D 128 /* row length = head_dim = QK for all turbo types */

/* Number of deterministic input rows shared by determinism/MT tests. */
#define TQ_ROWS 6

/* Fill a row with a reproducible pattern selected by seed: three distribution
 * families (sine / cosine / integer lattice) at seed-dependent scale, plus a
 * pure basis vector every sixth seed so an exact edge case is always among
 * the test rows. Same seed -> same bits, always. */
static void tq_fill_row(float * row, int seed) {
    if (seed % 6 == 0) {
        for (int i = 0; i < TQ_D; i++) row[i] = 0.0f;
        row[seed == 0 ? 0 : seed % TQ_D] = 1.0f;
        return;
    }
    const float scale = 1.0f + (float) (seed % 8);
    for (int i = 0; i < TQ_D; i++) {
        float v;
        switch (seed % 3) {
            case 0: v = sinf(0.037f * (i + 1) + 0.9f * seed); break;
            case 1: v = cosf(0.113f * (i - 64) - 1.7f * seed) * 5.0f; break;
            default: v = (((i * 37 + seed * 11) % 19) - 9) * 0.8f; break;
        }
        row[i] = v * scale;
    }
}

/* --- Test 6: determinism ---------------------------------------------------
 * Run the same codec path twice on the same input, into separate buffers.
 * quantize -> quantize must be byte-identical; dequantize -> dequantize must
 * be byte-identical (bit-exact floats, not just numerically equal). turbo4
 * is the codec with lazy shared state, but all three are checked since the
 * harness makes it trivial. */
static int run_determinism_tests(void) {
    printf("Test 6: determinism (same input, two passes, byte-identical)\n");
    int failures = 0;
    for (int c = 0; c < TQ_N_CODECS; c++) {
        const struct tq_codec * cc = &TQ_CODECS[c];
        float input[TQ_D];
        void * qa = malloc(cc->q_bytes);
        void * qb = malloc(cc->q_bytes);
        float * da = malloc((size_t) TQ_D * sizeof(float));
        float * db = malloc((size_t) TQ_D * sizeof(float));
        tq_fill_row(input, c * 5 + 3);
        cc->q(input, qa, TQ_D);
        cc->q(input, qb, TQ_D);
        cc->d(qa, da, TQ_D);
        cc->d(qb, db, TQ_D);
        int qbad = memcmp(qa, qb, cc->q_bytes) != 0;
        int dbad = memcmp(da, db, (size_t) TQ_D * sizeof(float)) != 0;
        printf("  %-7s quantize-stable=%s dequantize-stable=%s\n",
               cc->name, qbad ? "FAIL" : "ok", dbad ? "FAIL" : "ok");
        failures += qbad + dbad;
        free(qa); free(qb); free(da); free(db);
    }
    printf("\n");
    return failures;
}

/* --- Test 7: multi-threaded round-trip --------------------------------------
 * One thread body, used by the default run, --primed-mt and --cold-mt.
 * Each thread owns private copies of every input row and private output
 * buffers; it runs quantize then dequantize (plus a final inverse-WHT pass on
 * a stack scratch buffer, mirroring the serial round-trip convention) over
 * every codec and row. No shared accumulators; nothing is printed before
 * join (flakiness control). The caller byte-compares each thread's outputs
 * against the serial reference. */
#define MT_MAX_THREADS 8

struct mt_ctx {
    /* private input copies and outputs, indexed [codec * TQ_ROWS + row] */
    float * src[TQ_N_CODECS * TQ_ROWS];
    void *  qout[TQ_N_CODECS * TQ_ROWS];
    float * dout[TQ_N_CODECS * TQ_ROWS];
    pthread_barrier_t * bar; /* shared, owned by the caller */
};

static void * mt_thread(void * arg) {
    struct mt_ctx * ctx = (struct mt_ctx *) arg;
    pthread_barrier_wait(ctx->bar); /* release all workers at once */
    for (int c = 0; c < TQ_N_CODECS; c++) {
        for (int r = 0; r < TQ_ROWS; r++) {
            const int idx = c * TQ_ROWS + r;
            TQ_CODECS[c].q(ctx->src[idx], ctx->qout[idx], TQ_D);
            TQ_CODECS[c].d(ctx->qout[idx], ctx->dout[idx], TQ_D);
            /* inverse-WHT copy, same convention as the serial round-trip
             * tests; stack-local, never shared across threads */
            float scratch[TQ_D];
            memcpy(scratch, ctx->dout[idx], (size_t) TQ_D * sizeof(float));
            turbo_cpu_fwht_inverse(scratch, TQ_D);
        }
    }
    return NULL;
}

static int mt_run(int primed) {
    long ncpu = sysconf(_SC_NPROCESSORS_ONLN);
    int nthreads = (int) (ncpu > 0 ? ncpu : 1);
    if (nthreads > MT_MAX_THREADS) nthreads = MT_MAX_THREADS;
    printf("Test 7: multi-threaded round-trip (%s variant, %d threads, %d rows, %d codecs)\n",
           primed ? "primed" : "cold", nthreads, TQ_ROWS, TQ_N_CODECS);

    /* deterministic golden inputs (identical bits in main and all threads) */
    float * rows[TQ_ROWS];
    for (int r = 0; r < TQ_ROWS; r++) {
        rows[r] = malloc((size_t) TQ_D * sizeof(float));
        tq_fill_row(rows[r], r);
    }

    /* serial reference slots */
    void * ref_q[TQ_N_CODECS][TQ_ROWS];
    float  ref_d[TQ_N_CODECS][TQ_ROWS][TQ_D];
    for (int c = 0; c < TQ_N_CODECS; c++) {
        for (int r = 0; r < TQ_ROWS; r++) {
            ref_q[c][r] = malloc(TQ_CODECS[c].q_bytes);
            memset(ref_q[c][r], 0, TQ_CODECS[c].q_bytes);
            memset(ref_d[c][r], 0, sizeof(ref_d[c][r]));
        }
    }

    if (primed) {
        /* Explicit prime: one quantize call through the turbo4 entry, which
         * initializes rotation + QJL (quantize_row_turbo4_0_ref calls both at
         * entry). Mirrors the production eager prime of Action 2. */
        float pbuf[TQ_D];
        for (int i = 0; i < TQ_D; i++) pbuf[i] = sinf(0.037f * (i + 1));
        void * pq = malloc(TQ_CODECS[2].q_bytes);
        TQ_CODECS[2].q(pbuf, pq, TQ_D);
        free(pq);
        /* serial golden reference from the fully initialized state */
        for (int c = 0; c < TQ_N_CODECS; c++) {
            for (int r = 0; r < TQ_ROWS; r++) {
                TQ_CODECS[c].q(rows[r], ref_q[c][r], TQ_D);
                TQ_CODECS[c].d(ref_q[c][r], ref_d[c][r], TQ_D);
            }
        }
    }
    /* cold variant: NO codec call here at all — worker threads execute the
     * very first codec call in the process, concurrently. */

    /* per-thread private input copies + private outputs */
    struct mt_ctx * ctxs = calloc((size_t) nthreads, sizeof(struct mt_ctx));
    pthread_barrier_t bar;
    pthread_barrier_init(&bar, NULL, (unsigned) nthreads);
    pthread_t tids[MT_MAX_THREADS];
    for (int t = 0; t < nthreads; t++) {
        ctxs[t].bar = &bar;
        for (int c = 0; c < TQ_N_CODECS; c++) {
            for (int r = 0; r < TQ_ROWS; r++) {
                const int idx = c * TQ_ROWS + r;
                ctxs[t].src[idx] = malloc((size_t) TQ_D * sizeof(float));
                memcpy(ctxs[t].src[idx], rows[r], (size_t) TQ_D * sizeof(float));
                ctxs[t].qout[idx] = malloc(TQ_CODECS[c].q_bytes);
                ctxs[t].dout[idx] = malloc((size_t) TQ_D * sizeof(float));
            }
        }
    }

    /* spawn + join (creation order deliberately not synchronized; the
     * barrier makes the actual race window as tight as reasonable) */
    int spawned = 0;
    for (int t = 0; t < nthreads; t++) {
        if (pthread_create(&tids[t], NULL, mt_thread, &ctxs[t]) == 0) spawned++;
    }
    for (int t = 0; t < spawned; t++) pthread_join(tids[t], NULL);

    /* collect findings — prints after join */
    int mismatch = 0;
    if (!primed) {
        /* compute the serial reference AFTER join, from the now-initialized
         * state, so the comparison isolates cold-init tearing */
        for (int c = 0; c < TQ_N_CODECS; c++) {
            for (int r = 0; r < TQ_ROWS; r++) {
                TQ_CODECS[c].q(rows[r], ref_q[c][r], TQ_D);
                TQ_CODECS[c].d(ref_q[c][r], ref_d[c][r], TQ_D);
            }
        }
    }
    int bad_per_codec[TQ_N_CODECS] = { 0 };
    for (int t = 0; t < spawned; t++) {
        for (int c = 0; c < TQ_N_CODECS; c++) {
            for (int r = 0; r < TQ_ROWS; r++) {
                const int idx = c * TQ_ROWS + r;
                if (memcmp(ctxs[t].qout[idx], ref_q[c][r], TQ_CODECS[c].q_bytes) != 0 ||
                    memcmp(ctxs[t].dout[idx], ref_d[c][r], (size_t) TQ_D * sizeof(float)) != 0) {
                    mismatch++;
                    bad_per_codec[c]++;
                }
            }
        }
    }
    printf("  threads=%d mismatched-thread-outputs=%d (per codec:", spawned, mismatch);
    for (int c = 0; c < TQ_N_CODECS; c++) printf(" %s=%d", TQ_CODECS[c].name, bad_per_codec[c]);
    printf(")\n");

    /* teardown */
    for (int t = 0; t < nthreads; t++) {
        for (int idx = 0; idx < TQ_N_CODECS * TQ_ROWS; idx++) {
            free(ctxs[t].src[idx]); free(ctxs[t].qout[idx]); free(ctxs[t].dout[idx]);
        }
    }
    free(ctxs);
    for (int c = 0; c < TQ_N_CODECS; c++)
        for (int r = 0; r < TQ_ROWS; r++) free(ref_q[c][r]);
    for (int r = 0; r < TQ_ROWS; r++) free(rows[r]);

    if (primed) {
        if (mismatch) {
            printf("  FAIL: concurrent outputs diverged from the serial reference (torn shared state)\n");
            printf("=== FAILED: %d torn outputs ===\n", mismatch);
            return 1;
        }
        printf("  ok: all threads byte-identical to the serial reference\n\n");
        return 0;
    }
    printf("  REPORT-ONLY: the very first codec call in this process ran concurrently\n");
    printf("               in worker threads (cold lazy-init race). Under thread-\n");
    printf("               sanitizer, races on turbo_init_rotation/turbo_init_qjl/\n");
    printf("               turbo_prng_state are EXPECTED pre-hardening; the standalone\n");
    printf("               binary bypasses the llama-side eager prime (Action 2), so\n");
    printf("               gating here would demand a fix inside the byte-identical\n");
    printf("               codec file, which is refused by plan decision D4 /\n");
    printf("               DECISIONS #12. Exit code for --cold-mt is therefore always 0.\n\n");
    return 0; /* report-only, per D4 */
}

/* --- Test 5: turbo2 round-trip (same metrics-only convention as tests 1-3) */
static void run_turbo2_roundtrip(void) {
    const int d = TQ_D;
    char buf[64]; /* one turbo2 block = 34 B */
    float input[128], output[128];

    memset(input, 0, sizeof(input));
    input[0] = 1.0f;
    quantize_row_turbo2_0_ref(input, buf, d);
    dequantize_row_turbo2_0(buf, output, d);
    turbo_cpu_fwht_inverse(output, d);
    printf("Test 5 (turbo2): e0 = [1, 0, ...]\n");
    printf("  In:  [%.6f, %.6f, %.6f, %.6f]\n",  (double)(input[0]), (double)(input[1]), (double)(input[2]), (double)(input[3]));
    printf("  Out: [%.6f, %.6f, %.6f, %.6f]\n",  (double)(output[0]), (double)(output[1]), (double)(output[2]), (double)(output[3]));
    float mse = 0, cosv = 0, ni = 0, no = 0;
    for (int i = 0; i < d; i++) { mse += (input[i]-output[i])*(input[i]-output[i]); cosv += input[i]*output[i]; ni += input[i]*input[i]; no += output[i]*output[i]; }
    printf("  MSE=%.8f Cosine=%.6f\n\n",  (double)(mse/d), (double)(ni > 0 && no > 0 ? cosv/sqrtf(ni)/sqrtf(no) : 0));

    for (int i = 0; i < d; i++) input[i] = cosf(i*0.2f) * 5.0f;
    quantize_row_turbo2_0_ref(input, buf, d);
    dequantize_row_turbo2_0(buf, output, d);
    turbo_cpu_fwht_inverse(output, d);
    printf("Test 5b (turbo2): cos*5\n");
    printf("  In:  [%.4f, %.4f, %.4f, %.4f]\n",  (double)(input[0]), (double)(input[1]), (double)(input[2]), (double)(input[3]));
    printf("  Out: [%.4f, %.4f, %.4f, %.4f]\n",  (double)(output[0]), (double)(output[1]), (double)(output[2]), (double)(output[3]));
    mse = cosv = ni = no = 0;
    for (int i = 0; i < d; i++) { mse += (input[i]-output[i])*(input[i]-output[i]); cosv += input[i]*output[i]; ni += input[i]*input[i]; no += output[i]*output[i]; }
    printf("  MSE=%.8f Cosine=%.6f\n\n",  (double)(mse/d), (double)(cosv/sqrtf(ni)/sqrtf(no)));
}

int main(int argc, char ** argv) {
    const int mode_default = argc == 1;
    const int mode_cold    = argc == 2 && strcmp(argv[1], "--cold-mt") == 0;
    const int mode_primed  = argc == 2 && strcmp(argv[1], "--primed-mt") == 0;
    if (!mode_default && !mode_primed && !mode_cold) {
        fprintf(stderr, "usage: %s [--primed-mt | --cold-mt]\n", argv[0]);
        return 2;
    }
    if (mode_cold) {
        printf("=== TurboQuant cold-start MT test (REPORT-ONLY, never gates) ===\n\n");
        return mt_run(0);
    }
    if (mode_primed) {
        printf("=== TurboQuant primed MT test (explicit prime + barrier release, gates) ===\n\n");
        return mt_run(1);
    }

    const int d = 128;
    char buf[256];
    float input[128], output[128];
    float mse, cosv, ni, no;

    printf("=== TurboQuant C Round-Trip Test ===\n\n");

    /* Test 1: basis vector
     *
     * dequantize_row_turbo3_0 leaves output in the WHT-rotated domain (Q is
     * also rotated by the graph, so <Q_rot, K_rot> yields correct attention
     * scores without an explicit inverse). To verify the round-trip, apply
     * the inverse WHT before comparing against the original input. */
    memset(input, 0, sizeof(input));
    input[0] = 1.0f;
    quantize_row_turbo3_0_ref(input, buf, d);
    dequantize_row_turbo3_0(buf, output, d);
    turbo_cpu_fwht_inverse(output, d);
    printf("Test 1 (turbo3): e0 = [1, 0, ...]\n");
    printf("  In:  [%.6f, %.6f, %.6f, %.6f]\n",  (double)(input[0]), (double)(input[1]), (double)(input[2]), (double)(input[3]));
    printf("  Out: [%.6f, %.6f, %.6f, %.6f]\n",  (double)(output[0]), (double)(output[1]), (double)(output[2]), (double)(output[3]));
    mse = cosv = ni = no = 0;
    for (int i = 0; i < d; i++) { mse += (input[i]-output[i])*(input[i]-output[i]); cosv += input[i]*output[i]; ni += input[i]*input[i]; no += output[i]*output[i]; }
    printf("  MSE=%.8f Cosine=%.6f OutNorm=%.6f\n\n",  (double)(mse/d), (double)(ni > 0 && no > 0 ? cosv/sqrtf(ni)/sqrtf(no) : 0), (double)(sqrtf(no)));

    /* Test 2: large-norm vector */
    for (int i = 0; i < d; i++) input[i] = sinf(i*0.1f+0.5f) * 10.0f;
    quantize_row_turbo3_0_ref(input, buf, d);
    dequantize_row_turbo3_0(buf, output, d);
    turbo_cpu_fwht_inverse(output, d);
    printf("Test 2 (turbo3): sin*10\n");
    printf("  In:  [%.4f, %.4f, %.4f, %.4f]\n",  (double)(input[0]), (double)(input[1]), (double)(input[2]), (double)(input[3]));
    printf("  Out: [%.4f, %.4f, %.4f, %.4f]\n",  (double)(output[0]), (double)(output[1]), (double)(output[2]), (double)(output[3]));
    mse = cosv = ni = no = 0;
    for (int i = 0; i < d; i++) { mse += (input[i]-output[i])*(input[i]-output[i]); cosv += input[i]*output[i]; ni += input[i]*input[i]; no += output[i]*output[i]; }
    printf("  MSE=%.8f Cosine=%.6f InNorm=%.2f OutNorm=%.2f\n\n",  (double)(mse/d), (double)(cosv/sqrtf(ni)/sqrtf(no)), (double)(sqrtf(ni)), (double)(sqrtf(no)));

    /* Test 3: turbo4
     *
     * Same convention as turbo3: dequant leaves output in the rotated domain
     * (see comment in dequantize_row_turbo4_0 @ ggml-turbo-quant.c). Apply
     * the inverse WHT before comparing. */
    for (int i = 0; i < d; i++) input[i] = cosf(i*0.2f) * 5.0f;
    quantize_row_turbo4_0_ref(input, buf, d);
    dequantize_row_turbo4_0(buf, output, d);
    turbo_cpu_fwht_inverse(output, d);
    printf("Test 3 (turbo4): cos*5\n");
    printf("  In:  [%.4f, %.4f, %.4f, %.4f]\n",  (double)(input[0]), (double)(input[1]), (double)(input[2]), (double)(input[3]));
    printf("  Out: [%.4f, %.4f, %.4f, %.4f]\n",  (double)(output[0]), (double)(output[1]), (double)(output[2]), (double)(output[3]));
    mse = cosv = ni = no = 0;
    for (int i = 0; i < d; i++) { mse += (input[i]-output[i])*(input[i]-output[i]); cosv += input[i]*output[i]; ni += input[i]*input[i]; no += output[i]*output[i]; }
    printf("  MSE=%.8f Cosine=%.6f\n\n",  (double)(mse/d), (double)(cosv/sqrtf(ni)/sqrtf(no)));

    /* Test 4: chunk-boundary invariant for every type with a chunked vec_dot
     *
     * (Reference also lists GGML_TYPE_TQ3_1S/TQ4_1S; those TQ *weight* types
     * are deliberately NOT ported to this branch — see GGML_TYPE_COUNT gap
     * comment in ggml/include/ggml.h — so they are omitted here.) */
    printf("Test 4: chunked dequant == whole-row dequant\n");
    {
        const enum ggml_type types[] = {
            GGML_TYPE_TURBO2_0, GGML_TYPE_TURBO3_0, GGML_TYPE_TURBO4_0,
        };
        const char * names[] = { "turbo2_0", "turbo3_0", "turbo4_0" };
        /* straddle TQ_DOT_CHUNK from both sides, plus a realistic row */
        const int64_t lens[] = { 128, 256, 384, 512, 4096 };

        int failures = 0;
        for (size_t t = 0; t < sizeof(types) / sizeof(types[0]); t++) {
            for (size_t i = 0; i < sizeof(lens) / sizeof(lens[0]); i++) {
                failures += check_chunked_dequant(types[t], names[t], lens[i]);
            }
        }
        printf("\n");
        if (failures) {
            printf("=== FAILED: %d chunk-boundary mismatches ===\n", failures);
            return 1;
        }
    }

    int failures = 0;

    /* Test 5: turbo2 round-trip, metrics-only like tests 1-3 */
    run_turbo2_roundtrip();

    /* Test 6: determinism */
    failures += run_determinism_tests();

    /* Test 7 (primed variant): appended to the default run — the serial
     * phase above has naturally initialized the codec, so this is the
     * already-primed MT test required by the plan. */
    failures += mt_run(1);

    if (failures) {
        printf("=== FAILED: %d failure(s) ===\n", failures);
        return 1;
    }

    printf("=== Done ===\n");
    return 0;
}
