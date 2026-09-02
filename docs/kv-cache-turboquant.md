# TurboQuant KV Cache Types (turbo2 / turbo3 / turbo4)

TurboQuant adds three runtime-only KV cache quantization types based on the
TurboQuant paper: vectors are rotated with a fixed orthonormal Walsh-Hadamard
transform (WHT) before quantization, which Gaussianizes them and makes
low-bitwidth quantization far less lossy. In this increment the types are
**CPU-backend only**.

| Type     | Size            | Notes                                             |
|----------|-----------------|---------------------------------------------------|
| `turbo2` | 2 bits/value    | Experimental - noticeably lossy on small models   |
| `turbo3` | 3.25 bits/value | Minor quality loss in practice                    |
| `turbo4` | 4.25 bits/value | Effectively lossless in practice                  |

These are KV-cache-only types: they are never stored in model files.

## Usage

```bash
koboldcpp --model model.gguf --quantkv turbo4
# or, at the llama.cpp CLI level:
main -m model.gguf -ctk turbo4 -ctv turbo4
```

Any combination of `f16` / `q8_0` / `turbo2` / `turbo3` / `turbo4` is supported
for K and V independently via `-ctk`/`-ctv`. Turbo KV types require flash
attention; if a turbo cache type is requested with flash attention disabled,
it is enabled automatically and a warning is printed.

Quality guidance: prefer `turbo4` as the drop-in option, `turbo3` when you can
tolerate a minor loss, and treat `turbo2` as experimental - on small models
(e.g. 1-2B) it degrades output quality even with the Boundary-V mitigation
below. This parity-with-reference behavior was verified on Qwen3-1.7B.

Head dimensions that are not multiples of 128 are zero-padded to the next
multiple of 128 for turbo types so each WHT group is complete; the padding
does not affect dot products because the WHT preserves inner products.

## Environment overrides

| Variable                  | Default | Effect |
|---------------------------|---------|--------|
| `TURBO_AUTO_ASYMMETRIC`   | `1`     | Automatically upgrades K from turbo to `q8_0` for models with GQA ratio >= 6 to prevent quality degradation. Set `0` to disable (see `src/llama-kv-cache.cpp`). |
| `TURBO_LAYER_ADAPTIVE`    | `0`*    | Layer-adaptive KV precision. See modes below. *Auto-enabled as mode `7` when V is `turbo2` and the model has >= 8 layers; opt out with `0`. |

### `TURBO_LAYER_ADAPTIVE` modes

| Mode | Strategy |
|------|----------|
| `0`  | Uniform precision on all layers (default) |
| `1`  | `q8_0` K+V for the first 4 and last 4 layers |
| `2`  | `q8_0` K+V for the last 8 layers |
| `5`  | Boundary V: first 2 + last 2 layers V=`turbo4`, rest V=`turbo2` (K unchanged) |
| `6`  | V-only: last 8 layers V=`turbo4`, rest V=`turbo2` (K unchanged) |
| `7`  | Boundary V (recommended): first 2 + last 2 layers V=`q8_0`, rest V=`turbo2` (K unchanged) |

Boundary layers are quality-sensitive: the first layers carry positional/local
structure and the last layers feed directly into the final logits, so running
them at higher precision recovers most of the quality lost by `turbo2` in the
middle layers, at a small KV-cache size cost.

## Not ported in this increment (future work)

The llama-cpp-turboquant reference additionally ships two features that are
deliberately **not** part of this CPU increment:

- **InnerQ calibration** - per-channel equalization scales computed by a
  calibration pass. Our CPU port allocates the InnerQ scale tensor and
  initializes it to identity (all 1.0); the calibration pass and its
  CUDA/Metal kernels are future work.
- **`TURBO_SPARSE_V`** - sparse V dequant skipping in flash attention. CUDA/
  Metal-only in the reference; not meaningful for the CPU path yet.

## Implementation note: rotation tensors must be re-initialized on clear

The TurboQuant WHT rotation matrices (`turbo_rotation` / `turbo_rotation_inv`)
and the InnerQ scale live inside the KV cache backend buffers.
`ggml_backend_buffer_clear()` zeroes the whole buffer, so `llama_kv_cache::clear()`
must rewrite these tensors after clearing - otherwise every subsequent cache
clear silently replaces the rotation with zeros and output quality collapses.
`llama_kv_init_turbo_rotation()` in `src/llama-kv-cache.cpp` is called both at
construction and after every data clear, mirroring the reference
implementation. This was the root cause of a garbled-output regression found
during testing.

## Concurrency and init posture

### The `turbo3_cpu_wht_group_size` relay global

`turbo3_cpu_wht_group_size` is a file-scope global defined in
`ggml/src/ggml-turbo-quant.c` and extern-declared in
`ggml/src/ggml-cpu/ops.cpp`. It relays the WHT group size from the graph to
the quantizer: the SET_ROWS graph handler copies `op_params` into it before
calling the type's `from_float`, and the turbo2/turbo3 quantize reference
functions read it (falling back to a deterministic default when read outside
SET_ROWS). It exists because the reference design (from
llama-cpp-turboquant) has no other channel: ggml's quantize-trait path gives
the codec no node/op context.

It is safe today because every access is serialized: the SET_ROWS path runs
with `n_tasks=1` (see the `ggml-cpu.c` dispatch), and ggml node barriers
separate every SET_ROWS node from any concurrent SET_ROWS. KoboldCpp computes
one graph at a time on a single libggml instance. It would become unsafe if
two graphs ever quantized concurrently against one libggml instance - e.g. a
multi-model / multi-slot parallel backend in a future fork, or a
parallelization of the quantize path itself; such a change would need the
group size moved to per-tensor or per-context state instead of a global.

### Codec lazy-init posture

The TurboQuant codec initializes its rotation matrix, QJL matrix, and shared
PRNG state lazily (`turbo_init_rotation()` / `turbo_init_qjl()`), with
check-then-set guards and no synchronization primitives - deliberately, to
keep `ggml/src/ggml-turbo-quant.c` byte-identical to the reference. The
guards are now primed eagerly instead of racing: `llama_kv_init_turbo_rotation()`
performs a once-per-process codec prime (one small `ggml_quantize_chunk` call
through the public API) while KV-cache init is still single-threaded, so the
lazy guards only ever take their already-initialized fast path in normal
operation, from any thread. Because the codec file itself carries no sync
primitives, threaded tests that call the codec entry points *directly* while
cold - bypassing the llama-side priming, as a standalone test binary does -
can expose the original lazy-init race; such cold-start threaded tests are
therefore report-only evidence, never a gate.

### Provenance

Provenance of the pre-computed rotation blob (generator, seeds, array
semantics, reference md5) is recorded in the comment header of
`src/turbo-rotation-data.h`.
