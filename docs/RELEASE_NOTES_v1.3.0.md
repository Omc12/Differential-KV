# Differential-KV v1.3.0

Released 2026-11-30. 200 commits since v1.2.0 (2026-08-30).

The CUDA runtime (`ACTIVE_RUNTIME/`, PyTorch + Triton) is the maintained path
and the source of every number below. The MLX runtime and the C++ engine
(`dkv_native/`) are earlier work and have not been brought up to date. Every
speed was measured on one RTX 4070 SUPER (12.9 GB, Windows 11); full tables,
logs and commands are in `docs/IMPROVEMENTS_LOG.md`.

Paper (added 2026-12-06): *DKV: The KV Cache as a Memory System for
Long-Context Decoding*, a preprint that reports this release,
https://doi.org/10.5281/zenodo.24889785. It continues the July 2026 preprint
on the earlier MLX low-rank store, https://doi.org/10.5281/zenodo.21539110.

Tests at this tag: 595 passed, 18 skipped (`ACTIVE_RUNTIME/tests`, CUDA; eight
modules that need MLX or the native binary are not collected on CUDA).

## What changed

### Default store: KIVI's 4-bit layout, behind pluggable codecs

- Each 1,024-token block keeps one exact anchor token; the other rows are
  stored by a codec. The default (`DKV_STORE=codes`) is KIVI's layout at 4 bits:
  keys per channel over 32-token groups as deltas from the anchor, values per
  token over 32-channel groups.
- The joint low-rank factor with exact residual rows (`DKV_LOWRANK=1`) is still
  available: about a third of the bytes, at clearly lower quality.
- A new codec is two functions. Routing, the paged pool, CPU offload, prefill
  tiling and the decode kernels do not look inside a codec.

### Decode speed

- A fused Triton kernel attends the 4-bit codes directly. It dequantizes, adds
  the anchor, applies RoPE, and runs an online softmax per block. A second
  kernel merges the block results with the recent window in one launch.
- Per layer it is 3-6x faster than its first version. On granite with 16
  blocks it takes 0.11 ms, against 0.22 ms to read a cached 16-bit copy, so
  that copy is no longer kept where the kernel runs (`DKV_CODES_NOCACHE=1`).
- End to end, granite-4.2-8b at 16k decodes at 9.2 tok/s (4.5 without the
  kernel). Qwen3.5-4B is level: most of its decode time is the model's own
  linear-attention layers.
- Routed attention over cached blocks is 6-12x faster (a batched matmul in
  place of masked SDPA). The recent window copies only the rows appended each
  step.
- Tile sizes and warp counts are chosen per GPU at first use. If no setting
  runs on a GPU, the runtime warns once and falls back to the PyTorch path.

### Reach and memory

- Lean exact mode is on by default. Exact prefill now reaches 20k on granite
  (was 16k) and 131k on Qwen3.5-4B (was 98k) on the 12.9 GB card. (Corrected
  2026-12-03: this said 24k on granite, but at 24k the release reserves
  12.61 GB, above the 94% spill line; V28 in docs/IMPROVEMENTS_LOG.md.)
- Streaming prefill tiles its history attention. With the low-rank store it
  reached each model's maximum context: 262k on Qwen3.5-4B, 131k on granite.
- The elastic window keeps prompt history exact up to a budget read from the
  card at load. Memory-gate headroom is now a share of the card (27.2% and
  19.5%), not a fixed number of GB.

### Correctness

- Decode used `1/sqrt(head_dim)` as the attention scale. On granite this made
  the softmax 11.3x too sharp. The kernels now use the model's own scale.
- Geometry is read from the live layers and composite configs, not derived.
  This fixes gemma-4 and other hybrid models.
- Multi-turn: follow-up turns on hybrid models had lost the recurrent layers'
  state. They now match a fresh read of the same transcript exactly.
- Residuals moved from int4 to int8 (int4 cost all long-context recall on MLX).
- Further fixes:
  - NoPE layers are no longer rotated.
  - Guard added for a torch SDPA bug with stride-0 K/V and a mask.
  - Phi-4-mini residual crowd-out fixed: decode KL fell from 0.68 to 0.006.
  - The residual router is restored; the box router cost 22 RULER points at 131k.

### Results (Qwen3.5-4B and others, CUDA)

- **RULER at 131k** (Qwen3.5-4B, 13 tasks x 10 items, streaming prefill, 3.0x
  smaller KV than dense):

  | arm | score |
  |---|---|
  | DKV | 93.6 |
  | dense | 93.5 |
  | KIVI-4 (tiled) | 94.2 |

  Paired differences span zero: DKV is level with both. The dense and KIVI-4
  rows are from October's run of the same items.
- **Decode fidelity at 32k** (mean per-step KL to dense): the default store is
  below tiled KIVI-4 on SmolLM3-3B, Phi-4-mini and Qwen3.5-2B, and above it
  on Ministral-3-8B (within noise), Qwen2.5-7B and granite. On granite most of the gap is routing: 0.108
  routed, 0.0013 when every block is read.
- **vLLM:** an opt-in attention backend in `integrations/vllm/` (8-bit keys,
  4-bit values per token). vLLM's own TurboQuant k8v4 holds more tokens and
  decodes faster at 16k. The plugin does not yet carry DKV's anchors or routing.

### Benchmarks and tooling

- Added:
  - Official RULER generators (with the answer prefix).
  - Full LongBench on CUDA.
  - Eviction and quantization baselines on the same harness: SnapKV, H2O,
    chunk-wise and tiled KIVI-2/4, and preallocated dense.
  - A decode-fidelity harness (`benchmarks/decode_fidelity.py`).
  - Context-ceiling ladders, with two spill detectors (Windows pages instead
    of raising out-of-memory).
  - Multi-turn and concurrency benchmarks.
  - A GitHub-coordinated multi-GPU campaign (`benchmarks/cloud/`).
- Results the documentation cites are kept under `paper/results/`.

### Repository

- Old prototypes (`archive/`, `ACTIVE_RUNTIME/archive/`), paper drafts and
  editor settings are no longer tracked. They remain in the history before
  this release.
- The scripts no longer contain hardcoded local paths: set `PY` to your
  interpreter.
- The README leads with the CUDA quickstart.

## Defaults that changed since v1.2.0

| Switch | v1.2.0 | v1.3.0 |
|---|---|---|
| `DKV_STORE` | low-rank + residuals | `codes` (KIVI-4) |
| residual width | int4 | int8 |
| `DKV_EXACT_LEAN` | - | on |
| fused streaming history attention | - | on (CUDA) |
| `DKV_STREAM_ELASTIC_POLICY` | - | `auto` (card-derived budget) |
| `DKV_CODES_NOCACHE` | - | 1 |
| memory-gate headroom | fixed GB | share of the card |

## Known limitations

- All speeds are from one GPU. Kernel settings adapt per GPU, but no other GPU
  has been measured.
- Routing costs quality on some models: granite and Qwen2.5-7B (above).
- Exact prefill holds the prompt in 16 bits, so the two 8B models spill past
  12.9 GB at 32k. `DKV_STREAMING_COMPRESS=1` fits them.
- Batched decode of several requests on hybrid models still passes no cache.
- On Qwen3.5, decode time is mostly the model's gated delta-net layers, which
  run a PyTorch fallback when `flash-linear-attention` is not installed.
- The low-rank store is well below KIVI-4 on quality.
- MLX and the C++ engine trail the CUDA runtime.
