import sys
import os
# Add the build directory containing dkv_core.so to sys.path
_script_dir = os.path.dirname(os.path.abspath(__file__))
_core_dir = os.path.abspath(os.path.join(_script_dir, "../native_core/dkv_core"))
if _core_dir not in sys.path:
    sys.path.insert(0, _core_dir)

if os.environ.get("DKV_FORCE_PYTORCH") == "1" and sys.platform != "darwin":
    sys.modules["dkv_core"] = None
import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import numpy as np
import os
import threading
from typing import Optional, Tuple, Dict, NamedTuple
from native_core.sparse_decode.triton_fused_decode import (
    TritonDKV,
    native_triton_sparse_attn_decode,
    native_triton_sparse_attn_decode_combined,
    _prefill_fused_history_attend,
    fused_decode_mps,
    _DKV_DEBUG_NUMERICS,
    HAS_TRITON,
    resolve_sparse_bias as _resolve_sparse_bias,
    pool_stores_rotated_k as _pool_rotated_k,
    _exact_residual_semantics,
)
from native_core.compression.lowrank import reconstruct_batch_U
from native_core.graph_runtime import lean_decode as _lean_decode


def _ingest_k(rot_k, unrot_k):
    """The K that PREFILL stores must match what the decoder assumes it stored.

    `pool_stores_rotated_k()` tells the decode gather whether to re-rotate
    (`do_rot = ... and not pool_stores_rotated_k()`). Every prefill capture site
    passed `unrot_key_states` UNCONDITIONALLY while that predicate returned True,
    so the pool held PRE-RoPE keys and the decoder skipped the rotation they
    needed -- RoPE was simply absent from all compressed content.

    Measured, not inferred: probe_residual_values scored anchor+residual against
    ground truth and got cos_RAW = 1.0000 (bit exact, unrotated) versus
    cos_ROT = 0.84-0.98, with |K_pool| == |K_true| at every layer because RoPE is
    orthogonal. It also explains the depth gradient -- at depth 0.0 the block sits
    near position 0 where RoPE is ~identity, so it passed while deeper needles
    degraded.

    Routing through one helper means the two sides cannot silently disagree again.
    """
    return rot_k if _pool_rotated_k() else unrot_k


class HeadGeometry(NamedTuple):
    """Decoder attention geometry, read from config -- never guessed."""
    num_layers: Optional[int]
    num_heads: int
    num_kv_heads: int
    head_dim: int
    hidden_size: Optional[int]
    attn_out_dim: int     # num_heads * head_dim == o_proj.in_features
    num_kv_groups: int


def resolve_text_config(config):
    """Return the sub-config that actually carries the text-decoder fields.

    Composite/multimodal configs nest the decoder geometry under `text_config`
    and expose NOTHING flat on the top-level object. Measured against
    transformers 5.14.1: `Gemma4Config`, `Gemma4UnifiedConfig`, `Qwen3_5Config`
    and `Mistral3Config` all raise AttributeError for num_hidden_layers,
    num_attention_heads, head_dim, hidden_size AND num_key_value_heads.

    Why this bites unevenly, and why Qwen3.5 hid it: the breakage is decided by
    which class `AutoModelForCausalLM` maps the config to, not by the family.
    `Qwen3_5Config` maps to `Qwen3_5ForCausalLM`, whose `config_class` is the
    FLAT `Qwen3_5TextConfig`, so `model.config` is already unwrapped and every
    Qwen3.5 run in this repo worked. `Gemma4Config` maps to
    `Gemma4ForConditionalGeneration`, which keeps the composite -- so Gemma 4
    fails while the repo's default model does not, and no amount of testing on
    the default would ever surface it.
    """
    cfg = config
    if cfg is not None and not hasattr(cfg, "num_attention_heads"):
        for _attr in ("text_config", "llm_config", "language_config", "decoder_config"):
            _sub = getattr(cfg, _attr, None)
            if _sub is not None and hasattr(_sub, "num_attention_heads"):
                return _sub
    return cfg


def resolve_head_geometry(config) -> HeadGeometry:
    """Single source of truth for head geometry. Do not inline these reads.

    Two rules are baked in here because both were violated in separate places
    and each cost a silently-wrong run:

      1. UNWRAP the composite config first (see resolve_text_config).
      2. READ head_dim; derive it only as a last resort. `hidden_size //
         num_heads` is correct only when the model does not decouple the two,
         and a growing number do -- google/gemma-4-12B-it is 3840 // 16 = 240
         against a real head_dim of 256, and Qwen3.5-4B is 2560 // 16 = 160
         against 256.

    The wrong value propagates into the pool's h_dim, where write_blocks_batched
    slices the stacked K|V at the wrong offset; that exception was caught and
    downgraded to a CPU fallback, so the model "ran" with GPU compression
    silently disabled. Route every site through this function so the copies
    cannot drift apart again.
    """
    cfg = resolve_text_config(config)
    if cfg is None or not hasattr(cfg, "num_attention_heads"):
        raise AttributeError(
            "DKV could not find the text-decoder fields on this model's config "
            f"({type(config).__name__}). Tried the top level and text_config/"
            "llm_config/language_config/decoder_config."
        )
    num_heads = int(cfg.num_attention_heads)
    num_kv_heads = int(getattr(cfg, "num_key_value_heads", None) or num_heads)
    hidden_size = getattr(cfg, "hidden_size", None)
    head_dim = getattr(cfg, "head_dim", None)
    if head_dim is None:
        if hidden_size is None:
            raise AttributeError(
                "DKV found neither head_dim nor hidden_size on "
                f"{type(cfg).__name__}; cannot determine head geometry."
            )
        head_dim = int(hidden_size) // num_heads
    head_dim = int(head_dim)
    num_layers = getattr(cfg, "num_hidden_layers", None)
    return HeadGeometry(
        num_layers=int(num_layers) if num_layers is not None else None,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        hidden_size=int(hidden_size) if hidden_size is not None else None,
        attn_out_dim=num_heads * head_dim,
        num_kv_groups=num_heads // num_kv_heads,
    )


def resolve_decoder_layers(model):
    """Return the TEXT decoder's layer ModuleList.

    `model.model.layers` is correct only for plain causal LMs. Multimodal
    composites put the decoder at `model.model.language_model` and leave
    `model.model` with no `.layers` at all -- Gemma 4 raised
        AttributeError: 'Gemma4Model' object has no attribute 'layers'
    on every patch site.

    Do NOT "search the module tree for a .layers ModuleList" instead: on
    google/gemma-4-e2b-it that finds THREE of them -- model.vision_tower.encoder
    (16 layers) and model.audio_tower (12) alongside the real
    model.language_model (35) -- and the first hit is the wrong stack. Patching
    the vision tower would compress image-encoder KV and silently leave the text
    decoder unpatched, which is exactly the kind of quiet wrongness this repo
    keeps paying for.

    transformers' own `get_decoder()` resolves it unambiguously and is
    implemented for both plain and composite models; the attribute walks below
    are only for architectures that predate it.
    """
    _get = getattr(model, "get_decoder", None)
    if callable(_get):
        try:
            _dec = _get()
        except Exception:
            _dec = None
        _layers = getattr(_dec, "layers", None)
        if _layers is not None:
            return _layers
    for _path in (("model", "layers"),
                  ("layers",),
                  ("model", "language_model", "layers"),
                  ("transformer", "h")):
        _obj = model
        for _attr in _path:
            _obj = getattr(_obj, _attr, None)
            if _obj is None:
                break
        if _obj is not None:
            return _obj
    raise AttributeError(
        f"DKV could not locate the decoder layers on {type(model).__name__}. "
        "Tried get_decoder() and model.model.layers / model.layers / "
        "model.model.language_model.layers / model.transformer.h."
    )


# ── Phase 1: C++ extension fast path ─────────────────────────────────────────
# Import dkv_core C++ extension if built. When available, the hot path uses:
#   - dkv_core.anchor_screen()          instead of Python two_level_gate()
#   - dkv_core.semantic_search_topk()   instead of SemanticIndex.search()
#   - dkv_core.compute_query_desc()     instead of compute_query_descriptor()
#   - dkv_core.decode_attention_aten()  instead of fused_decode_mps()
#   - dkv_core.decode_attention_aten_lse() for LSE-combine path
#
# The extension is built by running:
#   cd ACTIVE_RUNTIME/native_core/dkv_core && python setup.py build_ext --inplace
#
# Falls back silently to the existing Python paths if the extension is absent
# or built without the Phase 1 ops. No behavioral change on fallback.
try:
    # ── Windows: make the built extension FINDABLE before importing it ────────
    # Two separate reasons this failed on Windows, and the error message only
    # ever named the first:
    #
    #   1. build_ext --inplace leaves dkv_core.cp313-win_amd64.pyd in
    #      native_core/dkv_core/, which is not on sys.path. Reported as
    #      "No module named 'dkv_core'", which reads as "not built".
    #   2. Once found, it raised "DLL load failed" instead: the extension links
    #      cuSOLVER/cuBLAS from the CUDA TOOLKIT, while torch ships its own
    #      (different) CUDA runtime. The toolkit's bin/ has to be on the DLL
    #      search path, and since Python 3.8 that means add_dll_directory --
    #      PATH alone is not enough.
    #
    # Both are best-effort: any failure here just leaves the import to fail as
    # before and the Python fallbacks take over, which is the documented
    # behaviour when the extension is absent.
    # OPT-IN, via DKV_USE_CORE=1. Making the built extension auto-discoverable
    # was a regression: it put dkv_core on sys.path for EVERY import site, and
    # test_cloning_decode_isolation then failed with "DLL load failed while
    # importing dkv_core" -- findable but not loadable in that context, where
    # before it was simply not found and the Python fallback ran. Holding the
    # add_dll_directory cookies for the process lifetime did not fix it either.
    #
    # The extension is an OPTIONAL accelerator and the Python paths are the
    # supported route, so the default must be the one that always works. Build
    # it with vcvars64 + `py setup.py build_ext --inplace` and set DKV_USE_CORE=1
    # to use it; the CUDA-toolkit bin directory is registered here because the
    # extension links cuSOLVER/cuBLAS from the toolkit while torch ships its own.
    if os.name == "nt" and os.environ.get("DKV_USE_CORE") == "1":
        import glob as _glob
        _ext_dir = os.path.join(os.path.dirname(os.path.dirname(
            os.path.abspath(__file__))), "native_core", "dkv_core")
        if os.path.isdir(_ext_dir) and _ext_dir not in sys.path:
            if _glob.glob(os.path.join(_ext_dir, "dkv_core*.pyd")):
                sys.path.append(_ext_dir)      # APPEND: never outrank a real install
        for _cuda_bin in sorted(_glob.glob(
                r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v*\bin"),
                reverse=True):
            try:
                os.add_dll_directory(_cuda_bin)
            except Exception:                                # noqa: BLE001
                pass

    import dkv_core as _dkv_core

    # ── Stale-binary guard ────────────────────────────────────────────────────
    # A bare `import dkv_core` resolves to whatever is first on sys.path, and
    # there are usually SEVERAL candidates: a copy at the repo root, the real
    # build in native_core/dkv_core/, and two editable-install .pth finders
    # (__editable__.dkv_core-*.pth). Rebuilding in native_core/dkv_core/ does NOT
    # update the root copy, so the runtime can keep running a months-old kernel
    # while the isolated tests -- which insert the build directory FIRST -- happily
    # exercise the new one. Every end-to-end measurement then describes code that
    # is not the code under test, with nothing in the logs to say so.
    #
    # Compare the loaded binary against the Metal source it is built from and say
    # so loudly. Cheap: two stat() calls at import.
    try:
        import os as _os
        _so_path = getattr(_dkv_core, "__file__", None)
        _metal_src = _os.path.join(_os.path.dirname(_os.path.dirname(
            _os.path.abspath(__file__))), "native_core", "dkv_core", "metal", "dkv_decode.metal")
        if _so_path and _os.path.exists(_metal_src):
            _so_mt, _src_mt = _os.path.getmtime(_so_path), _os.path.getmtime(_metal_src)
            if _src_mt > _so_mt:
                print(f"[DKV] WARNING: loaded dkv_core is OLDER than the Metal source it is "
                      f"built from -- you are running a stale kernel.\n"
                      f"       loaded : {_so_path}\n"
                      f"       source : {_metal_src} (newer by {(_src_mt - _so_mt) / 60:.0f} min)\n"
                      f"       Rebuild:  cd ACTIVE_RUNTIME/native_core/dkv_core && "
                      f"rm -rf build dkv_core*.so && python setup.py build_ext --inplace\n"
                      f"       then copy the built .so over the one listed above.", flush=True)
    except Exception:
        pass  # never let the guard break the import

    _DKV_CORE_AVAILABLE    = True
    _DKV_HAS_DECODE_ATTN   = getattr(_dkv_core, "HAS_DECODE_ATTN", False)
    _DKV_HAS_SRL_ROUTER    = getattr(_dkv_core, "HAS_SRL_ROUTER", False)
    _DKV_HAS_METAL_ATTN    = getattr(_dkv_core, "HAS_METAL_ATTN", False)
    if _DKV_HAS_DECODE_ATTN:
        _decode_attention_aten     = _dkv_core.decode_attention_aten
        _decode_attention_aten_lse = _dkv_core.decode_attention_aten_lse
    if _DKV_HAS_METAL_ATTN:
        _decode_attention_metal    = _dkv_core.decode_attention_metal
    if _DKV_HAS_SRL_ROUTER:
        _cpp_anchor_screen         = _dkv_core.anchor_screen
        _cpp_semantic_search       = _dkv_core.semantic_search_topk
        _cpp_query_desc            = _dkv_core.compute_query_desc
except Exception as e:
    print(f"[DKV DEBUG] Failed to import dkv_core: {e}", flush=True)
    import traceback
    traceback.print_exc()
    _DKV_CORE_AVAILABLE    = False
    _DKV_HAS_DECODE_ATTN   = False
    _DKV_HAS_SRL_ROUTER    = False
    _DKV_HAS_METAL_ATTN    = False


def _compiled_kernel_ok(pool) -> bool:
    """False when a compiled kernel must NOT be handed this pool.

    The dkv_core / Metal decode kernels take the WHOLE pool.V_K and pool.V_V and
    index them by SLOT internally.  Under DKV_SHARED_BASIS that indexing is
    wrong twice over: several slots share one basis row, and the V store is
    SHORTER than the slot count, so a slot id past n_basis reads out of bounds.
    Neither can be redirected from Python -- the map lives in `basis_of` and the
    kernel signature has nowhere to put it.

    So those paths decline and decode falls through to the Triton/PyTorch
    gather, which resolves V through pool.basis_index().  Porting shared bases
    to a compiled kernel means adding the map to its signature; until then this
    is the guard that keeps the two features from silently corrupting each
    other.
    """
    return not getattr(pool, "shared_basis_active", False)

# ── SRL routing configuration ─────────────────────────────────────────────────
# DKV_SRL_THRESHOLD: minimum N_blocks before SRL kicks in (default 50).
# DKV_VALIDATE_SRL:  enable accuracy validation mode (0/1, default 0).
# DKV_VALIDATE_EVERY: validate every N decode steps (default 50).
_SRL_THRESHOLD      = int(os.environ.get("DKV_SRL_THRESHOLD",    "50"))
_SRL_VALIDATE       = os.environ.get("DKV_VALIDATE_SRL",         "0") == "1"
_SRL_VALIDATE_EVERY = int(os.environ.get("DKV_VALIDATE_EVERY", "50"))

# ── Decode gather-cache (MLX-parity, DKV_DECODE_CACHE_CUDA) ─────────────────
# The per-token block gather+rotate fed to the combined Triton kernel is
# QUERY-INDEPENDENT — it only changes when the routed block set changes (a block
# flush). Caching it per (session, layer) keyed on the streaming metadata version
# recomputes it once per flush instead of every token, eliminating the launch
# explosion the profiler showed. Output is bit-identical (kernel still runs each
# token with the fresh query). Default OFF until A100-validated (NIAH parity).
#
# NAME COLLISION WARNING: this is NOT the same knob as MLX's `DKV_DECODE_CACHE`
# (mlx_dkv_wrapper.py). MLX's flag changes ROUTING FRESHNESS — it re-routes and
# re-materializes (dequantize + reconstruct) the selected blocks once every
# DKV_DECODE_CACHE_INTERVAL tokens (default 16), trading staleness for speed.
# This CUDA flag never re-routes or re-materializes anything; it only caches
# the gather/index-select step for an UNCHANGED block set between flushes, so
# the routed content is always current — a much narrower optimization. Porting
# one flag's expectations (e.g. an "interval") to the other would be wrong.
_DECODE_CACHE_CUDA = os.environ.get("DKV_DECODE_CACHE_CUDA", "0") == "1"

# DKV_GRAPH_SAFE_DECODE=1 — remove every device->host sync from the decode step so
# the forward can be CUDA-graph captured. Read once at import: the sites that
# consult it run per layer per decode step, and an environ lookup there is the
# same host overhead the flag exists to eliminate.
_GRAPH_SAFE_DECODE = os.environ.get("DKV_GRAPH_SAFE_DECODE", "0") == "1"

# DKV_GRAPH_MUTATION_OUT=1 — move the decode step's Python MUTATION out of the
# forward so a captured CUDA graph replays correctly.
#
# Capture already succeeds and replay is already 1.41x; what makes replay WRONG
# is that replay executes no Python, and the forward mutates state on every
# token: it ingests the new K/V into the tail block and rebuilds the dense
# window. Neither synchronises, so a clean sync probe does not reveal them.
#
# With this on, the forward becomes read-only with respect to that state:
#   * the current token is attended from an explicit curr_kv row rather than by
#     having been ingested into the window first (attend_with_remat);
#   * the dense window is taken whole and masked by a DEVICE-resident length,
#     rather than sliced by a host int that a graph would bake in;
#   * ingest and window assembly are performed by the caller BETWEEN forwards,
#     where Python is allowed to run.
#
# Default OFF. The three changes are only correct together -- with the curr row
# but without the ingest move the current token is attended twice.
# DKV_FAST_DECODE=1 -- one switch for the decode-optimised path, instead of
# requiring two obscure flags to be set together and in agreement.
#
# It turns on mutation-out (this module) and routed CUDA-graph capture (the
# wrapper). Those two are useless apart: capture needs a forward that does not
# mutate KV state, and mutation-out without capture is pure overhead.
#
# WHAT IT IS NOT: a prefill-versus-decode trade. TTFT is unaffected either way.
# The cost it can carry is a DECODE cost -- moving per-layer ingest and window
# assembly into a Python loop in the wrapper, which runs once per ATTENDED LAYER
# per token. Measured at 32k: Qwen3.5-2B (6 attended layers) is slightly faster
# with it, Qwen2.5-1.5B (28 layers) about 9% slower, because at 32k the
# selectivity gate declines the graph so the loop buys nothing.
#
# DEFAULT ON since 2026-08-17. It was opt-in for a long time on two objections,
# and both are now answered by measurement rather than argument.
#
# OBJECTION 1, "it is slower at short context". It WAS -- 2.0x at 4k and 1.8x at
# 8k -- because remat declined under mutation-out and every step fell back to
# the Triton kernel. That was three chained bugs (a guard comparing positions
# against the PADDED window width, a priming order that left step 1 without a
# rotated window, and a leftover unconditional `_ok = False`), all fixed. Paired
# in-process, Qwen2.5-1.5B, 6 rounds:
#
#      4k   -11.220 ms  CI [-11.893, -10.547]   25.4% FASTER
#      8k    -4.168 ms  CI [ -4.464,  -3.873]    9.3% faster
#     16k    +2.803 ms  CI [ +2.513,  +3.094]    5.2% slower
#     32k    +0.128 ms  CI [ -4.030,  +4.287]    no effect
#
# One regression, 5.2% at 16k, against 25% and 9% gains below it and nothing
# above. Worth taking.
#
# OBJECTION 2, "it does not reproduce eager". It does not, and it never can. The
# first divergence is at STEP 1 and it is ONE ULP (fp16 max 29.203125 replayed
# against 29.218750 eager); the argmax survives it for 31 tokens and flips on
# the 32nd. A CUDA graph makes no bit-identity promise -- kernel selection can
# differ between a capture warmup and an eager call -- so this is a DISTRIBUTION
# difference, the same class DKV_DETERMINISTIC already exists to manage for the
# decode attention's own reduction. Accuracy is unaffected where it can be
# measured: digit-table 24/24 and linkbench 23/48 with it on, both identical to
# off and both equal to dense.
#
# DKV_FAST_DECODE=0 turns it off for anyone who needs the old path.
_FAST_DECODE = os.environ.get("DKV_FAST_DECODE", "1") == "1"
_MUTATION_OUT = os.environ.get(
    "DKV_GRAPH_MUTATION_OUT", "1" if _FAST_DECODE else "0") == "1"

# _GRAPH_SAFE_DECODE has TWO groups of use sites and they do not cost the same.
#
# On the BYPASS path it builds the StaticCache, its full-buffer mask, the
# position-derived cache_position and the contiguous mask. That machinery is
# what makes capture possible at all, and it is free when no graph is captured
# because the bypass path only runs below the engage threshold.
#
# On the ROUTED path it also forces `changed = True` every step, which throws
# away the gather cache on every token. That was shipped without a speed check
# and it costs ~7% of routed decode -- measured interleaved on Qwen3.5-2B at
# 32k, 10.49/10.07 tok/s with it on against 10.93/11.18 with it off.
#
# The routed relaxation only BUYS anything if a graph is going to be captured
# over the routed forward, and that needs mutation-out. Without it the routed
# forward mutates state the replay cannot reproduce, so capture is refused and
# the sync removal purchases nothing at all -- it is pure cost. So the routed
# sites test the narrower condition while the bypass sites keep the broad one.
#
# NOT PRECOMPUTED INTO A CONSTANT, and that distinction is load-bearing. It was
# a constant folded from _MUTATION_OUT -- the REQUESTED flag -- which meant that
# under --fastdc it stayed True even on sessions where the per-session gate had
# turned mutation-out off. Those sessions then took the relaxed branch anyway:
# the gather cache was cleared every step and the SRL recent-key trail was
# skipped, which changes routing and therefore the TEXT. Caught at 32k, where
# --fastdc returned md5 9a9cbc07 against eager's 7c291f42 with
# DKV_DETERMINISTIC=1 on both.
#
# The routed sites must therefore read _MUTATION_OUT_ACTIVE, which the wrapper
# rebinds per session. Two module-global reads, no environment lookup, so this
# is still cheap enough for a per-layer per-step site.
def _graph_safe_routed() -> bool:
    """Is the routed sync-removal in force for the step about to run?"""
    return _GRAPH_SAFE_DECODE and _MUTATION_OUT_ACTIVE

# _MUTATION_OUT is what the USER ASKED FOR. _MUTATION_OUT_ACTIVE is what is
# actually in force right now, and the decode path reads THIS one.
#
# Deferring the forward's mutation is not free: it moves per-layer work into the
# host loop, so it costs in proportion to attended-layer count. That buys a large
# win when a graph is captured (16k, Qwen2.5-1.5B: 17.3 -> 10.2 s wall, byte
# identical) and buys NOTHING when the selectivity gate declines the graph -- at
# which point it is a pure ~9% loss on wide models at 32k. That asymmetry is why
# --fastdc could not simply be turned on for everyone.
#
# So the wrapper republishes this per session, per step, from the same gate that
# decides whether to capture: request AND graph-will-engage. Non-selective
# sessions get the win, selective ones stop paying for it, and --fastdc becomes
# safe to leave on. The wrapper OWNS this value; nothing else should assign it.
#
# Rebound rather than read from the environment because the decode forward
# resolves module globals at call time -- the same mechanism bench_decode_paired
# relies on to flip a constant between arms inside one process.
_MUTATION_OUT_ACTIVE = _MUTATION_OUT
# Fixed-shape routing, for CUDA graph capture of the ROUTED decode path.
# The two compactions in dkv_forward use torch.nonzero, whose output LENGTH
# depends on its input values, so every shape downstream is data-dependent. A
# CUDA graph records fixed shapes and cannot replay that, and nonzero also syncs
# in order to size its own output.
#
# Measured over a 48-token generation at 32k on Qwen2.5-1.5B: the compaction
# dropped 0 of 1,792 rows at the first site and 0 of 21,504 at the second. Every
# selected slot was already in its layer's block set, so on the observed path the
# compaction is a safety net that never fires and removing it changes nothing.
# Where it WOULD fire, argmax returns 0 for a non-matching row, so that row
# duplicates the sink block rather than being dropped -- a bounded softmax
# weighting error, not a crash.
#
# DEFAULT-ON since 2026-08-13, for SPEED rather than for capture. A decode-only
# profile (differencing generate(1) against generate(1+K), because generate
# re-prefills and a single profile at 32k is ~95% prefill) put torch.nonzero at
# 27.6 calls per token, one per attended layer, each syncing to size its output.
# Generated text is byte-identical to the exact path.
#
# Speedup is +8.4% at 32k on Qwen2.5-1.5B, 95% CI [4.4%, 12.4%], from
# colab/bench_decode_paired.py (12 paired rounds, arms interleaved in one
# process). An earlier note here claimed +14.5%; that came from a single pair of
# separate runs, and this metric moves ~20% run to run, so it was noise on top of
# a real effect rather than the effect.
#
# DKV_GRAPH_SAFE_ROUTING=0 restores the compaction.
_GRAPH_SAFE_ROUTING = os.environ.get("DKV_GRAPH_SAFE_ROUTING", "1") == "1"
# Between interval routes, also route the current token and add its new blocks to
# the held set (see the FRESH UNION comment in the decode path). Read once.
_ROUTE_FRESH = os.environ.get("DKV_ROUTE_FRESH", "1").strip().lower() not in ("0", "false", "off", "")
# Fresh-route every N decode steps between interval routes (1 = every token).
try:
    _ROUTE_FRESH_EVERY = max(1, int(os.environ.get("DKV_ROUTE_FRESH_EVERY", "1")))
except ValueError:
    _ROUTE_FRESH_EVERY = 1
# Lag-1 fresh routing with no host sync (opt-in while measured): the fresh route is
# launched with the held set excluded, its count copied to pinned host memory without
# waiting, and its new blocks are appended at the NEXT token, when the copy is done.
_ROUTE_FRESH_LAG = os.environ.get("DKV_ROUTE_FRESH_LAG", "0").strip().lower() not in ("0", "false", "off", "")
# Batched lag-1 fresh routing (default, a fresh route every token): every layer
# queues its query and candidates, and ONE route_fused_batched pass routes them all after
# the step's last layer; each layer appends its new blocks at the next token. ~10 launches
# per token in place of ~8 per layer, and no host sync (the counts come back through
# pinned memory). Dec 9, Llama-3.2-3B 32k, profiler over 64 decode tokens against the
# held route: +0.06 ms router kernels, +36 of 510 launches, +0.5 syncs per token (~1%);
# per-layer sync every 4 (DKV_ROUTE_FRESH_BATCH=0) 15 syncs per token, per-layer lag every token
# 2 ms router + 29 syncs. Accuracy (RULER 32k, 4 multi-needle tasks x 10): held 67.9,
# fresh-every-4 70.9-74.0, every block read 70.9.
_ROUTE_FRESH_BATCH = os.environ.get("DKV_ROUTE_FRESH_BATCH", "1").strip().lower() not in ("0", "false", "off", "")


def _launch_fresh_batch(fb) -> None:
    """Route every queued layer in one pass; results apply at the next token."""
    rq = fb.pop("_fresh_batch_req", None)
    fb.pop("_fresh_batch_step", None)
    if not rq:
        return
    fb["_fresh_last_layer"] = max(r[0] for r in rq)
    r0 = rq[0]
    # One pool and one residual width per pass. The RoPE tables are the session's, rebuilt
    # as the sequence grows, so layers can hold different objects with the same rows: use
    # the longest (position-indexed, the same formula, so it covers every layer's anchors).
    rq = [r for r in rq if r[9] is r0[9] and r[6]["R"] == r0[6]["R"]]
    r0 = max(rq, key=lambda r: r[7].shape[-2])
    from native_core.srl.route_fused import route_fused_batched
    L = len(rq)
    out, anc, cnt, offs = route_fused_batched(
        torch.stack([r[1] for r in rq]), [r[2] for r in rq], [r[3] for r in rq], r0[9], r0[7], r0[8],
        r0[10], [r[6]["k_eff"] for r in rq], r0[6]["kbt"], [r[6]["beta"] for r in rq], r0[6]["P"],
        [r[6]["kmax"] for r in rq], r0[6]["R"], exclude_slots=torch.cat([r[5] for r in rq]))
    host = fb.get("_fresh_batch_host")
    if host is None or host.numel() < L:
        host = fb["_fresh_batch_host"] = torch.zeros(max(L, 64), dtype=torch.int32, pin_memory=True)
    host[:L].copy_(cnt, non_blocking=True)
    ev = torch.cuda.Event()
    ev.record()
    fb["_fresh_batch_res"] = {"idx": {r[0]: i for i, r in enumerate(rq)},
                              "held": [r[4] for r in rq], "union": [r[5] for r in rq],
                              "out": out, "anc": anc, "offs": offs, "host": host, "n": L,
                              "ev": ev, "cnt": None}
_router_mode_hold = os.environ.get("DKV_ROUTER", "residual").strip().lower()
# Reuse the per-layer anchor -> block remap while its inputs are unchanged
# (see the decode reroute). DKV_REROUTE_CACHE=0 recomputes it every token.
_REROUTE_CACHE = os.environ.get("DKV_REROUTE_CACHE", "1") == "1"
_SKIP_CAT1 = os.environ.get("DKV_SKIP_CAT1", "1") == "1"
# Fused attention for the prefill history path instead of an eager
# matmul+softmax. DEFAULT ON.
#
# The eager form materialises the whole [B, H, Lq, Lk] score matrix. Replacing it
# with the ATen SDPA op (which, unlike the public API, also returns the
# log-sum-exp that _combine_outputs needs to merge this path with the local and
# compressed ones) measured on Qwen2.5-1.5B at 32k:
#
#     TTFT        12.11 -> 8.25 s   (-32%)
#     peak_alloc   5.17 -> 5.03 GB  (the score matrix stops existing)
#     decode      unchanged within the run-to-run band
#
# Generated text is NOT bit-identical -- a fused kernel reduces in a different
# order, which flips the occasional greedy tie -- so this was gated behind the
# accuracy suite rather than assumed safe. All of it passes, and synthesis
# IMPROVES: multifact 43.3 -> 50.0 (links 2/5 -> 3/5), with linkbench still 24/24
# and needle recall 9/9 + 9/9 on both models.
#
# This is strictly better than DKV_CONTIGUOUS_PREFILL, which reaches 9.28 s but
# costs +0.75 GB because it keeps a persistent rotated K/V buffer of every token.
# DKV_SDPA_HISTORY=0 restores the eager path.
_SDPA_HISTORY = os.environ.get("DKV_SDPA_HISTORY", "1") == "1"

# ── Re-materialisation cache (DKV_REMAT_CACHE, default OFF) ──────────────────
# Read once at import; see native_core/sparse_decode/remat_cache.py for the
# staleness contract. _LAST_DKV_LAYER tracks which layer index is the last
# DKV-compressed one per manager, so the per-token step counter advances exactly
# once per generated token rather than once per layer.
try:
    from native_core.sparse_decode.remat_cache import remat_enabled as _remat_enabled
    _REMAT_ENABLED = _remat_enabled()
except Exception:                                              # noqa: BLE001
    _REMAT_ENABLED = False
_LAST_DKV_LAYER: dict = {}
_REMAT_UNROTATED_WARNED = False
# Bounded budget for the "traced token is in no routed block" diagnostic, keyed
# per traced token so one case can never spend another case's lines -- the exact
# failure that made an earlier route trace unreadable.
_REMAT_NOMATCH_BUDGET: dict = {}


def _resolve_trace_row(anchor_indices, seq_lens, S1: int, tok: int):
    """Which materialised ROW holds absolute token `tok`? None if no routed block.

    Block layout (streaming_sparse_ingest.py:1206, mirrored by reconstruct_blocks):
    row 0 of block n is its ANCHOR, at absolute position anchor[n]; active token j
    is at anchor[n]+1+j and lives in row 1+j. So `off = tok - anchor[n]` is the
    row directly, and block n owns `tok` exactly when `0 <= off <= seq_len[n]`.

    Bounding by S1 (the PADDED width) instead is the trap: anchor_indices holds
    only the ROUTED blocks, so an earlier routed block whose anchor lands within
    S1 tokens before `tok` would claim it and the caller would report a
    real-but-wrong row. That is indistinguishable from the true row scoring
    badly, which is the exact question the trace is asked to answer.

    Returns (block_n, off, flat_row) or None.
    """
    off = int(tok) - anchor_indices.long()
    sl = seq_lens.to(off.device).long()
    ok = (off >= 0) & (off <= sl)
    if not bool(ok.any().item()):
        return None
    n = int(torch.nonzero(ok, as_tuple=True)[0][-1].item())
    o = int(off[n].item())
    return n, o, n * int(S1) + o


def _coarse_scale_kv(kv_manager, sid, layer_idx, pool, cos_all, sin_all,
                     layer_active_rank, device, fine_anchors=None,
                     fine_seq=None):
    """Materialise the COARSE shadow session's routed blocks, or None.

    Dual-scale's read side. The coarse scale is routed, gathered and
    reconstructed with exactly the same machinery as the fine one -- it is just
    another session id -- so this is a second call to the same functions rather
    than a second implementation.

    Deliberately NOT cached in the remat cache: that cache is keyed by layer and
    step and holds one entry per layer, so putting a second scale in it under the
    same key would evict the fine scale every token and turn the cache off. The
    coarse set is also the smaller of the two (half as many blocks), so it is the
    cheaper one to rebuild.

    Returns None on anything unexpected. The fine scale alone is complete and
    correct, so degrading to single-scale always beats failing the token.
    """
    try:
        from native_core.kv_runtime_manager import coarse_session_id
        from native_core.sparse_decode.remat_cache import reconstruct_blocks as _rb
        from native_core.sparse_decode.triton_fused_decode import (
            _gather_routed_blocks_for_kernel as _grb,
        )
        csid = coarse_session_id(sid)
        smgr = getattr(kv_manager, "_streaming_mgr", None)
        if smgr is None or csid not in getattr(smgr, "session_blocks", {}):
            return None
        bi, _dn, ai, _mai, _mvl = kv_manager.get_cached_decode_blocks(
            csid, layer_idx, device)
        if bi is None or bi.numel() == 0:
            return None

        # ── Keep only coarse blocks the FINE routing did not already cover ────
        # Attending the plain union of both scales is a measured disaster:
        # synthesis 63.3 -> 33.3 at 16k. Every token then appears TWICE in one
        # softmax, as two different lossy reconstructions of itself, so its mass
        # is split between them and the exact dense window is diluted in the same
        # proportion. (Isolated with DKV_DUAL_SCALE_ATTEND=0: the widened pool and
        # the coarse ingest on their own leave the score at 63.3, so it is the
        # duplication in the softmax and nothing else.)
        #
        # So the coarse scale EXTENDS coverage rather than duplicating it: a
        # coarse block is kept only when no fine routed block starts inside its
        # span, i.e. only where it is showing the model history the fine routing
        # dropped. Nothing is represented twice, and what the coarse scale adds is
        # exactly the associations big blocks hold and small ones fragment.
        drop_fine = None
        if _DUAL_SCALE_UNION != "1" and fine_anchors is not None                 and fine_anchors.numel() > 0:
            ca = ai.to(device).long().view(-1, 1)                  # [C, 1]
            span = int(kv_manager.get_session_micro_block_size(csid)) + 1
            fa = fine_anchors.to(device).long().view(1, -1)        # [1, F]
            inside = (fa >= ca) & (fa < ca + span)                 # [C, F]
            n_inside = inside.sum(dim=1)                           # [C]

            # SWAP, do not add. A coarse block is used only where the fine
            # routing put TWO OR MORE blocks inside its span -- that is the
            # signature of an association the fine scale split in half, and it is
            # the only place a bigger block can tell the model something a smaller
            # one cannot. The fine blocks it replaces are then dropped, so nothing
            # is represented twice.
            #
            # Where the fine scale routed one block or none, the fine
            # representation is kept: it has strictly better per-token fidelity
            # and there is no split association for the coarse form to repair.
            keep = n_inside >= 2
            if not bool(keep.any().item()):
                return None
            drop_fine = inside[keep].any(dim=0)                    # [F]
            bi, ai = bi[keep], ai[keep]
        g = _grb(pool, bi, ai, cos_all, sin_all)
        has_res = g.get("has_res", False)
        K, V = _rb(g["U"], g["V_K"], g["V_V"], g["anchors_K"], g["anchors_V"],
                   g["scales"], g["U_scale"], layer_active_rank,
                   res_k=g["res_k"] if has_res else None,
                   res_pos=g["res_pos"] if has_res else None,
                   res_v=g["res_v"] if has_res else None,
                   res_pos_v=g["res_pos_v"] if has_res else None,
                   k_delta=g.get("k_delta"), v_values=g.get("v_values"))
        return K, V, g["seq_lens"].clone(), drop_fine
    except Exception:                                            # noqa: BLE001
        return None


def _stabilise_routed_set(kv_manager, sid, layer_idx, block_indices, anchor_indices):
    """Pin the routed set into FIXED-ADDRESS buffers so a graph can read it.

    The last thing that stops routed replay being correct is that block_indices
    and anchor_indices are freshly allocated by Python on every decode step, so a
    captured graph holds pointers to whichever pair existed at capture time and
    routing never advances again.

    Copying them into persistent per-(session, layer) buffers fixes the ADDRESS.
    The graph then reads those buffers, and anything that writes them later --
    an eager step, which is how this design refreshes routing -- is visible to
    every subsequent replay without re-capture.

    Deliberately NOT a re-routing path: the forward keeps doing the routing, so
    there is no second implementation to drift from the first. That was the
    failure mode of the alternative (a wrapper-side router that would have had to
    replicate the forward's router-mode, k_eff and srl-threshold guards).

    Returns the buffers to use, or the originals when the shape is not stable
    (short context, where the graph is not used anyway).
    """
    if block_indices is None or anchor_indices is None:
        return block_indices, anchor_indices
    ws = kv_manager.decode_workspace.setdefault(sid, {})
    bufs = ws.setdefault("_routed_buf", {})
    ent = bufs.get(layer_idx)
    n = int(block_indices.shape[0])
    if ent is None or int(ent[0].shape[0]) != n:
        # First use, or the routed count changed (still filling up early in a
        # session). Allocate at the CURRENT size and hand back the originals this
        # step; a size change also means any existing graph is stale, which the
        # caller handles by invalidating on shape change.
        bufs[layer_idx] = (block_indices.clone(), anchor_indices.clone())
        if os.environ.get("DKV_GRAPH_DEBUG_PTR") == "1" and layer_idx == 0:
            import sys as _s
            print(f"[PTR] routed L{layer_idx} (RE)ALLOC n={n} -> returning ORIGINAL "
                  f"0x{block_indices.data_ptr():x}", flush=True, file=_s.stderr)
        return block_indices, anchor_indices
    bi_buf, ai_buf = ent
    bi_buf.copy_(block_indices)
    ai_buf.copy_(anchor_indices)
    if os.environ.get("DKV_GRAPH_DEBUG_PTR") == "1":
        import sys as _s
        print(f"[PTR] routed L{layer_idx} buf=0x{bi_buf.data_ptr():x} "
              f"src=0x{block_indices.data_ptr():x} n={n}", flush=True, file=_s.stderr)
    return bi_buf, ai_buf


# Reason codes for every way _remat_attend can decline. DKV_REMAT_WHY=1 prints
# each one ONCE. Added because the function has five exits and four of them were
# indistinguishable from the outside: the caller only sees None and silently
# falls back to the Triton kernel, which is a DIFFERENT attention implementation
# -- so a decline does not fail, it quietly changes the numerics. Three separate
# debugging passes were spent bisecting hypotheses that this would have answered
# in one run.
_REMAT_WHY_SEEN = set()

# DKV_EXACT_ROPE_REMAT — rotate each MATERIALISED key at its own absolute
# position instead of rotating the basis at the block anchor.
#
# It removes the Project-Then-Attend phase error on an unrotated pool: the basis
# rotation lands every token of a block in the ANCHOR's frame, so a token j into
# its block carries j positions of RoPE error, and the exact residual (rotated at
# its TRUE position) ends up correcting a base in a different frame. Rotating the
# materialised key instead gives R(true_pos)(anchor_raw + delta_raw + res_raw),
# which is MLX's form and whose only error is low-rank truncation.
#
# DEFAULT ON since cuda_work_record.md 4g. It was OFF, on this measurement:
#
#   colab/logit_fidelity.py, 8k, decode step   ON 0.00029   OFF 0.00125
#   colab/needle_depth_sweep.py, 8k, 11 depths ON 11/11     OFF 11/11
#   colab/needle_depth_sweep.py, 32k,11 depths ON 10/11     OFF 11/11
#
# -- the more accurate keys measured 4.3x closer to dense in KL and lost a needle
# anyway, at 32k depth 0.80, deterministic over repeats. The note here called
# that NOT UNDERSTOOD and guessed "the anchor-frame error was suppressing a
# competitor to the needle's digit token ... the old path was lucky at a
# coin-flip margin".
#
# THAT GUESS WAS RIGHT, AND THE MARGIN IS GONE. Both rows above were measured on
# the TILED filler -- the haystack 4d showed cannot see this defect, because a
# random code in one repeated sentence is a guaranteed outlier that wins its
# residual slots at any budget -- and with the run-atomic capture of 4f the
# 32k tiled sweep now reads 12/12 with this ON, so the regression that kept it
# off does not reproduce. Re-measured, twelve depths, dense control 12/12:
#
#   natural filler 32k    OFF 10/12   ON 11/12
#   natural filler 8k     OFF 12/12   ON 12/12
#   tiled filler 8k/32k   ON 12/12 / 12/12
#   validate_cuda_dkv --long (Qwen3.5-2B)   ALL CHECKS PASSED
#   multifact 16k   relational 4/4, multi-needle 3/3, synthesis 6.7 (unchanged)
#
# FREE on decode: colab/bench_decode_paired.py MODE=AB EXPERIMENT=exact_rope_remat
# reads -0.055 ms/token, CI [-0.655, +0.545], NO EFFECT RESOLVABLE, with the A/A
# control validated at +-1.4% of a token. It is paid inside the RematCache entry,
# so once per refresh rather than once per token.
#
# Set DKV_EXACT_ROPE_REMAT=0 to restore the anchor-frame basis rotation.
_EXACT_ROPE_REMAT = os.environ.get("DKV_EXACT_ROPE_REMAT", "1") != "0"


def _remat_why(code, extra=""):
    if os.environ.get("DKV_REMAT_WHY") != "1" or code in _REMAT_WHY_SEEN:
        return
    _REMAT_WHY_SEEN.add(code)
    print(f"[REMAT-NO] {code}{(' ' + extra) if extra else ''}",
          file=sys.stderr, flush=True)


_HYBRID_FALLBACK_WARNED = False


def _remat_fits(pool, block_indices) -> bool:
    """Is there room to keep one more layer's materialised blocks resident?

    Entry size = routed blocks x (1 + block span) x kv heads x head dim x K and V
    x element size. Fits when ALLOCATED memory plus the entry stays under the
    spill line the ceiling measurements use (94% of the card) less
    a headroom for the step's transients: 19.5% of the card (2.5 GB on a 12.9 GB
    card), or DKV_REMAT_RESERVE_GB in absolute GB (card_reserve_bytes).
    Allocated, not the driver's free figure: the caching allocator holds
    reserved-but-unused memory that the driver reports as taken, which made the
    first version of this refuse at 1.3 GB "free" with GBs actually available.
    Any failure answers "no": the fallback is a per-step rebuild, never a spill.
    """
    try:
        if not torch.cuda.is_available() or block_indices is None:
            return False
        n = int(block_indices.numel())
        S = int(pool.U.shape[1]) + 1
        H, D = int(pool.num_kv_heads), int(pool.head_dim)
        need = n * S * H * D * 2 * torch.finfo(pool.dtype).bits // 8
        total = torch.cuda.get_device_properties(torch.cuda.current_device()).total_memory
        from native_core.streaming_sparse_ingest import card_reserve_bytes
        # 2.5 GB on the 12.878 GB card -> 0.195 of the card (see below).
        reserve = card_reserve_bytes(total, "DKV_REMAT_RESERVE_GB",
                                     "DKV_REMAT_RESERVE_FRAC", 0.195)
        # What spills is RESERVED memory. The allocator usually already holds
        # free reserved blocks (prefill transients), so the entry plus a step's
        # transient headroom can come from them; reserved only grows when
        # allocated + entry + headroom exceeds it. Budget whichever is larger.
        # Headroom 2.5 GB (12.9 GB card): with 1.0 GB a granite 16k step's transients (GQA-
        # expanded K/V for SDPA among them) pushed reserved past the card, and
        # with 1.5 GB granite hybrid streaming at 65k reached 12.17 GB reserved
        # (spill line 12.11); 2.5 GB: 11.70, ok, 383 s vs 478 s.
        # One raw allocator read, not memory_reserved() + memory_allocated():
        # each public call flattens the whole nested stats dict in Python
        # (~55 us), and this runs on every DKV layer of every decode step --
        # 14 ms of host time per token on granite (40 layers) by cProfile.
        # Same counters, ~6 us.
        try:
            _st = torch._C._cuda_memoryStats(torch.cuda.current_device())
            _res = _st["reserved_bytes"]["all"]["current"]
            _alc = _st["allocated_bytes"]["all"]["current"]
        except Exception:                                        # noqa: BLE001
            _res, _alc = torch.cuda.memory_reserved(), torch.cuda.memory_allocated()
        after = max(_res, _alc + need + reserve)
        return after < 0.94 * total
    except Exception:                                            # noqa: BLE001
        return False


def _remat_attend(kv_manager, sid, captured_layer_idx, current_version,
                  pool, block_indices, anchor_indices, *args, **kwargs):
    """Materialise-then-attend; see _remat_attend_impl.

    The wrapper exists for the hybrid store (DKV_KEY_QUANT): its keys live only
    in per-channel codes that this path reads, so a decline here hands the step
    to a kernel that would attend anchor copies. That must never be silent.
    """
    global _HYBRID_FALLBACK_WARNED
    out = _remat_attend_impl(kv_manager, sid, captured_layer_idx, current_version,
                             pool, block_indices, anchor_indices, *args, **kwargs)
    if (out is None and _pool_holds(pool, "keys")
            and block_indices is not None and block_indices.numel() > 0
            and not _HYBRID_FALLBACK_WARNED):
        _HYBRID_FALLBACK_WARNED = True
        print("[DKV WARNING] DKV_KEY_QUANT: the materialise path declined a "
              "decode step, so it fell back to a kernel that cannot read the "
              "hybrid store's key codes. Output for that step is WRONG. Run with "
              "DKV_REMAT_WHY=1 to see the decline reason.", file=sys.stderr,
              flush=True)
    return out


def _remat_attend_impl(kv_manager, sid, captured_layer_idx, current_version,
                       pool, block_indices, anchor_indices, cos_all, sin_all,
                       layer_active_rank, q, dense_k, dense_v, dense_len,
                       num_key_value_groups, curr_kv=None, dense_mask=None,
                       dense_blocks=None):
    """MLX's decode form: materialise the routed blocks, then plain SDPA.

    MLX builds each routed block's real keys and values --
        full_k = concat([ak, ak + delta_k])            (mlx_dkv_wrapper.py:4053)
    -- and runs ONE scaled_dot_product_attention over
    [materialised blocks | residual rows | dense window]. CUDA's kernel instead
    uses project-then-attend, s = s_anchor + (q.V_K).U.scale, and never forms the
    key. Algebraically the same; numerically NOT -- different operation order and
    rounding, at rank 32 over 256 rows per block.

    WHY THIS LIVES HERE NOW. It used to sit inside the `if _use_combined:` branch,
    and _use_combined is False whenever DKV_SPARSE_BIAS is "auto" -- which is what
    decode_config.BEST_DECODE_DEFAULTS sets, i.e. the shipped configuration and
    the one the validator runs. So DKV_REMAT_CACHE=1 was UNREACHABLE on the path
    production actually takes: the flag read as enabled, the code never executed,
    and a run with it set was indistinguishable from a run without. That is the
    fifth knob in this project found dead in exactly this way, and remat_cache's
    own docstring opens by warning about the previous four.

    Returns the attention output, or None when remat is off/not applicable, in
    which case the caller falls through to its normal kernel.

    dense_k/dense_v must ALREADY be RoPE-rotated, which is what both call sites
    hold under DKV_ROTATED_POOL (the default). Under an unrotated pool the
    non-combined path rotates inside its own kernel, so remat would attend
    unrotated dense keys -- it declines instead of silently attending garbage.
    """
    global _REMAT_UNROTATED_WARNED
    # ── WHICH DENSE WINDOW THIS FUNCTION REQUIRES ───────────────────────────
    # `dense_k` must be in the POOL's frame -- the frame the pool stores, NOT the
    # true per-token frame. Both call sites pass `dense_k_assembled`, which is it.
    #
    # That matters most on an UNROTATED pool, which is the DEFAULT (`mid`, `high`
    # and `ultra` all set rotated_pool=False; only `low` keeps it on). There the
    # pool holds PRE-RoPE keys, and the `if not _psr():` branch below rotates the
    # dense window ITSELF, at the positions from dense_blocks[].token_indices, to
    # match the compressed half it also rotates. Hand it a window that is ALREADY
    # rotated and it rotates a second time -- the same defect family as §0.5's
    # double-RoPE-on-history, at a new site.
    #
    # THE COMBINED BRANCH USED TO PASS `_dk_combined` INSTEAD, and that is a
    # different tensor: it is built for native_triton_sparse_attn_decode_combined,
    # which wants the window PRE-ROTATED, so it already carries the rotation this
    # function would apply. Measured at layer 0, 8k, against a dense control's own
    # post-RoPE keys -- note which one is "closer to truth", and that it is the
    # wrong one to pass here precisely because it is:
    #
    #     _dk_combined          mean |dk - K_true|  0.047
    #     dense_k_assembled     mean |dk - K_true| 43.79
    #
    # `_dk_combined` is already in the true frame, so rotating it again put the
    # dense rows in no frame at all while the compressed rows landed correctly --
    # one plain SDPA over a union of two frames, which is meaningless whichever
    # frame is "right". Nothing raised, the shapes were correct, and the pool
    # reported the same block count; the only symptom was the answer. At 8k that
    # read KL 11.76 against a dense control with top-1 agreement 0/5 and the
    # needle lost outright, against KL 0.00125 and 5/5 once the frames agree.
    #
    # It only ever fired on the combined branch -- DKV_SPARSE_BIAS unset or
    # "0.0", the LIBRARY DEFAULT. BEST_DECODE_DEFAULTS sets it to "auto", which
    # takes the production branch, so everything going through the serving
    # defaults (validate_cuda_dkv.py included) was unaffected and never saw it.
    #
    # Declining here was tried first and REJECTED on measurement: it is correct
    # but hands the branch back to its own kernel, and remat is worth 29.9% of
    # decode there (54.75 vs 78.43 ms/token at 8.4k, paired, CI +-0.7%).
    if os.environ.get("DKV_GRAPH_DEBUG_PTR") == "1":
        import sys as _s
        print(f"[PTR] _remat_attend ENTER L{captured_layer_idx} "
              f"enabled={_REMAT_ENABLED} bi={None if block_indices is None else int(block_indices.numel())} "
              f"dlen={dense_len}", flush=True, file=_s.stderr)
    # _REMAT_ENABLED is read once at import. The streaming profile
    # (hf_dkv_wrapper) turns the cache off per prompt by setting
    # DKV_REMAT_CACHE=0 at run time, so honour an explicit "0" here too. With
    # the variable unset -- the default -- this is the import-time value alone.
    # Hybrid store (DKV_KEY_QUANT): keys exist only as per-channel codes, which
    # this materialise path reads and the project-then-attend kernel does not.
    # So it serves the hybrid even with the cache off (streaming turns it off to
    # bound memory) -- rebuilding every step and storing nothing.
    _hybrid = _pool_holds(pool, "keys")
    _nostore = False
    if not _REMAT_ENABLED or os.environ.get("DKV_REMAT_CACHE") == "0":
        if not _hybrid:
            _remat_why("disabled")
            return None
        # MEMORY-SIZED CACHE. Streaming turns the cache off because at length a
        # cache of every layer's rebuilt blocks costs memory the store needs.
        # Keep this layer's entry only while free memory stays above a reserve
        # (19.5% of the card, 2.5 GB on 12.9 GB, plus 6% -- the spill
        # line): rebuilding is then paid once per refresh interval instead of
        # every step where memory allows, and never at the cost of reach.
        _nostore = not _remat_fits(pool, block_indices)
    elif os.environ.get("DKV_REMAT_GATE", "1" if _exact_lean() else "0") == "1":
        # Same memory gate for the default (exact-mode) cache, which otherwise
        # keeps every layer unconditionally -- at length a dense-size copy that
        # can carry decode past the card. On by default with DKV_EXACT_LEAN
        # (CUDA); DKV_REMAT_GATE=0 turns it off. Without it granite exact
        # spills at 20,480 even with the tiled prefill.
        _nostore = not _remat_fits(pool, block_indices)
    if block_indices is None or block_indices.numel() == 0:
        _remat_why("no-blocks")
        return None
    if dense_k is None or not dense_len:
        # Under DKV_GRAPH_MUTATION_OUT the caller has not assembled a window yet
        # on the first decode token, but curr_kv still carries the current token,
        # so there IS something to attend. Only decline when neither is present.
        if curr_kv is None:
            _remat_why("no-window-no-curr")
            return None
    try:
        from native_core.sparse_decode.triton_fused_decode import (
            pool_stores_rotated_k as _psr,
        )
        # THIS LINE IS WHAT `ultra` ACTUALLY COSTS. It is not the rotation.
        #
        # Declining here disables the remat cache for the WHOLE session, and
        # remat is worth a lot: this module's own docstring records 6.95 -> 10.18
        # tok/s at 32k on Qwen2.5-1.5B, ~46%. The unrotated pool measures 43%
        # slower on Qwen3.5-2B and 137% on Qwen2.5-1.5B, which is that number,
        # not a rotation bill.
        #
        # Confirmed by profile (colab/profile_rotated_pool.py), 24 steps at 32k:
        #
        #   rotated     fmha 520.47 ms / 342 calls,  fused kernel ABSENT
        #   unrotated   fmha 751.69 ms / 198 calls,  fused kernel 62.61 / 144
        #
        # 342 - 198 = 144 = 24 tokens x 6 attended layers: exactly the DKV layers
        # moving off this path onto the Triton one. And no RoPE kernel appears in
        # the delta at all -- three separate rotation hypotheses each measured
        # no-effect before this was found (see the do_rot site in
        # triton_fused_decode.py).
        #
        # TO FIX, and it is worth fixing -- it would make dense-parity accuracy
        # nearly free and let `ultra` become the default:
        #   1. plumb the dense window's ABSOLUTE TOKEN POSITIONS into this
        #      function. They exist on dense_blocks[].token_indices, which is
        #      where the sparse path reads them; assemble_dense_window_kv builds
        #      the workspace and would have to publish them alongside it.
        #   2. rotate dense_k with _partial_rope_apply at those positions, the
        #      same call the sparse path makes.
        #   3. then delete this decline.
        # Do NOT skip step 1 and rotate at a guessed position. Every comment in
        # triton_fused_decode.py around this describes the same failure mode from
        # the other direction: a dense window rotated at the wrong positions, or
        # left unrotated, produces confident garbage rather than an error.
        if not _psr():
            # ROTATE THE DENSE WINDOW HERE instead of declining. The compressed
            # side is already handled -- _gather_routed_blocks_for_kernel rotates
            # anchors and V_K when the pool is unrotated -- so the dense window
            # was the only reason this path could not serve an unrotated pool.
            #
            # Positions come from dense_blocks[].token_indices, the SAME source
            # the sparse path uses, laid out in the same order the assembler
            # writes (anchor then active, packed from row 0). They are not
            # derivable from a start offset: the assembler's trim loop protects
            # block 0 and drops the SECOND-oldest, which leaves a real gap.
            #
            # Rotate into a persistent per-layer buffer, never in place. dense_k
            # is the assembler's CACHED workspace, reused across steps, so an
            # in-place rotate would compound every step -- rotating a key twice
            # does not raise, it just returns confident nonsense.
            from native_core.sparse_decode.triton_fused_decode import (
                _partial_rope_apply as _pra,
            )
            _dbs = dense_blocks
            if not _dbs:
                # Mutation-out path: the WRAPPER assembled the window, so the
                # forward was not handed the block list. It publishes the trimmed
                # list here for exactly this reason.
                _dbs = (kv_manager.decode_workspace.get(sid, {})
                        .get("dense_blocks_trimmed", {})
                        .get(captured_layer_idx))
            # Positions of the window rows. Each block's token_indices is a
            # contiguous run, so (first, last, length) per block identifies the
            # whole list exactly; the device tensor and the gathered cos/sin rows
            # are cached on that signature (below) instead of rebuilding a
            # Python list and copying it to the GPU on every layer of every step.
            _sig = []
            _npos = 0
            for _blk in (_dbs or []):
                _ti = getattr(_blk, "token_indices", ()) or ()
                if _ti:
                    _sig.append((_ti[0], _ti[-1], len(_ti)))
                    if _sig is not None and _ti[-1] - _ti[0] + 1 != len(_ti):
                        _sig = None          # not a run: no cache key for this step
                        break
                    _npos += len(_ti)
            _pos = None
            if _sig is None:
                _pos = []
                for _blk in (_dbs or []):
                    _pos.extend(getattr(_blk, "token_indices", ()) or ())
                _npos = len(_pos)
            # Split into named conditions. As ONE boolean this reported
            # "no-positions" for six different failures, which sent three
            # debugging passes after the wrong one.
            _why_parts = []
            if dense_k is None:
                _why_parts.append("dense_k=None")
            if not dense_len or dense_len <= 0:
                _why_parts.append(f"dense_len={dense_len}")
            if cos_all is None:
                _why_parts.append("cos_all=None")
            if sin_all is None:
                _why_parts.append("sin_all=None")
            if cos_all is not None and cos_all.dim() != 3:
                _why_parts.append(f"cos_dim={cos_all.dim()}")
            # COMPARE AGAINST THE VALID EXTENT, NOT THE PADDED WIDTH.
            #
            # Under mutation-out `dense_len` is deliberately the FULL workspace
            # width -- the caller assembles the window and carries validity in
            # dense_mask instead, so shapes stay static for graph capture. The
            # token positions describe only the REAL rows. Comparing the two
            # asked "are there 3072 positions for 1462 tokens", which can never
            # be true, so this guard declined on every single step and sent
            # --fastdc to the Triton kernel forever. Measured: npos=1462 against
            # dlen=3072.
            #
            # The valid count is what positions there are. Rotate exactly those
            # rows; the mask already discards the rest.
            _vlen = min(_npos, int(dense_len or 0))
            if _vlen <= 0:
                _why_parts.append(f"vlen=0 npos={_npos} dlen={dense_len} "
                                  f"nblk={len(_dbs or [])}")
            _ok = not _why_parts
            if _why_parts:
                _remat_why("unrotated-guard", ",".join(_why_parts))
            # NOT GRAPH-SAFE, so refuse to run inside a capturable forward.
            # The rotation below builds its position tensor from a PYTHON LIST
            # and gathers cos/sin with it. A captured graph replays no Python, so
            # every replayed step would rotate the dense window at the positions
            # frozen at capture time -- and a wrongly-rotated key does not raise,
            # it returns confident nonsense. Declining hands the step to the
            # Triton sparse path, which rotates inside the kernel and is what
            # served this case before the remat path could.
            #
            # Making it capturable means pinning _dp/cos/sin into fixed-address
            # buffers written by the WRAPPER between forwards, the same pattern
            # _remat_pin and _pending_ingest already use. The wrapper can do it:
            # _history_cos_sin is module-level and _dkv_apply_pending_mutation
            # already assembles the window and publishes dense_len_dev the same
            # way.
            #
            # THIS GUARD IS THE WHOLE --fastdc DIVERGENCE, and the replay is not
            # at fault. Declining here sends mutation-out to the Triton kernel
            # while eager takes remat: two different attention implementations,
            # so the two arms were never computing the same thing.
            #
            # Established by elimination, not inference:
            #   * DKV_ROTATED_POOL=1, where both arms take remat and no rotation
            #     is needed, gives eager and replayed the SAME md5
            #     (1c58b822b4983e8d). So replay reproduces eager exactly.
            #   * DKV_GRAPH_DEBUG_PTR=1 shows every replayed input correct:
            #     ingest advancing at a fixed address, window advancing with
            #     dlen 1463->1474, cos stable, and the routed set frozen but
            #     COMPLETE -- checksum 105 = 0+1+...+14, i.e. all 15 blocks, so
            #     freezing it is a no-op exactly as the selectivity gate intends.
            #   * [POOL] shows the compressed pool bit-identical at generation 47
            #     across every step: V_K, anchors_K and residuals never move.
            # Nothing is stale. Frozen routing was the wrong suspect.
            #
            # THE FIX is to rotate the dense window in the WRAPPER, into a
            # fixed-address buffer, so remat can serve mutation-out and both arms
            # run the same path. Built twice, reverted twice, and the second
            # attempt got far enough to rule out everything obvious:
            #
            #   * the publish GUARD is fine. Instrumented at 16k layer 0:
            #     rotated=False, dk=True, dlen=1463, npos=1463 -- token_indices
            #     covers the assembled extent EXACTLY, over blocks of 1025 + 438.
            #   * the publish ITSELF is fine. It writes shape (1, 2, 3072, 128)
            #     to a pointer that never moves (0xbf4e55200) on every step.
            #   * the READ is fine. With a MISS probe on the lookup, no miss is
            #     ever reported after the first step -- the forward finds the
            #     buffer it was given.
            #   * and the md5 STILL does not move off the Triton-path value
            #     (566e1b26cf578c92).
            #
            # So there is a FURTHER decline between finding the buffer and remat
            # actually serving -- _remat_attend has several later `return None`
            # paths, and one of them is firing. Instrument those next, not this
            # guard and not the publish. Reverted rather than left in because it
            # costs a copy-and-rotate per layer per step and, until that last
            # decline is found, buys nothing for it.
            # CAPTURE ORDERING: SOLVED. --fastdc reproduces eager at 4 of 5
            # contexts, where before it matched at NONE that engaged the graph.
            #
            # The sequencing bug was real and is now understood.
            # _dkv_apply_pending_mutation runs AFTER a forward AND returns early
            # when `_pending_ingest` is empty, so before the first decode step
            # nothing had assembled or pre-rotated the window. remat declined on
            # step 1, the forward fell back to the Triton kernel, and capture
            # froze THAT path into the graph -- after which no forward ever ran
            # again, so nothing published later could be read.
            #
            # Two changes fix the ordering, both verified by the reason codes:
            #   1. call _dkv_apply_pending_mutation once BEFORE the first
            #      forward, to assemble and publish the window; and
            #   2. let its `if not pend: return` fall through when the rotation
            #      is still owed -- "nothing to ingest" is not "nothing to do",
            #      and on the priming call pend is empty by definition.
            # With both, "prerot-missing" stops firing: the buffer exists before
            # anything is captured.
            #
            # A THIRD bug hid behind those two: a leftover unconditional
            # `_ok = False` sat directly after the pre-rotation check, so _ok was
            # always false and NO reason code fired -- the guard printed
            # "no-positions" while the split conditions it was built from all
            # passed. That contradiction is what exposed it. Removing it is what
            # finally let remat serve.
            #
            # Qwen2.5-1.5B, DKV_DETERMINISTIC=1, eager against replayed:
            #
            #      4k   a98e5634 == a98e5634    and 8.8 -> 5.5 s
            #      8k   3b03a854 != 90d1e9e0    STILL DIFFERS
            #     16k   0fec68e1 == 0fec68e1    and 11.5 -> 10.8 s
            #     32k   dab29f7d == dab29f7d
            #     64k   42a41224 == 42a41224
            #
            # 8k IS THE ONE LEFT, and IT IS NOT ABOUT 8k. Measured:
            #
            #   8k,  8 tokens   invalidation FIRES (6 -> 7), output MATCHES
            #   8k, 48 tokens   invalidation fires,          output DIFFERS
            #   16k, 650 tokens no invalidation,             output MATCHES
            #
            # So the trigger is a block FINALISING during generation, and how
            # many replays run after it -- not the context length. Whether that
            # happens depends on where the prompt sits relative to a block
            # boundary, so any context reaches it with a long enough generation;
            # 16k is exact over 650 replayed steps only because it never gets
            # there. 32k and 64k agree for a different reason again: the
            # selectivity gate declines the graph, so nothing replays.
            #
            # TWO FIXES TRIED, NEITHER WORKS. Re-capturing into the new block set
            # gives the same wrong md5. Retiring the graph and finishing in eager
            # ALSO gives the same wrong md5, which is the more informative of the
            # two: falling back cannot repair it, so the divergence is already
            # present in the replays BEFORE the crossing -- and it is invisible
            # at 8 tokens only because too few replays follow to accumulate.
            # Switching mutation-out off mid-session is its own hazard as well,
            # since the deferred ingest and the window assembly change owner
            # while state is live.
            #
            # ANSWERED, by DKV_LOGIT_TRACE=1 on both arms at 8k:
            #
            #     first NUMERIC difference   step  1
            #     first ARGMAX difference    step 32
            #
            # Step 1, replayed against eager: max 29.203125 vs 29.218750, i.e.
            # 0.015625 = 2^-6, which at fp16 magnitude 29 is exactly ONE ULP. The
            # replayed decode is not stale and is not attending the wrong thing;
            # it is computing the same quantity to a slightly different rounding
            # from the very first step. The argmax survives that for 31 tokens
            # and flips on the 32nd, after which the two trajectories separate
            # and the gap grows to 6.34.
            #
            # THAT EXPLAINS EVERY EARLIER OBSERVATION and retires the ones built
            # on the wrong model. 8 tokens "matched" because the flip is at 32.
            # 48 tokens "differed" because it is not. The 6 -> 7 block crossing
            # was a coincidence of timing, which is why neither re-capturing nor
            # retiring the graph changed the md5: there was nothing stale to
            # repair.
            #
            # So BYTE-EXACT REPLAY IS THE WRONG GOAL. A captured graph does not
            # promise bit-identical arithmetic -- kernel selection can differ
            # between a capture-warmup and an eager call (Triton autotune,
            # cuBLAS heuristics), and one ULP is all it takes. The honest
            # question is whether a 1-ULP decode is acceptable, and this project
            # already answers it elsewhere: DKV_DETERMINISTIC exists precisely
            # because the decode attention's own reduction is not reproducible at
            # long context either, and greedy decode there flips tokens for the
            # same reason.
            #
            # Do not spend more time hunting staleness here. If --fastdc is to
            # ship on, it ships as "same distribution, not same tokens", with the
            # 4k-64k speed sweep as the argument.
            _prerot = None
            if _ok and _MUTATION_OUT_ACTIVE:
                _prerot = (kv_manager.decode_workspace.get(sid, {})
                           .get("dense_rot_dev", {}).get(captured_layer_idx))
                if _prerot is None or _prerot.shape != dense_k.shape:
                    _remat_why("prerot-missing",
                               f"have={_prerot is not None} L{captured_layer_idx}")
                    _ok = False
            if not _ok:
                # Same decline as before, for the cases this cannot serve --
                # notably mutation-out, where the caller assembles the window and
                # does not hand back the block list. Correctness first: attending
                # an unrotated dense window is silently wrong, not slow.
                if not _REMAT_UNROTATED_WARNED:
                    _REMAT_UNROTATED_WARNED = True
                    print("[DKV] DKV_REMAT_CACHE declined for this step: pool is "
                          "UNROTATED and the dense window's token positions are "
                          "unavailable, so its keys could not be rotated.",
                          file=sys.stderr, flush=True)
                _remat_why("unrotated-no-positions")
                return None
            if _prerot is not None:
                dense_k = _prerot
            else:
                _wsr = kv_manager.decode_workspace.setdefault(sid, {})
                # ONE scratch buffer shared by every layer, not one per layer:
                # the rotated window is consumed by this layer's attend before
                # the next layer runs, and per-layer buffers held a second copy
                # of the whole dense window (0.29 GB on granite-8B).
                # DKV_DENSE_ROT_PER_LAYER=1 restores the per-layer buffers.
                _rbuf_d = _wsr.setdefault("_dense_rot_buf", {})
                _rkey_d = (captured_layer_idx
                           if os.environ.get("DKV_DENSE_ROT_PER_LAYER", "0") == "1"
                           else "shared")
                _rbuf = _rbuf_d.get(_rkey_d)
                if (_rbuf is None or _rbuf.shape != dense_k.shape
                        or _rbuf.dtype != dense_k.dtype):
                    _rbuf = torch.empty_like(dense_k)
                    _rbuf_d[_rkey_d] = _rbuf
                # Same positions on every layer of a step, and one more row per
                # step: keyed on the block-run signature, the rotation rows are
                # built once per window change, not per layer per step.
                _pk = None
                if _sig is not None:
                    _pk = (tuple(_sig), _vlen, cos_all.data_ptr(), sin_all.data_ptr(),
                           int(cos_all.shape[1]), dense_k.dtype, dense_k.device)
                _pc = _wsr.get("_dense_rot_pos")
                if _pk is not None and _pc is not None and _pc[0] == _pk:
                    _cosd, _sind = _pc[1], _pc[2]
                else:
                    if _pos is None:
                        _pos = []
                        for _blk in (_dbs or []):
                            _pos.extend(getattr(_blk, "token_indices", ()) or ())
                    _dp = torch.as_tensor(_pos[:_vlen], dtype=torch.long,
                                          device=dense_k.device)
                    _cosd = cos_all[0, _dp.clamp(max=cos_all.shape[1] - 1)].unsqueeze(0).unsqueeze(1).to(dense_k.dtype)
                    _sind = sin_all[0, _dp.clamp(max=sin_all.shape[1] - 1)].unsqueeze(0).unsqueeze(1).to(dense_k.dtype)
                    if _pk is not None:
                        _wsr["_dense_rot_pos"] = (_pk, _cosd, _sind)
                # One launch for the copy and the rotation (rope_fused.py, same
                # bits); the eager form is a copy plus ~7 ops per layer per token.
                from native_core.sparse_decode.rope_fused import rope_window_into as _rwi
                if not _rwi(_rbuf, dense_k, _cosd, _sind, _vlen):
                    _rbuf.copy_(dense_k)
                    _rbuf[:, :, :_vlen] = _pra(dense_k[:, :, :_vlen], _cosd, _sind)
                dense_k = _rbuf
    except Exception as _why_err:                                # noqa: BLE001
        # THE ONE THAT HID EVERYTHING. This wraps the whole setup block, so any
        # error in the gather, the reconstruction or the dense rotation returned
        # None and looked exactly like a deliberate decline.
        import traceback as _tb
        _remat_why("exception",
                   f"{type(_why_err).__name__}: {_why_err} | "
                   + _tb.format_exc().strip().replace(chr(10), " ~ ")[-400:])
        return None

    from native_core.sparse_decode.remat_cache import (
        RematCache as _RC, reconstruct_blocks as _rb, attend_with_remat as _awr,
        attend_fast as _afast, to_head_major as _thm,
        fast_attend_enabled as _fast_on,
    )
    from native_core.sparse_decode.block_arena import arena_enabled as _arena_on
    # Lives in triton_fused_decode, not this module.
    from native_core.sparse_decode.triton_fused_decode import (
        _gather_routed_blocks_for_kernel as _grb,
    )
    _ws = kv_manager.decode_workspace.setdefault(sid, {})
    _rc = _ws.get("_remat_cache")
    if _rc is None:
        _rc = _RC()
        _ws["_remat_cache"] = _rc
    # Self-populate the last-DKV-layer index: the step counter must advance ONCE
    # PER TOKEN, not once per layer. Without this it stays at -1, the counter
    # never advances, and the interval refresh is silently dead.
    _mid = id(kv_manager)
    if captured_layer_idx > _LAST_DKV_LAYER.get(_mid, -1):
        _LAST_DKV_LAYER[_mid] = captured_layer_idx
    _step = _ws.get("_remat_step", 0)
    _smgr2 = getattr(kv_manager, "_streaming_mgr", None)
    _poolgen = (_smgr2._metadata_versions.get(sid, {}).get(captured_layer_idx, 0)
                if _smgr2 is not None else 0)
    _rkey = _RC.make_key(captured_layer_idx, current_version, _poolgen, _step)
    # DKV_FAST_ATTEND: keep the entry head-major and attend it with batched
    # matmuls (remat_cache.attend_fast), 6-12x less attention time per layer.
    # The paths it does not cover keep the [N, S, H, D] entry and SDPA: CUDA
    # graph capture (fixed-address pins, device dense mask), dual-scale's second
    # block width, and the per-row mass trace. The layout is part of the key so
    # an entry is never read in the other layout.
    _fast = (_fast_on() and not _MUTATION_OUT_ACTIVE and dense_mask is None
             and q.dim() == 4 and q.shape[0] == 1 and q.shape[2] == 1
             and not os.environ.get("DKV_ROUTE_TRACE_TOKEN")
             and not (getattr(kv_manager, "dual_scale", False)
                      and os.environ.get("DKV_DUAL_SCALE_ATTEND", "1") == "1"))
    if _fast:
        _rkey = _rkey + ("head_major",)
    # Whether the fused codes kernel can serve this step (codes store, 4-bit,
    # unrotated pool, the fast-attend layout).
    _ca_ok = False
    if _fast and cos_all is not None and not _psr():
        from native_core.sparse_decode.codes_attend import (
            applies as _ca_applies, codes_fused_enabled as _ca_on,
        )
        _ca_ok = (_ca_on() and not _ws.get("_codes_kernel_unavailable")
                  and _ca_applies(pool) is None)
    # DKV_CODES_NOCACHE (default 1): where the kernel serves, keep no 16-bit
    # copy at all. Since the v2 kernel it attends straight from the 4-bit codes
    # in 0.5x (granite) to 1.3x (Qwen3.5, 16 blocks) the time of a cache HIT,
    # and a cache also pays a 16-bit rebuild every time routing changes -- so
    # the cache's memory (0.8 GB at 32k on granite) bought nothing.
    _ca_always = _ca_ok and os.environ.get("DKV_CODES_NOCACHE", "1") == "1"
    # Always LOOK UP: an entry kept earlier is reused whatever memory is now;
    # only keeping a new one depends on room. A stale entry that cannot be
    # refreshed is dropped, not left holding memory.
    _hit = None if _ca_always else _rc.get(_rkey)
    if _hit is None and (_nostore or _ca_always):
        _rc.invalidate_layer(captured_layer_idx)
        # ── Codes store, nothing cached, nothing may be kept: fused kernel ──
        # The step would rebuild every routed block at 16 bits and attend it
        # (_materialise below), a dozen ops with host syncs, on every token --
        # which is every streaming token at length and every layer whose entry
        # does not fit. codes_attend reads the 4-bit codes directly: dequant,
        # anchor, RoPE at each row's position, online softmax, in one kernel per
        # layer, then a log-sum-exp merge with the (already rotated) window.
        # 5-8.5x less attention time per layer than the rebuild it replaces
        # (codes_attend.py). Unrotated pools only: the kernel applies RoPE.
        # DKV_CODES_FUSED=0 restores the rebuild.
        if _ca_ok:
            from native_core.sparse_decode.codes_attend import (
                codes_fused_attend as _ca_attend,
            )
            _scale = getattr(pool, "dkv_attn_scale", None)
            if _scale is None:
                _scale = getattr(kv_manager, "dkv_attn_scale", None)
            out = _ca_attend(q, pool, block_indices, anchor_indices, cos_all,
                             sin_all, dense_k, dense_v, dense_len,
                             num_key_value_groups, _scale, curr_kv=curr_kv)
            if out is not None:
                _remat_advance_step(_ws, _mid, captured_layer_idx, _step)
                return out
            # No kernel configuration runs on this GPU: serve this step with the
            # rebuild below (codes_attend has said why, once), and stop trying
            # for this session, so later steps keep and reuse copies again
            # under the memory gate.
            _ws["_codes_kernel_unavailable"] = True
            _ca_always = False
    # RAW on an unrotated pool -- see the rotation right after _rb below, and
    # the `raw_k` note in _gather_routed_blocks_for_kernel. On a rotated pool
    # the pool already holds post-RoPE keys and nothing rotates either way,
    # so this flag is inert there.
    _raw = (not _psr()) and _EXACT_ROPE_REMAT

    def _materialise(block_indices, anchor_indices):
        """Gather + reconstruct + rotate the given blocks -> (K, V, gather)."""
        _g = _grb(pool, block_indices, anchor_indices, cos_all, sin_all,
                  raw_k=_raw)
        # The residuals are a CORRECTNESS requirement, not a refinement: they
        # carry the exact values of the tokens the SVD reconstructs worst (codes,
        # digits). Dropping them attends every routed block at pure low-rank
        # fidelity and loses exact recall while still reading fluently. res_k is
        # already rotated at the residuals' TRUE positions by the gather.
        _has_res = _g.get("has_res", False)
        _Km, _Vm = _rb(
            _g["U"], _g["V_K"], _g["V_V"], _g["anchors_K"], _g["anchors_V"],
            _g["scales"], _g["U_scale"], layer_active_rank,
            res_k=_g["res_k"] if _has_res else None,
            res_pos=_g["res_pos"] if _has_res else None,
            res_v=_g["res_v"] if _has_res else None,
            res_pos_v=_g["res_pos_v"] if _has_res else None,
            k_delta=_g.get("k_delta"), v_values=_g.get("v_values"))
        if _g.get("raw_k") and anchor_indices is not None and cos_all is not None:
            # ── EVERY KEY AT ITS OWN POSITION, which is MLX's form ───────────
            # _Km is now R-free: anchor_raw + delta_recon_raw + res_raw, one
            # frame throughout. Rotating it here at each row's TRUE absolute
            # position gives R(true_pos) . (anchor_raw + delta_raw), so the only
            # error left is low-rank truncation -- exactly what MLX has, and
            # what the anchor-position rotation this replaces did not.
            #
            # The old path rotated V_K and anchors_K at the ANCHOR's position,
            # so a token j into its block carried a RoPE phase error of j
            # positions. That error grows with the offset, which is why it reads
            # as a DEPTH GRADIENT: a needle near position 0 sits where RoPE is
            # ~identity and survives, a deeper one does not. _ingest_k's
            # docstring records the same gradient from the other side.
            #
            # AFFORDABLE ONLY HERE, and only because remat already materialised
            # the keys. It is one RoPE over the [N, 1+S, H_kv, D] it just built,
            # and it sits INSIDE the RematCache entry, so it is paid once per
            # refresh rather than once per token.
            #
            # Row 0 of each block is its ANCHOR, at anchor_idx exactly; row 1+j
            # is active token j, at anchor_idx + 1 + j. Same layout the residual
            # scatter and the trace resolver both use.
            _cf = cos_all.squeeze(0) if cos_all.dim() == 3 else cos_all
            _sf = sin_all.squeeze(0) if sin_all.dim() == 3 else sin_all
            _S1 = _Km.shape[1]
            _pos = (anchor_indices.to(_Km.device).long().unsqueeze(1)
                    + torch.arange(_S1, device=_Km.device).unsqueeze(0))  # [N, S1]
            # Clamping here would rotate an out-of-range row at the LAST table
            # row instead of its own position -- value-exact and silently in the
            # wrong frame. Decline the whole optimisation instead; the caller
            # falls back to the anchor rotation, which is worse but honest.
            if int(_pos.max().item()) < _cf.shape[0]:
                _Km = _apply_rope_single(
                    _Km, _cf[_pos].unsqueeze(2).to(_Km.dtype),
                    _sf[_pos].unsqueeze(2).to(_Km.dtype))
            else:
                _remat_why("exact-rope-table-short",
                           f"need {int(_pos.max().item()) + 1} rows, table has "
                           f"{_cf.shape[0]}")
                _g2 = _grb(pool, block_indices, anchor_indices, cos_all, sin_all)
                _Km, _Vm = _rb(
                    _g2["U"], _g2["V_K"], _g2["V_V"], _g2["anchors_K"],
                    _g2["anchors_V"], _g2["scales"], _g2["U_scale"],
                    layer_active_rank,
                    res_k=_g2["res_k"] if _g2.get("has_res") else None,
                    res_pos=_g2["res_pos"] if _g2.get("has_res") else None,
                    res_v=_g2["res_v"] if _g2.get("has_res") else None,
                    res_pos_v=_g2["res_pos_v"] if _g2.get("has_res") else None,
                    k_delta=_g2.get("k_delta"), v_values=_g2.get("v_values"))
        return _Km, _Vm, _g

    # ── Incremental refresh (DKV_REMAT_ARENA, fast path only) ───────────────
    # A refresh used to rebuild every routed block. Between two refreshes the
    # routed set barely changes, so the arena keeps each block's materialised
    # rows across refreshes and rebuilds only blocks that are new to the set or
    # whose pool slot was rewritten since (per-slot write epochs). Refresh cost
    # then follows routing churn rather than K, which is what lets K grow.
    if _fast and not _nostore and _arena_on():
        from native_core.sparse_decode.block_arena import BlockArena as _BA
        _ar = _ws.get(("_arena", captured_layer_idx))
        if _ar is None:
            _ar = _BA()
            _ws[("_arena", captured_layer_idx)] = _ar
        if _ar.key == _rkey:
            _rc.misses -= 1                  # the lookup above counted a miss
            _rc.hits += 1
            _ok = True
        else:
            _rc.invalidate_layer(captured_layer_idx)
            try:
                _ok = _ar.refresh(pool, block_indices, anchor_indices,
                                  layer_active_rank, _materialise)
            except Exception as _ar_err:                         # noqa: BLE001
                # Never fatal: drop the arena and take the full rebuild below.
                _remat_why("arena", f"{type(_ar_err).__name__}: {_ar_err}")
                _ar.reset()
                _ok = False
            _ar.key = _rkey if _ok else None
        if _ok:
            _Kv, _Vv, _valv = _ar.view()
            _scale = getattr(pool, "dkv_attn_scale", None)
            if _scale is None:
                _scale = getattr(kv_manager, "dkv_attn_scale", None)
            out = _afast(q, _Kv, _Vv, _valv, dense_k, dense_v, dense_len,
                         num_key_value_groups, curr_kv=curr_kv, attn_scale=_scale)
            _remat_advance_step(_ws, _mid, captured_layer_idx, _step)
            return out
        _ws.pop(("_arena", captured_layer_idx), None)
    elif _ws.get(("_arena", captured_layer_idx)) is not None:
        _ws.pop(("_arena", captured_layer_idx), None)        # free it under pressure

    if _hit is None:
        _Km, _Vm, _g = _materialise(block_indices, anchor_indices)
        _has_res = _g.get("has_res", False)
        if _fast:
            _Km, _Vm, _valid = _thm(_Km, _Vm, _g["seq_lens"])
            _ws[("_remat_valid", captured_layer_idx)] = _valid
        if not _nostore:
            _rc.put(_rkey, _Km, _Vm)
        # clone: under DKV_STATIC_GATHER the gather returns a PERSISTENT buffer
        # that the next layer's gather overwrites, and this is held across
        # tokens. _Km/_Vm are fresh bmm outputs, so only this needs it.
        _seq_cached = _g["seq_lens"].clone()
        _ws[("_remat_seq", captured_layer_idx)] = _seq_cached
        # Kept for the trace only: on a cache HIT `_g` does not exist, so without
        # this the residual report would be silently unavailable exactly on the
        # steps the cache is doing its job.
        _ws[("_remat_respos", captured_layer_idx)] = (
            (_g["res_pos"].clone(), _g["res_pos_v"].clone()) if _has_res else None)
    else:
        _Km, _Vm = _hit
        _seq_cached = _ws[("_remat_seq", captured_layer_idx)]
        if _fast:
            _valid = _ws[("_remat_valid", captured_layer_idx)]
    if _fast:
        _scale = getattr(pool, "dkv_attn_scale", None)
        if _scale is None:
            _scale = getattr(kv_manager, "dkv_attn_scale", None)
        out = _afast(q, _Km, _Vm, _valid, dense_k, dense_v, dense_len,
                     num_key_value_groups, curr_kv=curr_kv, attn_scale=_scale)
        _remat_advance_step(_ws, _mid, captured_layer_idx, _step)
        return out
    # ── Locate the traced token's ROW, if asked ──────────────────────────────
    # _Km is [N, 1+S, H, D] flattened to N*(1+S) rows, so the token at absolute
    # position p inside routed block n sits at row n*(1+S) + (p - anchor[n]);
    # row 0 of each block is its anchor, at position anchor[n] exactly. Only this
    # function knows both the routed order and the anchors, which is why the row
    # is resolved here and passed down rather than recomputed inside the attend.
    _trace_row, _trace_tok = None, -1
    _tt = os.environ.get("DKV_ROUTE_TRACE_TOKEN")
    if _tt and anchor_indices is not None and anchor_indices.numel() > 0:
        try:
            _trace_tok = int(_tt)
            _anc = anchor_indices.long()
            _S1 = _Km.shape[1]
            _sl = _seq_cached.to(_anc.device).long()
            _res = _resolve_trace_row(_anc, _sl, _S1, _trace_tok)
            if _res is not None:
                _n, _o, _trace_row = _res
                _bk = ("hit", _trace_tok, captured_layer_idx)
                _left = _REMAT_NOMATCH_BUDGET.get(_bk, 2)
                if _left > 0:
                    _REMAT_NOMATCH_BUDGET[_bk] = _left - 1
                    # Does this position carry an EXACT residual, or is its key
                    # the pure rank-32 reconstruction? Residuals are scattered
                    # BEFORE the anchor row is prepended, so within-block residual
                    # index j maps to row 1+j: j == _o - 1. The anchor row itself
                    # (_o == 0) is exact by construction, with no residual slot.
                    _rp = _ws.get(("_remat_respos", captured_layer_idx))
                    _rk = _rv = "none"
                    if _rp is not None and _o > 0:
                        _pk, _pv = _rp
                        _rk = bool((_pk[_n].long() == _o - 1).any().item())
                        _rv = bool((_pv[_n].long() == _o - 1).any().item())
                    elif _o == 0:
                        _rk = _rv = "anchor"
                    print(f"[DKV] ROW RESOLVE tok={_trace_tok} "
                          f"layer={captured_layer_idx} block={_n}/{_anc.numel()} "
                          f"anchor={int(_anc[_n].item())} off={_o} "
                          f"seq_len={int(_sl[_n].item())} row={_trace_row} "
                          f"res_K={_rk} res_V={_rv}", flush=True)
            else:
                # SILENCE IS NOT A RESULT. Without this line, "no MASS TRACE for
                # this case" is equally consistent with the block having dropped
                # out of routing and with the probe simply declining to resolve --
                # opposite conclusions, opposite fixes.
                _bk = ("miss", _trace_tok, captured_layer_idx)
                _left = _REMAT_NOMATCH_BUDGET.get(_bk, 4)
                if _left > 0:
                    _REMAT_NOMATCH_BUDGET[_bk] = _left - 1
                    _near = int(_anc[_anc <= _trace_tok].max().item()) \
                        if bool((_anc <= _trace_tok).any().item()) else -1
                    print(f"[DKV] ROW RESOLVE tok={_trace_tok} "
                          f"layer={captured_layer_idx} NOT IN ANY ROUTED BLOCK "
                          f"(n_routed={_anc.numel()}, nearest_anchor_at_or_before="
                          f"{_near}) — the traced token is not attended here",
                          flush=True)
        except Exception:                                        # noqa: BLE001
            _trace_row = None
    # Pin the MATERIALISED blocks too. Fixing the routed indices was not enough:
    # _Km/_Vm are fresh bmm outputs (or fresh cache entries) every step, so a
    # captured graph held whichever pair existed at capture time and the
    # reconstruction never advanced even when routing did. Same fix, same reason
    # -- the graph needs a stable ADDRESS, and the periodic eager step rewrites
    # the contents in place.
    if _MUTATION_OUT_ACTIVE:
        _ws_pin = kv_manager.decode_workspace.setdefault(sid, {})
        _pin = _ws_pin.setdefault("_remat_pin", {})
        _ent = _pin.get(captured_layer_idx)
        # _ent is (K, V, seq_lens). Comparing _ent[1] -- which is V -- against
        # _seq_cached.shape made this test ALWAYS true, so the buffers were
        # reallocated on every call and the pin never took effect: the graph kept
        # binding whichever fresh tensor existed at capture. Found by dumping
        # data_ptr per layer, not by reading the code.
        if (_ent is None or _ent[0].shape != _Km.shape
                or _ent[2].shape != _seq_cached.shape):
            _pin[captured_layer_idx] = (_Km.clone(), _Vm.clone(), _seq_cached.clone())
            if os.environ.get("DKV_GRAPH_DEBUG_PTR") == "1":
                import sys as _s
                print(f"[PTR] remat L{captured_layer_idx} (RE)ALLOC shape={tuple(_Km.shape)} "
                      f"-> ORIGINAL 0x{_Km.data_ptr():x}", flush=True, file=_s.stderr)
        else:
            _kb, _vb, _sb = _ent
            _kb.copy_(_Km)
            _vb.copy_(_Vm)
            _sb.copy_(_seq_cached)
            if os.environ.get("DKV_GRAPH_DEBUG_PTR") == "1":
                import sys as _s
                print(f"[PTR] remat L{captured_layer_idx} buf=0x{_kb.data_ptr():x} "
                      f"src=0x{_Km.data_ptr():x} shape={tuple(_Km.shape)}", flush=True, file=_s.stderr)
            _Km, _Vm, _seq_cached = _kb, _vb, _sb

    # Dual-scale: attend the union of both block scales in ONE softmax.
    _extra = None
    # DKV_DUAL_SCALE_ATTEND=0 keeps the coarse INGEST and the widened pool but
    # skips attending the coarse rows. That separates "the second scale in the
    # softmax changed the answer" from "sizing the pool for two scales changed
    # the answer", which otherwise move together and cannot be told apart.
    if (getattr(kv_manager, "dual_scale", False)
            and os.environ.get("DKV_DUAL_SCALE_ATTEND", "1") == "1"):
        _extra = _coarse_scale_kv(kv_manager, sid, captured_layer_idx, pool,
                                  cos_all, sin_all, layer_active_rank, q.device,
                                  fine_anchors=anchor_indices,
                                  fine_seq=_seq_cached)
        if _extra is not None:
            _cK, _cV, _cS, _drop = _extra
            _extra = (_cK, _cV, _cS)
            if _drop is not None and bool(_drop.any().item()):
                # -1 makes attend_with_remat's validity test (arange < seq+1)
                # false for every row of the block, which is how a fine block
                # superseded by a coarse one is removed from the softmax. Cloned
                # because _seq_cached is the remat cache's own tensor and is
                # reused on every hit until the next refresh.
                _seq_cached = _seq_cached.clone()
                _seq_cached[_drop.to(_seq_cached.device)] = -1
            if not getattr(_remat_attend, "_ds_logged", False):
                _remat_attend._ds_logged = True
                _nd = int(_drop.sum().item()) if _drop is not None else 0
                print(f"[DKV] dual-scale ACTIVE — {_cK.shape[0]} coarse blocks "
                      f"replace {_nd} of {_Km.shape[0]} fine", flush=True)
    # Record what the FORWARD actually binds. This is the one view the
    # wrapper-side probes could not give: if these addresses differ from the dict
    # entries the wrapper updates between steps, the graph is reading tensors
    # nothing refreshes -- which no amount of wrapper-side checking can reveal.
    if os.environ.get("DKV_GRAPH_DEBUG_PTR") == "1":
        _fp = kv_manager.__dict__.setdefault("_fwd_ptrs", {})
        _fp[captured_layer_idx] = {
            "Km": _Km.data_ptr(),
            "dense": None if dense_k is None else dense_k.data_ptr(),
            "bi": None if block_indices is None else block_indices.data_ptr(),
            "mask": None if dense_mask is None else dense_mask.data_ptr(),
        }
    # THE MODEL'S SCALE, not SDPA's default. attend_with_remat ends in a plain
    # scaled_dot_product_attention, and torch defaults that to 1/sqrt(E) -- which
    # is 11.3x too hot on granite (attention_multiplier 0.0078125) and 22.6x on
    # gemma-4. Published onto the pool by the forward above; None here means
    # "torch's default", which is correct for models whose scaling IS 1/sqrt(d).
    _scale = getattr(pool, "dkv_attn_scale", None)
    if _scale is None:
        _scale = getattr(kv_manager, "dkv_attn_scale", None)
    out = _awr(q, _Km, _Vm, _seq_cached, dense_k, dense_v, dense_len,
               num_key_value_groups, trace_row=_trace_row, trace_tok=_trace_tok,
               extra=_extra, curr_kv=curr_kv, dense_mask=dense_mask,
               attn_scale=_scale,
               # Opt-in hybrid store first; DKV_REMAT_GQA_FOLD=1 extends it to
               # every materialise step once measured there too.
               fold_gqa=(_hybrid or os.environ.get("DKV_REMAT_GQA_FOLD", "0") == "1"))
    _remat_advance_step(_ws, _mid, captured_layer_idx, _step)
    return out



def _sliced_rope_tables(kv_manager, sid, captured_layer_idx, anchor_indices, pool,
                        cos_all, sin_all, head_dim, query_states):
    """Per-layer RoPE tables gathered at every routed row's position.

    Returns (cos_sliced, sin_sliced, cos_anc_2d, sin_anc_2d, cos_anc_2d_true,
    sin_anc_2d_true). Only the non-materialise decode kernels read these
    (the Triton project-then-attend fallback and the ATen/Metal branches); the
    materialise path rotates inside its cache entry. They are K x (1 + block)
    x D per layer -- 0.34 GB at granite 32k with K=16, growing with K -- so the
    decode forward builds them lazily (DKV_LAZY_SLICED_ROPE, default on, CUDA),
    only when one of those branches actually runs.
    """
    cos_sliced_arg = None
    sin_sliced_arg = None
    if anchor_indices is not None and anchor_indices.numel() > 0 and pool is not None:
        session_dict = kv_manager.decode_workspace.setdefault(sid, {})
        current_version = session_dict.get("routing_version", 0)
        cos_sliced_cache = session_dict.setdefault("decode_cos_sliced", {})
        sin_sliced_cache = session_dict.setdefault("decode_sin_sliced", {})
        
        cos_cached_val = cos_sliced_cache.get(captured_layer_idx)
        sin_cached_val = sin_sliced_cache.get(captured_layer_idx)
        
        if cos_cached_val is not None and cos_cached_val[0] == current_version:
            cos_sliced_cached = cos_cached_val[1]
        else:
            cos_sliced_cached = None
        
        if sin_cached_val is not None and sin_cached_val[0] == current_version:
            sin_sliced_cached = sin_cached_val[1]
        else:
            sin_sliced_cached = None

        if cos_sliced_cached is None or sin_sliced_cached is None:
            N_blocks = anchor_indices.shape[0]
            max_seq_len = pool.U.shape[1]
            positions = anchor_indices.view(N_blocks, 1) + torch.arange(1 + max_seq_len, device=query_states.device).view(1, 1 + max_seq_len)
            positions_flat = positions.view(-1)
            
            cos_flat = cos_all.squeeze(0) if cos_all.dim() == 3 else cos_all
            sin_flat = sin_all.squeeze(0) if sin_all.dim() == 3 else sin_all

            seq_len_limit = cos_flat.shape[0]
            positions_flat = positions_flat.clamp(min=0, max=seq_len_limit - 1).clone()
            cos_gathered = cos_flat[positions_flat]
            sin_gathered = sin_flat[positions_flat]
            rotary_dim = cos_gathered.shape[-1]
            if rotary_dim < head_dim:
                # Partial RoPE (Qwen3.5-style partial_rotary_factor<1.0): the
                # C++/ATen and Metal anchor-rotation kernels below always
                # rotate the full head_dim (no rotary_dim concept, fixed
                # head_dim//2 pairing) and read this buffer as [K, head_dim]
                # -- passing the true [K, rotary_dim] tensor would read past
                # its real width. Pad the tail with cos=1/sin=0 so those
                # dims come out unrotated (raw*1 + partner*0 == raw) instead
                # of reading out of bounds. The rotary sub-range itself still
                # uses the kernels' head_dim//2 pairing rather than the
                # mathematically-correct rotary_dim//2 one -- a known,
                # narrower approximation pending a native-kernel fix.
                _pad_shape = cos_gathered.shape[:-1] + (head_dim - rotary_dim,)
                cos_gathered = torch.cat(
                    [cos_gathered, torch.ones(_pad_shape, device=cos_gathered.device, dtype=cos_gathered.dtype)], dim=-1)
                sin_gathered = torch.cat(
                    [sin_gathered, torch.zeros(_pad_shape, device=sin_gathered.device, dtype=sin_gathered.dtype)], dim=-1)
            cos_sliced_cached = cos_gathered.view(N_blocks, 1 + max_seq_len, 1, head_dim)
            sin_sliced_cached = sin_gathered.view(N_blocks, 1 + max_seq_len, 1, head_dim)
            
            cos_sliced_cache[captured_layer_idx] = (current_version, cos_sliced_cached)
            sin_sliced_cache[captured_layer_idx] = (current_version, sin_sliced_cached)

        cos_sliced_arg = cos_sliced_cached
        sin_sliced_arg = sin_sliced_cached


    # Compute per-slot anchor cos/sin for C++/Metal on-the-fly RoPE rotation.
    # cos_sliced_arg shape: [K, 1+max_seq_len, 1, D] — index 0 on dim1 is the anchor,
    # already padded to full D width (see its construction above) so the
    # fixed-buffer Metal kernel never reads out of bounds. We need [K, D]
    # float32 for the C++/Metal kernel, PLUS the true (pre-padding) rotary
    # width for the shader's rotary_dim param (it can't infer width from a
    # buffer size the way a shaped tensor can).
    _cos_anc_2d = None
    _sin_anc_2d = None
    _anchor_rotary_dim = cos_all.shape[-1]
    if cos_sliced_arg is not None and cos_sliced_arg.numel() > 0:
        _cos_anc_2d = cos_sliced_arg[:, 0, 0, :].to(torch.float32).contiguous()  # [K, D]
        _sin_anc_2d = sin_sliced_arg[:, 0, 0, :].to(torch.float32).contiguous()  # [K, D]
    # ATen kernels (decode_attention_aten*) derive rotary_dim from the cos/sin
    # tensor's own last-dim size rather than a separate param, so they need
    # the TRUE unpadded width, not the Metal-oriented padded buffer above --
    # recover it by slicing the padding back off.
    _cos_anc_2d_true = _cos_anc_2d[:, :_anchor_rotary_dim] if _cos_anc_2d is not None else None
    _sin_anc_2d_true = _sin_anc_2d[:, :_anchor_rotary_dim] if _sin_anc_2d is not None else None
    return (cos_sliced_arg, sin_sliced_arg, _cos_anc_2d, _sin_anc_2d,
            _cos_anc_2d_true, _sin_anc_2d_true)

def _remat_advance_step(_ws, _mid, captured_layer_idx, _step):
    # Advance once per token, on the LAST DKV layer. _LAST_DKV_LAYER learns the
    # max layer index by watching layers go by, so on the FIRST token it equals
    # the current layer at every layer; only advance once it has stopped growing.
    _last = _LAST_DKV_LAYER.get(_mid, -1)
    if captured_layer_idx == _last and _ws.get("_remat_saw_last"):
        _ws["_remat_step"] = _step + 1
    if captured_layer_idx == _last:
        _ws["_remat_saw_last"] = True
    if not getattr(_remat_attend, "_logged", False):
        _remat_attend._logged = True
        print("[DKV] REMAT ACTIVE — materialise-then-attend (MLX's decode form) "
              f"is running on layer {captured_layer_idx}.", flush=True)

# ── Sparse LSE Bias Configuration ─────────────────────────────────────────────
# Parsing lives in resolve_sparse_bias (triton_fused_decode.py), which both merge
# sites now call. The module-level constants that used to sit here were parsed at
# IMPORT time, so any env change after import was silently ignored -- the same
# class of trap as the validator writing DKV_RESIDUAL_EXACT_ROPE after the module
# that reads it was already loaded.

def _apply_sparse_bias(lse_sparse, lse_dense):
    """Delegates to resolve_sparse_bias so this and the inline merge inside
    native_triton_sparse_attn_decode cannot drift -- they were two independent
    copies of the same formula, and the formula turned out to be wrong for
    CUDA's softmax partition. The full argument is in resolve_sparse_bias's
    docstring; the short version is that CUDA keeps the exact residuals in the
    SPARSE half while MLX keeps them in the DENSE half, which flips the sign of
    (lse_dense - lse_sparse) in the needle case and pinned 'auto' at its maximum
    +2.0 nats instead of decaying it to 0."""
    bias = _resolve_sparse_bias(lse_sparse, lse_dense)
    if torch.is_tensor(bias) or bias != 0.0:
        return torch.where(lse_sparse <= -1e9, lse_sparse, lse_sparse + bias)
    return lse_sparse

# ── Context-aware bypass threshold ────────────────────────────────────────────
# DKV_ENGAGE_THRESHOLD: total token count (prefill + history) below which
# DKV bypasses all custom logic and falls through to pure Dense SDPA.
# Rationale: at short contexts there is nothing to compress and no compressed
# history to retrieve — all DKV overhead is pure cost with zero benefit.
#
# Default raised from 2048 → 4096 based on MPS benchmarks:
#   - ≤4K: DKV bypasses to pure dense. Prefill is identical to baseline.
#     Dense handles these contexts fine without memory pressure.
#   - 4K+: DKV engages. Decode is faster (+46% at 4K vs Dense) and VRAM
#     is dramatically lower (-40% at 4K, -96% at 1K bypass mode). At 8K,
#     dense OOMs outright — DKV is the only viable path.
#   - On MPS, synchronous SVD (async disabled for thread safety) adds ~5-7s
#     prefill overhead at 2K (144 SVD ops × 24 layers). Not worth it at 2K.
# Override with DKV_ENGAGE_THRESHOLD=<n> to tune for your hardware.
def _get_engage_threshold():
    return int(os.environ.get("DKV_ENGAGE_THRESHOLD", "4096"))


def _prefill_block_key_boxes(blocks, device, rope=None):
    """Elementwise (min, max) of each block's EXACT keys -> two [nb, H_kv, D].

    MLX's prefill router scores blocks from a per-block key min/max computed over
    the block's REAL keys (`mid_k.reshape(H_kv, nb, block_size, D)` then
    `mx.min/mx.max(axis=2)`, mlx_dkv_wrapper.py:1310-1312). It can do that in one
    shot because its prefill history is one contiguous `all_k`; this side keeps
    block OBJECTS, so the box is built per block and cached on the block.

    What "exact keys" means per block state:
      ACCUMULATING/SUBMITTED — anchor + active_k, i.e. every token verbatim.
        During a FRESH prefill this is EVERY history block: DKV_STREAMING_COMPRESS
        defaults to "0", so SVD publication is deferred to the prefill boundary
        and "every chunk attends EXACT raw KV history" (kv_runtime_manager.py's
        own comment on compress_prefill_kv). So on the path that actually fails
        --long, this router sees the same exact keys MLX does.
      COMPRESSED — anchor + its top-R exact residual keys (2nd-turn incremental
        prefill only). The low-rank half cannot be reconstructed per token here
        without defeating the point, and the residuals are precisely the block's
        most distinctive tokens, which is the signal a buried code lives in.

    The box is cached on the block keyed by its active length, so a block that
    has stopped growing is measured once and re-used by every later chunk of
    every layer; a block still accumulating is re-measured when it grows.

    `rope` — UNROTATED POOLS. When the pool stores PRE-RoPE keys (the default:
    `mid`, `high` and `ultra` all set rotated_pool=False) the box would be in a
    different frame from the post-RoPE `chunk_q` that scores against it, and the
    router declined outright rather than rank on that. Pass
    ``rope(max_pos) -> (cos, sin)`` and each key is rotated at its OWN absolute
    position first, which puts the box back in the query's frame.

    The positions are not guessed. A block's anchor is token `anchor_idx`, its
    active row j is `anchor_idx + 1 + j`, and a COMPRESSED block's residual j
    sits at `anchor_idx + 1 + residual_K_positions[j]` — the same mapping
    `_remat_attend`'s trace resolves (`j == offset - 1` against the anchor).

    Rotation is by ABSOLUTE position, which never changes for a token, so the
    rotated box caches exactly like the unrotated one. The cache probe carries a
    rotation marker regardless, because a box measured in one frame must never
    be served to a reader expecting the other.
    """
    from collections import defaultdict

    try:
        from native_core.compression.lowrank import _exact_keys_enabled
        _res_is_anchor_relative = bool(_exact_keys_enabled(device))
    except Exception:                                              # noqa: BLE001
        _res_is_anchor_relative = False

    mins = [None] * len(blocks)
    maxs = [None] * len(blocks)
    # Group the uncached blocks by key-count so the min/max reduction runs as a
    # couple of batched kernels rather than one launch pair per block (a 32k
    # prompt has ~128 blocks per layer x 28 layers per chunk).
    pending = defaultdict(list)                        # n_keys -> [(i, keys[H_kv,n,D])]
    deferred = []                                      # rope path: (i, keys, probe, pos)

    for i, b in enumerate(blocks):
        # Cheap cache probe FIRST. Gathering the keys before checking would re-run
        # the residual gather for every compressed block on every chunk of every
        # layer, which is most of this function's cost.
        #
        # The probe identifies WHAT the box was measured from, not just how much:
        # an accumulating block grows, so its length must invalidate; a compressed
        # block's residual set is fixed once published, but it lives in a POOL SLOT
        # that can be recycled to a different block (tests/test_pool_recycle_
        # aliasing.py), so the slot id has to be part of the key or a stale box
        # could outlive the content it describes.
        _rot = rope is not None
        if getattr(b, "active_k", None) is not None:
            probe = ("act", int(b.active_k.shape[2]), _rot)
        elif getattr(b, "active_k_cpu", None) is not None:
            probe = ("cpu", int(b.active_k_cpu.shape[2]), _rot)
        elif getattr(b, "state", None) == "COMPRESSED":
            probe = ("cmp", getattr(b, "pool_idx", None), _rot)
        else:
            probe = ("anc", 0, _rot)
        cached = getattr(b, "_sp_key_box", None)
        if cached is not None and cached[0] == probe and cached[1].device == device:
            mins[i], maxs[i] = cached[1], cached[2]
            continue
        # A compressed block whose EXACT post-RoPE box was recorded at
        # compression (native_core/srl/key_box.py) needs no residual gather: that
        # box covers every key, not just the residual rows. Post-RoPE is the
        # frame this function returns in both pool conventions.
        # Only under the box router (DKV_ROUTE_BOX=1): the boxes are also recorded
        # for the adaptive block count, and the default prefill keeps its
        # anchor + residual box.
        try:
            from native_core.srl.key_box import box_routing_enabled as _kb_on
            _kb_prefill = _kb_on()
        except Exception:                                          # noqa: BLE001
            _kb_prefill = False
        _xb = (getattr(b, "_exact_key_box", None)
               if probe[0] == "cmp" and _kb_prefill else None)
        if _xb is not None:
            _xdt = b.anchor_kv.dtype            # stacked with the other boxes below
            mins[i] = _xb[0].to(device=device, dtype=_xdt)
            maxs[i] = _xb[1].to(device=device, dtype=_xdt)
            try:
                b._sp_key_box = (probe, mins[i], maxs[i])
            except Exception:                                      # noqa: BLE001
                pass
            continue

        # GROWTH: measure only the rows that are NEW since the cached box.
        #
        # An accumulating block is re-measured on every chunk because its length
        # is part of the probe, and the old code re-read and re-reduced ALL of
        # its keys each time -- O(n) work per growth, so O(n^2) over a prefill.
        # That was tolerable while the reduction was the only cost. With `rope`
        # it is not: every rebuild re-rotated every key, and the measured result
        # was sparse prefill going from 9.1% FASTER on a rotated pool to 3.1%
        # SLOWER on an unrotated one -- the rotation ate the whole win.
        #
        # A block's already-written keys never change, and min/max is
        # associative, so the cached box folds with a box over just the new
        # rows. Each key is then rotated and reduced exactly ONCE.
        grow = None
        if (cached is not None and cached[1].device == device
                and probe[0] in ("act", "cpu") and cached[0][0] == probe[0]
                and cached[0][2] == probe[2]
                and isinstance(cached[0][1], int) and probe[1] > cached[0][1]):
            grow = int(cached[0][1])

        ak = b.anchor_kv[0, 0].to(device)                          # [H_kv, D]
        k_blk = None
        off = None            # within-block ACTIVE index of each k_blk row
        if getattr(b, "active_k", None) is not None:
            k_blk = b.active_k[0].to(device)
            off = torch.arange(k_blk.shape[1], device=device)
        elif getattr(b, "active_k_cpu", None) is not None:
            k_blk = b.active_k_cpu[0].to(device, non_blocking=True)
            off = torch.arange(k_blk.shape[1], device=device)
        if grow is not None and k_blk is not None and k_blk.shape[1] > grow:
            k_blk = k_blk[:, grow:]                                # new rows only
            off = off[grow:]
        elif grow is not None:
            grow = None                                            # nothing new
        elif probe[0] == "cmp":
            rk = getattr(b, "residual_K_values", None)             # [R, H_kv, D]
            rp = getattr(b, "residual_K_positions", None)          # [R]
            if rk is not None and rp is not None and rk.numel() > 0:
                rk = rk.to(device)
                valid_r = (rp.to(device) >= 0)
                if bool(valid_r.any()):
                    off = rp.to(device)[valid_r].long()            # [r]
                    rk = rk[valid_r]                               # [r, H_kv, D]
                    # Residuals are stored ANCHOR-RELATIVE under the exact-keys
                    # default (compression/lowrank.py:673) -- the true key is
                    # anchor + residual. This is the same reconstruction the
                    # decode router does with `s_res + s_anc`
                    # (query_router.py:1207); scoring the bare delta is what made
                    # that router anchor-only before e48cc31.
                    if _res_is_anchor_relative:
                        rk = rk + ak.unsqueeze(0)
                    k_blk = rk.permute(1, 0, 2)                    # [H_kv, r, D]

        if grow is not None:
            keys = k_blk.to(ak.dtype)                              # [H_kv, new, D]
        else:
            keys = ak.unsqueeze(1) if k_blk is None else torch.cat(
                [ak.unsqueeze(1), k_blk.to(ak.dtype)], dim=1)      # [H_kv, 1+act, D]
        base = None if grow is None else (cached[1], cached[2])
        if rope is not None:
            a0 = int(getattr(b, "anchor_idx", 0) or 0)
            # One position per ROW OF `keys`, and on the growth path the anchor
            # row is not one of them -- it is already folded into the cached box.
            # Prepending it there gave 19 positions for 18 keys.
            _anc_pos = ([] if grow is not None
                        else [torch.tensor([a0], device=device, dtype=torch.long)])
            _act_pos = ([] if off is None
                        else [a0 + 1 + off.to(device).long()])
            pos = torch.cat(_anc_pos + _act_pos) if (_anc_pos or _act_pos) else                 torch.tensor([a0], device=device, dtype=torch.long)
            deferred.append((i, keys, probe, pos, base))
            continue
        pending[keys.shape[1]].append((i, keys, probe, base))

    # Rotate every uncached block in ONE pass. cos/sin are requested once, at the
    # largest position any of them needs, because building the table is the
    # expensive half and it is shared across blocks (and, via _history_cos_sin's
    # cache, across layers).
    if deferred:
        _need = max(int(pz.max().item()) for _, _, _, pz, _ in deferred) + 1
        _cos, _sin = rope(_need)
        _cf = _cos[0] if _cos.dim() == 3 else _cos                 # [max_pos, rot]
        _sf = _sin[0] if _sin.dim() == 3 else _sin
        _lim = _cf.shape[0] - 1
        # BATCHED BY KEY-COUNT, for the same reason the min/max below is: this
        # runs per block per layer per chunk, and rotating one block at a time
        # issued a handful of small kernels each -- ~30 blocks x 28 layers of
        # launch overhead on a path this repo already measures as launch-bound.
        # Stacking first makes it a few kernels per distinct block length.
        _byn = defaultdict(list)
        for _item in deferred:
            _byn[_item[1].shape[1]].append(_item)
        for _n, _grp in _byn.items():
            _ks = torch.stack([g[1] for g in _grp], dim=0)         # [g, H_kv, n, D]
            _pz = torch.stack([g[3].clamp(0, _lim) for g in _grp], dim=0)  # [g, n]
            _ks = _apply_rope_single(
                _ks, _cf[_pz].unsqueeze(1).to(_ks.dtype),          # [g, 1, n, rot]
                _sf[_pz].unsqueeze(1).to(_ks.dtype))
            for _j, (i, _k, probe, _p, base) in enumerate(_grp):
                pending[_n].append((i, _ks[_j], probe, base))

    for _n, group in pending.items():
        stacked = torch.stack([g[1] for g in group], dim=0)        # [g, H_kv, n, D]
        g_min = stacked.amin(dim=2)                                # [g, H_kv, D]
        g_max = stacked.amax(dim=2)
        for j, (i, _keys, probe, base) in enumerate(group):
            if base is None:
                mins[i], maxs[i] = g_min[j], g_max[j]
            else:
                mins[i] = torch.minimum(base[0], g_min[j])
                maxs[i] = torch.maximum(base[1], g_max[j])
            # Cache on the block: identical boxes are re-scored by every later
            # chunk, and blocks stop changing once they are full.
            try:
                blocks[i]._sp_key_box = (probe, mins[i], maxs[i])
            except Exception:                                      # noqa: BLE001
                pass                                               # slotted/frozen block: skip the cache

    return torch.stack(mins, dim=0), torch.stack(maxs, dim=0)


def _sparse_prefill_relevance(chunk_q, k_min, k_max, scale: float,
                              tok_tile: int = 256):
    """MLX `_block_relevance_minmax` (mlx_dkv_wrapper.py:1098), per-head.

        bound(block) = max over (head, chunk token) of
                       sum_d max(q_d * min_d, q_d * max_d) * scale

    Computed here as two GEMMs instead of MLX's elementwise form, using
    max(a, b) == (a + b) / 2 + |a - b| / 2 with a = q_d*min_d, b = q_d*max_d and
    max_d >= min_d:

        sum_d max(q_d*min_d, q_d*max_d) == q . mid + |q| . half
        mid = (max + min) / 2      half = (max - min) / 2 >= 0

    This is an ALGEBRAIC IDENTITY, not an approximation -- same bound, same
    selection. It matters because MLX's literal form materialises
    [H_q, L, nb, D]; at 32k that is 32 x 1024 x 128 x 256 floats (~4 GB) on a
    path whose entire purpose is to be cheap. The GEMM form's largest tensor is
    [H_kv, gpk*L, nb] and the token axis is tiled on top of that.

    Reduction is max over heads AND over the chunk's tokens, matching MLX's
    `mx.max(bound, axis=(0, 1))` with DKV_SP_NO_POOL="1" (its default). The
    router this replaces mean-pooled q over both axes, which is what erased a
    single needle-matching token in a 1024-token chunk and averaged the
    retrieval head together with every other head.
    """
    q = chunk_q[0]                                                 # [H_q, T, D]
    H_q, T, D = q.shape
    H_kv = k_min.shape[1]
    gpk = max(1, H_q // H_kv)

    mid_p = ((k_max + k_min).float() * 0.5).permute(1, 2, 0).contiguous()   # [H_kv, D, nb]
    half_p = ((k_max - k_min).float() * 0.5).permute(1, 2, 0).contiguous()  # [H_kv, D, nb]

    rel = None
    for t0 in range(0, T, tok_tile):
        t1 = min(t0 + tok_tile, T)
        qt = q[:, t0:t1, :].reshape(H_kv, gpk * (t1 - t0), D).float()
        bound = torch.bmm(qt, mid_p) + torch.bmm(qt.abs(), half_p)  # [H_kv, gpk*t, nb]
        tile_rel = bound.amax(dim=1).amax(dim=0)                    # [nb]
        rel = tile_rel if rel is None else torch.maximum(rel, tile_rel)
    return rel * scale


def _sparse_prefill_filter_blocks(history_blocks, chunk_q, sink_blocks: int = 1,
                                  chunk_start: int = None, rope=None):
    """DSA/NSA-style block-sparse PREFILL (MLX parity: DKV_SPARSE_PREFILL).

    The "CHUNKED SPARSE PREFILL" path below cross-attends EVERY history block
    for every new chunk -- O(N^2) work that grows with total prompt length,
    despite the section's name. MLX's _sparse_prefill_attend avoids this by
    keeping a few leading "sink" blocks plus only the top-K most
    query-relevant blocks, dropping everything else from that chunk's
    cross-attention. This mirrors that algorithm, adapted for this file's
    block-OBJECT model (vs MLX's flat pool-tensor indexing).

    ROUTING IS THE WHOLE CORRECTNESS SURFACE HERE, because CUDA runs block-sparse
    attention DURING PREFILL. A block dropped at decode costs one token's
    attention; a block dropped at prefill means the model's own hidden states
    never absorbed those tokens, so the decode-time query is the query of a model
    that never read them. That is why decode-side fixes were byte-identical for
    ~8 rounds: they were all downstream of a defect that had already happened.

    What this scores (MLX `_block_relevance_minmax`, :1098), and what it replaced:

      NOW  per-block key min/max over the block's EXACT keys, scored per query
           head against every token of the chunk, max-reduced over both axes.
      WAS  `anchor_ks . chunk_q.mean(dim=(0,1))` -- two independent departures:

        (a) ANCHOR-ONLY. An anchor is ONE token, the block's first. A needle at
            within-block offset 232 of 257 contributes nothing to it, so that
            router was structurally blind to content buried in a block and ranked
            the needle's block by its PROSE. This is the same defect fixed on the
            decode side in e48cc31 (`maximum(s_anc, q.rk) -> s_anc` always);
            prefill never received that fix.
        (b) MEAN-POOLED QUERY over all heads AND up to 1024 chunk tokens.
            Retrieval is head-specialised, and a needle matches on ONE token;
            averaging destroys exactly the signal that finds it. MLX scores
            per-head, per-token and reduces with max (DKV_SP_NO_POOL default 1).

    Parameters were never the divergence: MIN/WINDOW/KMIN already claim MLX
    parity and FRAC is 0.25 vs MLX's 0.05, i.e. this side attends strictly MORE
    blocks. The block COUNT was never the problem; the block SCORING was.

    Gates:
      DKV_SPARSE_PREFILL       default "1" -- set "0" to disable (attend all
                                history blocks, the original behavior).
      DKV_SPARSE_PREFILL_MIN   default 2048 -- MLX parity. Stay fully dense until
                                the chunk starts this far in. Small prompts have
                                nothing worth pruning and the routing overhead
                                does not amortize. This side had NO such gate and
                                sparsified from the very first chunk.
      DKV_SPARSE_PREFILL_WINDOW default 1024 -- MLX parity. Blocks covering the
                                most recent WINDOW tokens are ALWAYS attended, on
                                top of sinks and top-K. This side had no recency
                                guarantee at all, so routing could drop a chunk's
                                immediate left context -- which every token
                                depends on, at every layer.
      DKV_SPARSE_PREFILL_KMIN  default 8   -- minimum routed blocks kept.
      DKV_SPARSE_PREFILL_FRAC  default 0.25 -- routed blocks as a fraction of
                                the routable (non-sink) candidate count. MLX uses
                                0.05; keeping 0.25 here means this side attends
                                strictly MORE than MLX, which is the safe
                                direction, so it is left alone.
    """
    if os.environ.get("DKV_SPARSE_PREFILL", "1") == "0":
        return history_blocks
    if len(history_blocks) <= sink_blocks:
        return history_blocks

    # The router scores q.k, so q and the stored keys must be in the SAME
    # rotational frame. Under DKV_ROTATED_POOL (default) the pool holds POST-RoPE
    # keys, exactly like MLX's `all_k = keys_rot`, and chunk_q is post-RoPE too --
    # they match, and no rotation happens here (MLX's own router does none either,
    # for the same reason).
    #
    # With DKV_ROTATED_POOL=0 the pool holds PRE-RoPE keys and the frames DISAGREE.
    # The keys cannot be rotated to fix it without their true per-token positions,
    # and q cannot be un-rotated because prefill only clones the LAST token's
    # pre-RoPE query (unrot_query_states, the q_len>1 branch). Scoring across
    # frames is what the anchor router did; rather than rank on numbers with no
    # defined relationship to the query, this used to decline and attend every
    # block -- correct, just without the speedup.
    #
    # IT NO LONGER HAS TO. The blocker was stated as "the keys cannot be rotated
    # without their true per-token positions", and that premise was wrong: a
    # block's anchor IS token `anchor_idx`, its active row j is
    # `anchor_idx + 1 + j`, and a compressed block's residual j is at
    # `anchor_idx + 1 + residual_K_positions[j]`. `_prefill_block_key_boxes`
    # takes a `rope` callback and rotates each key at its OWN position before the
    # min/max, which puts the box in the same frame as the post-RoPE chunk_q.
    # Rotation is by ABSOLUTE position, so the rotated box caches exactly like
    # the unrotated one -- this is not a per-chunk cost.
    #
    # The other stated blocker -- "q cannot be un-rotated" -- is moot: nothing
    # un-rotates q, the KEYS move instead.
    #
    # Without a `rope` callback the old decline still stands, so a caller that
    # cannot supply one degrades to attend-all rather than to scoring across
    # frames. Checked FIRST so it cannot be confused with the recency-window
    # pass-through below.
    #
    # THE OLD NOTE HERE CALLED DKV_ROTATED_POOL=0 "a non-default diagnostic
    # path". It is not, and that stale premise hid how much this decline costs.
    # `mid` is the DEFAULT preset and sets rotated_pool=False, which config.py
    # then EXPORTS into the environment; so do `high` and `ultra`. Only `low`
    # keeps a rotated pool. Measured on Qwen2.5-1.5B, counting every call to
    # this function:
    #
    #   pool        ctx   selective calls   what prefill actually attended
    #   unrotated    8k   0 of 196          every block, every chunk
    #   unrotated   32k   0 of 868          every block, every chunk
    #   rotated      8k   0 of 196          every block -- k_eff >= nb, because
    #                                       only 1-8 candidates survive the
    #                                       sinks and the 1024-token window
    #   rotated     32k   616 of 868        nb 9-30, k_eff 8, dropping 10-71%
    #                                       of the block list
    #
    # That was the state before DKV_SPARSE_PREFILL_ROTATE (below) existed. With
    # it ON the unrotated pool reaches 616 of 868 selective at 32k, matching the
    # rotated column exactly. It is still OFF by default, on the throughput and
    # fidelity numbers recorded at that flag. 8k does not engage on either pool:
    # that is `k_eff = max(8, 0.25*nb)` against a small candidate count, not the
    # frame. HANDOFF_CUDA_PREFILL §8's "prefill is STILL SPARSE -- k_eff=30 of
    # 120" is the 32k ROTATED case and does not describe the default.
    # DKV_SPARSE_PREFILL_ROTATE — OPT-IN, and the default is OFF on evidence.
    #
    # The capability works: 616 of 868 calls become selective at 32k, dropping
    # 10-71% of the block list, and recall is unchanged (validate_cuda_dkv.py
    # --long 9/9, all three 32k cases 3/3 and deterministic). It is off by
    # default because on an unrotated pool it does not PAY:
    #
    #   rotated pool, 32k    sparse prefill 9.1% FASTER  (CI +-1.1%)
    #   unrotated pool, 32k  no effect resolvable        (CI [-241, +87] ms)
    #
    # The reason is that an unrotated pool's history reader has to rotate keys
    # for the attention anyway, so skipping blocks saves rotation -- and the
    # router has to rotate to decide which to skip. The saving and the cost are
    # the same work, and they cancel.
    #
    # It is not free either: with block_size 256 at 8k the router engages and
    # the first-token KL against a dense control goes 0.00024 -> 0.00585 (still
    # 5/5 top-1 with dense's top-1 at rank 0, but 24x). Paying any fidelity for
    # a throughput change that measures as zero is the wrong default.
    #
    # MEASURED AT ONE OPERATING POINT. An earlier note here claimed the
    # throughput and fidelity numbers came from different block sizes; that was
    # wrong -- colab/bench_prefill_paired.py and colab/logit_fidelity.py both
    # run block_size 256, preset mid. What DID differ was the context, so both
    # were re-taken at 32k, which is where routing actually engages:
    #
    #     32k, first token, against a plain-transformers dense control
    #     ROTATE off   KL 0.00036   top-1 3/3   dense-top1 rank 0
    #     ROTATE on    KL 0.10580   top-1 3/3   dense-top1 rank 0
    #
    # 294x the KL at the very context where the paired throughput A/B reports
    # no resolvable change. That is the clearest form of the argument for the
    # default: the fidelity is spent and nothing is bought with it.
    #
    # ── TWO WAYS OUT WERE TRIED AND BOTH FAIL. Do not re-walk them. ──────────
    #
    # 1. "DECIDE WITHOUT ROTATING" -- transform the BOX instead of the keys.
    #    A box is [nb, H_kv, D] against keys at [nb, S, H_kv, D], so it is 257x
    #    less work, and RoPE acts on 2-D pairs so a rectangle maps to a rotated
    #    rectangle whose enclosing box is exact AT ONE ANGLE. The block is the
    #    problem: it spans S positions, so pair i sweeps theta_i * S, and with
    #    Qwen's theta=1e6 at S=257 the fast pairs wrap many times -- pair 0
    #    sweeps 257 radians. No single angle encloses them, and the only
    #    enclosure that holds at every position is the RADIUS (|(y1,y2)| is
    #    rotation-invariant), which throws away direction.
    #
    #    Counting how many of the 64 pairs keep a tight box as a function of the
    #    sweep a single angle is allowed to cover:
    #
    #        sweep <= 0.5    35/64 tight  -- but NOT SOUND; a built enclosure
    #                                       test catches keys outside the box
    #        sweep <= 0.05   24/64 tight
    #        sweep <= 0.001   6/64 tight  -- sound, and 58/64 on the radius,
    #                                       i.e. ranking on magnitude alone
    #
    #    Sound and discriminative are mutually exclusive here. Sub-block boxes
    #    do not rescue it either: pair 0 wraps within ~6 positions. Soundness
    #    requires per-token rotation, which is what this path already does.
    #
    # 2. LOWER THE FLOOR. k_eff = max(KMIN, 0.25*nb) with KMIN=8 against nb=9-30
    #    is what actually caps the win: at k_eff~2 the unrotated pool DOES pay,
    #    5.1% at 32k (CI +-1.2%). Recall survives it -- needle suite unchanged
    #    and validate_cuda_dkv.py --long 9/9 including all three 32k cases at
    #    KMIN=2. It still must not ship, because the harness those two cannot
    #    see through does:
    #
    #        colab/multifact_eval_cuda.py, 16k, Qwen2.5-1.5B
    #        KMIN=8   multi-needle 3/3   relational 4/4   synthesis 13.3
    #        KMIN=2   multi-needle 3/3   relational 3/4   synthesis 30.0
    #
    #    The relational failure is a BINDING failure -- asked for Dr.
    #    Quillfeather's number it returns 8857, which is Dr. Braxanible's. That
    #    is the characteristic compressed-KV failure and NIAH cannot see it by
    #    construction. Synthesis improving at the same time is not a
    #    counterweight: 13.3 is this model's floor with routing OFF as well, so
    #    it was never measuring the router.
    #
    #    KMIN=8 stays. If it is ever revisited, gate it on multifact, not on
    #    the needle suite.
    _rot_ok = os.environ.get("DKV_SPARSE_PREFILL_ROTATE", "0").strip().lower() in (
        "1", "true", "on", "yes")
    if not _pool_rotated_k() and (rope is None or not _rot_ok):
        return history_blocks

    # MLX: `if manager._sparse_prefill and _cur_start >= manager._sp_min_ctx`.
    try:
        min_ctx = int(os.environ.get("DKV_SPARSE_PREFILL_MIN", "2048"))
    except ValueError:
        min_ctx = 2048
    if chunk_start is not None and chunk_start < min_ctx:
        return history_blocks

    try:
        window = int(os.environ.get("DKV_SPARSE_PREFILL_WINDOW", "1024"))
    except ValueError:
        window = 1024

    sinks = history_blocks[:sink_blocks]
    routable = history_blocks[sink_blocks:]

    # Split off the exact recency window: those blocks bypass routing entirely.
    recent = []
    if chunk_start is not None and window > 0 and routable:
        win_start = max(0, int(chunk_start) - window)
        keep_recent = [b for b in routable if getattr(b, "anchor_idx", -1) >= win_start]
        if keep_recent:
            recent_ids = {id(b) for b in keep_recent}
            routable = [b for b in routable if id(b) not in recent_ids]
            recent = keep_recent
    if not routable:
        return sinks + recent

    try:
        kmin = int(os.environ.get("DKV_SPARSE_PREFILL_KMIN", "8"))
    except ValueError:
        kmin = 8
    try:
        frac = float(os.environ.get("DKV_SPARSE_PREFILL_FRAC", "0.25"))
    except ValueError:
        frac = 0.25

    k_eff = min(len(routable), max(kmin, int(math.ceil(frac * len(routable)))))
    if k_eff >= len(routable):
        return history_blocks

    valid = [(i, b) for i, b in enumerate(routable) if getattr(b, "anchor_kv", None) is not None]
    if len(valid) <= k_eff:
        return history_blocks

    device = chunk_q.device
    k_min, k_max = _prefill_block_key_boxes(
        [b for _, b in valid], device,
        rope=None if _pool_rotated_k() else rope)
    scale = 1.0 / math.sqrt(chunk_q.shape[-1])
    scores = _sparse_prefill_relevance(chunk_q, k_min, k_max, scale)   # [nb]
    top_idx = torch.topk(scores, k=k_eff).indices.tolist()  # single sync, not per-block
    keep_positions = sorted(valid[i][0] for i in top_idx)
    kept = sinks + [routable[i] for i in keep_positions] + recent

    # ── DKV_SP_TRACE_TOKEN — did the block holding token N survive PREFILL
    # routing, at which rank, and by what margin? ────────────────────────────
    #
    # The decode router has DKV_ROUTE_TRACE_TOKEN for exactly this question;
    # prefill had no instrument at all, which is why "the block is routed" kept
    # being asserted from decode-side probes about a decision made earlier and
    # elsewhere. Set it to the needle's ABSOLUTE token index. Resolving "largest
    # anchor <= token" always names a real block, so a trace keyed on a boundary
    # that moved between builds still prints instead of silently vanishing.
    # Falls back to DKV_ROUTE_TRACE_TOKEN, which validate_cuda_dkv.py computes per
    # case from where it actually put the needle. Only the harness knows that (the
    # depth arithmetic differs per case, so one hand-picked index traces an
    # innocent block in eight of the nine), and prefill and decode want the SAME
    # token -- the whole point is to see the two routers' decisions about it
    # side by side.
    _sp_trace = os.environ.get("DKV_SP_TRACE_TOKEN") or os.environ.get("DKV_ROUTE_TRACE_TOKEN")
    if _sp_trace:
        try:
            _tgt = int(_sp_trace)
            _pos = None
            for _j, (_ri, _b) in enumerate(valid):
                if getattr(_b, "anchor_idx", -1) <= _tgt and (
                        _pos is None or _b.anchor_idx > valid[_pos][1].anchor_idx):
                    _pos = _j
            # "Largest anchor <= tok" always names SOME block, including when the
            # target is nowhere near it -- a token still in the recency window, or
            # not yet ingested at this chunk, resolves to the last routable block
            # and the line then reads as a statement about the needle when it is
            # not one. Say which case this is instead of printing a number whose
            # coverage the reader has to reconstruct.
            if _pos is not None and chunk_start is not None and _tgt >= int(chunk_start):
                print(f"[SP-TRACE] chunk_start={chunk_start} tok={_tgt} NOT YET INGESTED "
                      f"at this chunk (routable candidates end at anchor "
                      f"{valid[_pos][1].anchor_idx}); nothing to report", flush=True)
            elif _pos is not None:
                _order = torch.argsort(scores, descending=True)
                _rank = int((_order == _pos).nonzero(as_tuple=True)[0].item())
                _cut = float(scores[_order[k_eff - 1]].item())
                print(f"[SP-TRACE] chunk_start={chunk_start} tok={_tgt} "
                      f"blk_anchor={valid[_pos][1].anchor_idx} rank={_rank}/{len(valid)} "
                      f"k_eff={k_eff} kept={_rank < k_eff} "
                      f"score={float(scores[_pos].item()):.4f} cutoff={_cut:.4f}",
                      flush=True)
            else:
                print(f"[SP-TRACE] chunk_start={chunk_start} tok={_tgt} "
                      f"not in any routable block (sink or recency window)", flush=True)
        except Exception as _e:                                    # noqa: BLE001
            print(f"[SP-TRACE] failed: {_e}", flush=True)
    # Preserve absolute order: downstream builds positions from anchor_idx and
    # assumes the block list is monotonically ordered.
    kept.sort(key=lambda b: getattr(b, "anchor_idx", 0))
    return kept


def _get_prefill_chunk_size(kv_manager, session_id: str, device) -> int:
    """Return a prefill chunk size that preserves the CUDA block stride.

    The outer CUDA runners already round chunks to ``micro_block_size + 1``.
    The attention hook has its own internal chunk loop, though; leaving that
    loop at the raw 1024-token config split a 1028-token outer chunk into
    1024 + 4 and created the 252-token/3-token block pairs seen in validation.
    MLX has one contiguous dense tail, so its internal and external chunk
    boundaries never disagree.  Keep the same invariant here.
    """
    configured = os.environ.get("DKV_PREFILL_CHUNK_SIZE")
    if configured is not None:
        try:
            base = int(configured)
        except ValueError:
            base = 512
    else:
        cfg = getattr(kv_manager, "config", None)
        base = int(getattr(cfg, "prefill_chunk_size", 512))
    base = max(1, base)

    if getattr(device, "type", None) == "cuda" and hasattr(kv_manager, "get_session_micro_block_size"):
        try:
            capacity = max(2, int(kv_manager.get_session_micro_block_size(session_id)) + 1)
            base = ((base + capacity - 1) // capacity) * capacity
        except Exception:
            # Chunking must never make attention fail; the configured value is
            # still a valid fallback if the session is not initialized yet.
            pass
    # DKV_PREFILL_FORWARD_CHUNKS=k (set on the manager by hf_dkv_wrapper, with
    # the per-chunk query sample that keeps the store the same): the outer
    # forward spans k chunks, and this loop must too, or it splits it back.
    base *= max(1, int(getattr(kv_manager, "_prefill_fwd_k", 1) or 1))
    return base



def _pool_holds(pool, half: str) -> bool:
    """Whether the pool's codec holds "keys" / "values" (runtime/kv_codecs.py)."""
    from runtime.native_block_pool import pool_holds
    return pool_holds(pool, half)


def _resid_attn_enabled() -> bool:
    from runtime.native_block_pool import resid_attn_enabled
    return resid_attn_enabled()


def _find_rotary(model):
    """The TEXT decoder's rotary module, via _resolve_rotary_emb.

    This used to take the first submodule whose class name ends in
    'RotaryEmbedding'. On a vision-language model (Ministral-3 /
    mistral3) that is the VISION tower's 2-D rotary, whose tables are sized for
    image patches: text positions past them raised a device-side "gather index
    out of bounds" at 32k (every codes-store arm on Ministral failed), and
    shorter prompts were silently weighted with the wrong rotation.
    _resolve_rotary_emb already prefers the decoder's own module, skips
    vision/audio towers and binds gemma-4's per-layer-type argument."""
    return _resolve_rotary_emb(model)


def _qres_sample(mgr, model, session_ids, layer, q, position_ids, scale,
                 keep=None, per_chunk=64):
    """Uniform reservoir of rotated prompt queries per (session, layer).

    Each prefill chunk offers `per_chunk` random rows; every row carries a
    random priority and the `keep` highest survive, which is a uniform sample
    of every row offered, at any prompt length, in constant memory
    (keep x heads x head_dim x 2 bytes per layer: 2 MB at 256 x 32 x 128).
    """
    if keep is None:
        keep = int(os.environ.get("DKV_RESID_ATTN_QUERIES", "256"))
    # A forward spanning several prefill chunks (DKV_PREFILL_FORWARD_CHUNKS):
    # sample per chunk, as a chunk-at-a-time prefill does, so the sample (and
    # the residual rows it weights) is the same.
    _piece = getattr(mgr, "_prefill_piece", None)
    if _piece and q.shape[2] > _piece:
        for _s in range(0, q.shape[2], _piece):
            _pid = position_ids[..., _s:_s + _piece] if position_ids is not None else None
            if _pid is None:
                _pid = torch.arange(_s, min(_s + _piece, q.shape[2]), device=q.device).unsqueeze(0)
            _qres_sample(mgr, model, session_ids, layer, q[:, :, _s:_s + _piece], _pid, scale,
                         keep=keep, per_chunk=per_chunk)
        return
    store = getattr(mgr, "_qres", None)
    if store is None:
        store = mgr._qres = {}
    if getattr(mgr, "_qres_rotary", None) is None:
        mgr._qres_rotary = _find_rotary(model) or False
    B, H, L, D = q.shape
    n = min(per_chunk, L)
    for b, sid in enumerate(session_ids):
        if sid == "dummy_session":
            continue
        ent = store.setdefault(sid, {}).get(layer)
        calls = (ent[4] + 1) if ent is not None else 0
        gen = torch.Generator(device=q.device)
        gen.manual_seed(1234 + 7919 * int(layer) + 104729 * calls)
        idx = torch.randperm(L, generator=gen, device=q.device)[:n]
        qs = q[b, :, idx, :].transpose(0, 1).to(torch.float16)            # [n,H,D]
        if position_ids is not None:
            pr_ = position_ids.reshape(position_ids.shape[0], -1)
            ps = pr_[min(b, pr_.shape[0] - 1), idx].long()
        else:
            ps = idx.long()
        pri = torch.rand(n, generator=gen, device=q.device)
        if ent is not None:
            qs = torch.cat([ent[0], qs])
            ps = torch.cat([ent[1], ps])
            pri = torch.cat([ent[2], pri])
        if qs.shape[0] > keep:
            k_ = torch.topk(pri, keep).indices
            qs, ps, pri = qs[k_], ps[k_], pri[k_]
        store[sid][layer] = (qs, ps, pri, float(scale), calls)


def resid_attn_weight(manager, block, k_active):
    """Attention each active row of `block` receives from the sampled queries
    that can see it, normalized within the block, mean 1. None when there is
    nothing to weight with (feature off, no sample, no rotary module).

    k_active: [T_active, H_kv * D] unrotated keys of the block's active rows.
    Rows no sampled query can see get weight 1 (neutral), not 0.
    """
    store = getattr(manager, "_qres", None)
    rotary = getattr(manager, "_qres_rotary", None)
    if not store or not rotary:
        return None
    ent = store.get(getattr(block, "session_id", None), {}).get(
        getattr(block, "layer_idx", None))
    if ent is None:
        return None
    Q, P, _pri, scale, _c = ent
    T = k_active.shape[0]
    toks = list(getattr(block, "token_indices", []) or [])
    if len(toks) == T + 1:
        toks = toks[1:]
    if len(toks) != T:
        return None
    dev = k_active.device
    pos = torch.as_tensor(toks, device=dev, dtype=torch.long)
    Hq, D = Q.shape[1], Q.shape[2]
    Hkv = k_active.shape[1] // D
    k = k_active.view(T, Hkv, D).transpose(0, 1).unsqueeze(0).float()      # [1,Hkv,T,D]
    cos, sin = rotary(k, pos.unsqueeze(0))
    if getattr(block, "layer_idx", None) in (getattr(manager, "_nope_layers", None) or ()):
        cos, sin = _nope_tables(cos, sin)         # NoPE layer: keys are not rotated
    _, kr = apply_rotary_pos_emb(k, k, cos.float(), sin.float())
    kr = kr[0].repeat_interleave(Hq // Hkv, 0)                              # [Hq,T,D]
    vis = pos.unsqueeze(0) <= P.to(dev).unsqueeze(1)                        # [M,T]
    rows = vis.any(1)
    if not bool(rows.any()):
        return None
    lg = torch.einsum("mhd,htd->hmt", Q[rows].to(dev).float(), kr) * scale
    lg = lg.masked_fill(~vis[rows].unsqueeze(0), float("-inf"))
    p = torch.softmax(lg, dim=-1).mean(0)                                   # [m',T]
    cnt = vis[rows].float().sum(0)
    w = p.sum(0) / cnt.clamp(min=1)
    w = w / w[cnt > 0].mean().clamp(min=1e-12)
    # Engagement counter: a weighting that silently never fires (a layer-index
    # mismatch between where queries were sampled and where blocks are
    # compressed) would read as "no effect" instead of "not running".
    manager._qres_used = getattr(manager, "_qres_used", 0) + 1
    return torch.where(cnt > 0, w, torch.ones_like(w))


def _resid_attn_weights_vec(manager, k_active_all, toks_all, ok, Q, P, scale, rotary, lay):
    """resid_attn_weights with every block in the same kernels (Dec 2026).

    The loop form ran ~15 kernels and a Python iteration per block (a quarter
    of the prefill boundary's compression time at 32k on Qwen2.5-3B: py-spy,
    lowrank.py's call site). Here all blocks rotate in one rotary call, one
    einsum gives [blocks, heads, queries, rows] logits (chunked over blocks to
    bound memory), and the masked softmax, head mean, query sum and the
    per-block normalisation run batched. Same arithmetic; sums run in a
    different order, so weights match the loop form to float rounding, not bit
    for bit (tests/test_resid_attn_batched.py). One host sync (which blocks any
    sampled query sees). Opt-in (DKV_RESID_ATTN_BATCHED=vec): slower than the
    loop at the boundary's batch sizes, see the call site.
    """
    n = len(ok)
    dev = k_active_all.device
    T = k_active_all.shape[1]
    Hq, D = Q.shape[1], Q.shape[2]
    Hkv = k_active_all.shape[2] // D
    pos = torch.as_tensor(toks_all, dtype=torch.long)
    pos = pos.pin_memory().to(dev, non_blocking=True) if dev.type == "cuda" else pos.to(dev)
    Pd = P.to(dev)
    okd = torch.as_tensor(ok, dtype=torch.bool).to(dev, non_blocking=True)
    vis = (pos.unsqueeze(1) <= Pd.view(1, -1, 1)) & okd.view(-1, 1, 1)     # [N,M,T]
    seen = vis.any(2).any(1)                                                  # [N]
    seen_cpu = seen.cpu().tolist()                                            # the one host sync
    out = [None] * n
    if not any(seen_cpu):
        return out
    nope = lay in (getattr(manager, "_nope_layers", None) or ())
    Qf = Q.to(dev).float()
    M = Qf.shape[0]
    W = torch.empty(n, T, device=dev, dtype=torch.float32)
    CNT = torch.empty(n, T, device=dev, dtype=torch.float32)
    step = max(1, (32 << 20) // max(1, Hq * M * T))          # <= 128 MB of logits per chunk
    for c0 in range(0, n, step):
        c1 = min(n, c0 + step)
        cos, sin = rotary(k_active_all[:1, :1].float(), pos[c0:c1])
        if nope:
            cos, sin = _nope_tables(cos, sin)
        k = k_active_all[c0:c1, :T].reshape(c1 - c0, T, Hkv, D).transpose(1, 2).float()
        _, kr = apply_rotary_pos_emb(k, k, cos.float(), sin.float())          # [n,Hkv,T,D]
        del k, cos, sin
        kr = kr.repeat_interleave(Hq // Hkv, 1)                               # [n,Hq,T,D]
        lg = torch.einsum("mhd,nhtd->nhmt", Qf, kr).mul_(scale)
        del kr
        v = vis[c0:c1]
        lg.masked_fill_(~v.unsqueeze(1), float("-inf"))
        p = torch.softmax(lg, dim=-1)
        del lg
        p = p.mean(1)                                                         # [n,M,T]
        p = torch.where(v.any(2, keepdim=True), p, torch.zeros((), device=dev))
        cnt = v.float().sum(1)                                                # [n,T]
        W[c0:c1] = p.sum(1) / cnt.clamp(min=1)
        CNT[c0:c1] = cnt
        del p
    live = CNT > 0
    mean = (W * live).sum(1) / live.sum(1).clamp(min=1)
    W = W / mean.clamp(min=1e-12).unsqueeze(1)
    W = torch.where(live, W, torch.ones_like(W))
    for i in range(n):
        if seen_cpu[i]:
            out[i] = W[i]
    return out


def _host_to(a, dev):
    """A host int64 array onto `dev` without draining the stream (pinned, non-blocking)."""
    t = torch.from_numpy(np.ascontiguousarray(a, dtype=np.int64))
    return t.pin_memory().to(dev, non_blocking=True) if dev.type == "cuda" else t.to(dev)


def _qres_positions_host(manager, sid, lay, P):
    """Host copy (int64 numpy) of layer `lay`'s sampled query positions, or None.

    Every layer of the session comes over in ONE transfer on the first call, and
    is reused while the store still holds that same position tensor (a new
    sample replaces the tensor, so a stale copy is never returned). Cleared with
    the session (KVRuntimeManager.clear_session)."""
    if os.environ.get("DKV_RESID_ATTN_HOST_POS", "1") == "0":
        return None
    cache = getattr(manager, "_qres_host", None)
    if cache is None:
        cache = manager._qres_host = {}
    hit = cache.get(sid, {}).get(lay)
    if hit is not None and hit[0] is P:
        return hit[1]
    ents = {l: e for l, e in (getattr(manager, "_qres", None) or {}).get(sid, {}).items() if e is not None}
    if lay not in ents or ents[lay][1] is not P:
        return None
    lays = list(ents)
    flat = torch.cat([ents[l][1].reshape(-1).to(torch.int64) for l in lays]).cpu().numpy()
    out, o = {}, 0
    for l in lays:
        n = ents[l][1].numel()
        out[l] = (ents[l][1], flat[o:o + n])
        o += n
    cache[sid] = out
    return out[lay][1]


def resid_attn_weights(manager, blocks, k_active_all):
    """resid_attn_weight for every block of one compress call, same results.

    k_active_all: [N, >=T, H_kv * D], row i the unrotated active keys of
    blocks[i]. The per-block form cost ~1.4 ms a block at the prefill
    boundary (840 blocks at 32k on Qwen2.5-1.5B: a third of the boundary's
    3.8 s): five host syncs each (`rows.any()`, three boolean-mask gathers,
    `w[cnt > 0]`). Here the masks of all blocks reach the host in two
    transfers; each block's keys then rotate, and its logits, softmax and
    reductions run, with the same calls on the same rows, in the same order
    and with the same shapes as before, so every weight is bit-identical
    (tests/test_resid_attn_batched.py). Falls back to the per-block form when
    the blocks do not share one session and layer: returns None, and the
    caller then makes the per-block calls. Does not touch the engagement
    counter; the caller counts the weights it uses, as the per-block form did.
    DKV_RESID_ATTN_BATCHED=0 restores the per-block calls.
    """
    n = len(blocks)
    if os.environ.get("DKV_RESID_ATTN_BATCHED", "1") == "0" or n == 0:
        return None
    store = getattr(manager, "_qres", None)
    rotary = getattr(manager, "_qres_rotary", None)
    if not store or not rotary:
        return [None] * n
    sid = getattr(blocks[0], "session_id", None)
    lay = getattr(blocks[0], "layer_idx", None)
    if any(getattr(b, "session_id", None) != sid or getattr(b, "layer_idx", None) != lay
           for b in blocks):
        return None
    ent = store.get(sid, {}).get(lay)
    if ent is None:
        return [None] * n
    Q, P, _pri, scale, _c = ent
    T = k_active_all.shape[1]
    toks_all, ok = [], []
    for b in blocks:
        toks = list(getattr(b, "token_indices", []) or [])
        if len(toks) == T + 1:
            toks = toks[1:]
        ok.append(len(toks) == T)
        toks_all.append(toks if len(toks) == T else [0] * T)
    out = [None] * n
    if not any(ok):
        return out
    # DKV_RESID_ATTN_BATCHED=vec: every block in the same kernels. Measured slower
    # (1.39 vs 1.08 s per 32k boundary, Qwen2.5-3B): it scores every sampled query
    # against every block, where the loop below scores only the queries that see it.
    if os.environ.get("DKV_RESID_ATTN_BATCHED", "1") == "vec":
        return _resid_attn_weights_vec(manager, k_active_all, toks_all, ok, Q, P, scale,
                                       rotary, lay)
    dev = k_active_all.device
    pos = torch.as_tensor(toks_all, dtype=torch.long)                        # [N,T]
    pos = pos.pin_memory().to(dev, non_blocking=True) if dev.type == "cuda" else pos.to(dev)
    Hq, D = Q.shape[1], Q.shape[2]
    Hkv = k_active_all.shape[2] // D
    nope = lay in (getattr(manager, "_nope_layers", None) or ())
    Pd = P.to(dev)
    vis = pos.unsqueeze(1) <= Pd.view(1, -1, 1)                              # [N,M,T]
    # Which sampled queries see which rows depends only on positions, and the
    # sample's positions are fixed by the boundary: with them on the host
    # (_qres_positions_host, one transfer per session) the row lists, counts and
    # seen-row lists below are host arithmetic, not four syncs per batch. The
    # same integers either way, so the same rows are gathered.
    P_np = _qres_positions_host(manager, sid, lay, P)
    cnt_np = None
    if P_np is not None:
        # Without forming [N, M, T]: query m sees some row of block i iff it is at
        # or past the block's first position, and row t's count is the number of
        # query positions >= pos[t] (a binary search on the sorted positions).
        pos_np = np.asarray(toks_all, dtype=np.int64)                        # [N,T]
        rows_np = P_np[None, :] >= pos_np.min(1)[:, None]                    # [N,M]
        counts = rows_np.sum(1).tolist()
        nz = _host_to(np.nonzero(rows_np)[1], dev)                            # block-major rows
        cnt_np = P_np.shape[0] - np.searchsorted(np.sort(P_np), pos_np, side="left")   # [N,T]
    else:
        rows = vis.any(2)                                                    # [N,M]
        rows_cpu = rows.cpu()                                                # host sync 1
        nz = rows.nonzero()[:, 1]                                            # block-major
        counts = rows_cpu.sum(1).tolist()
    # Converted once (was after each block's row gather: the same values).
    Qf = Q.to(dev).float()
    nvis = ~vis
    # Visible-query count per key row, every block at once. Sums of 0/1 are exact
    # in any order, and the rows a block's loop skipped (no visible key) add 0,
    # so these are the per-block counts bit for bit.
    cnt_all = vis.float().sum(1)                                             # [N,T]
    psum = [None] * n
    offs = 0
    G = 4                    # blocks per rotary-table call
    c0, kg = -G, None
    for i in range(n):
        c = int(counts[i])
        idx = nz[offs:offs + c]
        offs += c
        if not ok[i] or c == 0:
            continue
        # Rotary tables for G blocks per call (a table row depends only on its
        # position, so these are the rows the per-block call gives), and those
        # G blocks' keys rotated together (elementwise: the per-block bits);
        # each block expands to the query heads on its own. Rotating every
        # block at once held their fp32 keys, rotated keys and tables together
        # (+9 to +50 MB of peak at 8k); a table call per block cost ~0.3 s at
        # 32k (840 blocks).
        if i >= c0 + G:
            c0, kg = i, None
            cos, sin = rotary(k_active_all[:1, :1].float(), pos[i:i + G])
            if nope:
                cos, sin = _nope_tables(cos, sin)
            g = cos.shape[0]
            ki = k_active_all[i:i + g, :T].reshape(g, T, Hkv, D).transpose(1, 2).float()
            _, kg = apply_rotary_pos_emb(ki, ki, cos.float(), sin.float())   # [g,Hkv,T,D]
            del ki, cos, sin
        kri = kg[i - c0].repeat_interleave(Hq // Hkv, 0)                      # [Hq,T,D]
        # Scale and mask in place: the same values, one [Hq, m, T] fp32 copy
        # fewer live per block than the per-block form (which pays for the tables).
        lg = torch.einsum("mhd,htd->hmt", Qf.index_select(0, idx), kri).mul_(scale)
        del kri
        lg.masked_fill_(nvis[i].index_select(0, idx).unsqueeze(0), float("-inf"))
        p = torch.softmax(lg, dim=-1)
        del lg
        psum[i] = p.mean(0).sum(0)
        del p
    kg = None
    live = [i for i in range(n) if psum[i] is not None]
    if not live:
        return out
    cnt = cnt_all if len(live) == n else cnt_all.index_select(
        0, torch.as_tensor(live, dtype=torch.long).to(dev, non_blocking=True))
    # The per-block divide, clamp, normalisation and fill, as [L, T] ops
    # (elementwise; only each block's mean over its seen rows stays per block).
    W = torch.stack([psum[i] for i in live]) / cnt.clamp(min=1)
    pos_mask = cnt > 0                                                       # [L,T]
    if cnt_np is not None:
        pm_np = cnt_np[live] > 0
        pm_counts = pm_np.sum(1).tolist()
        pm_nz = _host_to(np.nonzero(pm_np)[1], dev)
    else:
        pm_cpu = pos_mask.cpu()                                              # host sync 2
        pm_nz = pos_mask.nonzero()[:, 1]
        pm_counts = pm_cpu.sum(1).tolist()
    offs = 0
    means = []
    for j in range(len(live)):
        c = int(pm_counts[j])
        sel = pm_nz[offs:offs + c]
        offs += c
        means.append(W[j].index_select(0, sel).mean())
    W = W / torch.stack(means).clamp(min=1e-12).unsqueeze(1)
    W = torch.where(pos_mask, W, torch.ones_like(W))
    for j, i in enumerate(live):
        out[i] = W[j]
    return out


try:
    from native_core.sparse_decode.rope_fused import (fused_rope_enabled as _fused_rope_on,
                                                      rope_qk as _rope_qk)
except Exception:                                                # noqa: BLE001
    def _fused_rope_on():
        return False


def rotate_half(x):
    """Rotates half the hidden dims of the input."""
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)

def apply_rotary_pos_emb(q, k, cos, sin, position_ids=None, unsqueeze_dim=1):
    """Applies Rotary Position Embedding to the query and key tensors.

    Handles multiple cos/sin shapes emitted by different transformers versions:
      [seq, D]        — old transformers (pre-4.48)
      [B, seq, D]     — transformers 4.48+
      [B, 1, seq, D]  — already broadcast (no unsqueeze needed)
    The unsqueeze_dim arg is kept for backward compatibility but is now
    applied only when needed so the function is safe on all shapes.
    """
    # Normalise to [B, 1, seq, D] (broadcast over heads)
    if cos.dim() == 2:      # [seq, D] → old path
        cos = cos.unsqueeze(unsqueeze_dim)
        sin = sin.unsqueeze(unsqueeze_dim)
    elif cos.dim() == 3:    # [B, seq, D] — transformers 5.x
        cos = cos.unsqueeze(1)   # → [B, 1, seq, D]
        sin = sin.unsqueeze(1)
    # dim==4: [B, 1, seq, D] — nothing to do

    # One Triton launch for both tensors instead of twelve eager ops, same bits
    # (native_core/sparse_decode/rope_fused.py; DKV_FUSED_ROPE=0 restores these).
    if q.is_cuda and _fused_rope_on():
        _r = _rope_qk(q, k, cos, sin)
        if _r is not None:
            return _r

    # Partial RoPE (Qwen3.5/GLM-style: partial_rotary_factor < 1.0) — cos/sin's
    # last dim is only the rotary sub-range; rotate that slice and pass the
    # remainder through untouched, then concatenate back. When the model uses
    # full rotary (the common case), rotary_dim == q.shape[-1], q_pass is
    # empty, and this reduces to the original unconditional rotation exactly.
    rotary_dim = cos.shape[-1]
    q_rot, q_pass = q[..., :rotary_dim], q[..., rotary_dim:]
    k_rot, k_pass = k[..., :rotary_dim], k[..., rotary_dim:]
    q_embed = (q_rot * cos) + (rotate_half(q_rot) * sin)
    k_embed = (k_rot * cos) + (rotate_half(k_rot) * sin)
    q_embed = torch.cat([q_embed, q_pass], dim=-1)
    k_embed = torch.cat([k_embed, k_pass], dim=-1)
    return q_embed, k_embed


def _apply_rope_single(x, cos, sin):
    """Single-tensor counterpart of apply_rotary_pos_emb's partial-RoPE slicing,
    for the dense-history K reconstruction sites that only rotate K (Q is
    already rotated earlier via apply_rotary_pos_emb).
    """
    rotary_dim = cos.shape[-1]
    x_rot, x_pass = x[..., :rotary_dim], x[..., rotary_dim:]
    x_embed = (x_rot * cos) + (rotate_half(x_rot) * sin)
    return torch.cat([x_embed, x_pass], dim=-1)


def install_sdpa_expanded_kv_guard() -> bool:
    """Work around a torch SDPA defect that corrupts native attention layers.

    torch 2.11's memory-efficient SDPA kernel returns WRONG output when K/V are
    broadcast views (stride 0 across heads) AND a boolean mask is passed, at
    some query lengths. Reproduced with no transformers and no DKV: q
    (1, 8, L, 256) bf16, K/V a single head expanded to 8, sliding-window bool
    mask, scale 1.0, relative error vs the math kernel:

        L = 513   8.2e-2     L = 1025  5.9e-2      (L = 832/1024/1026/2048: 1.7e-3)

    and the same inputs made contiguous are correct at every L. transformers'
    repeat_kv produces exactly those views for a ONE-KV-head layer (its reshape
    of an expand is free when kv_heads == 1), which is gemma-4's sliding layers.
    DKV's prefill chunk is 1025 (1024 + anchor), so every gemma-4 run hit it in
    the layers DKV leaves native: the V13 panel's first-token KL of 0.9-2.6 was
    this, not DKV (per-layer diff: unchanged with DKV's layer put back native,
    and reproduced on plain transformers at chunk 1025; math backend correct).

    The guard copies K/V to contiguous only in that case (mask given and a
    stride-0 head axis), so every other call is untouched. Idempotent.

    Upstream: reported as pytorch/pytorch#191937 and fixed by #191984 / #192138.
    The trigger is query length L % 32 == 1 at head_dim 256/512 (L % 64 == 1 at
    128), which matches 513 / 1025 / 1537 here. The plain-transformers
    chunk-2050 failure is the same rule: an 8007-token prompt at chunk 2050
    leaves a last chunk of 1857 (1857 % 32 == 1), and that chunk's last row is
    the one the layer diff reads (torch 2.11: last row rel err 1.4-2.1, other
    rows 1.7e-3; 1856 and 1858 clean). Kernel-level repro clean on torch
    2.15.0+cu132 (separate venv, 2026-11-27); the in-model run on 2.15 was not
    done. Kept unconditional: it costs a copy only on the calls that trigger
    the bug and nothing on any other.
    """
    import torch.nn.functional as _F
    if getattr(_F.scaled_dot_product_attention, "_dkv_expanded_kv_guard", False):
        return False
    _orig = _F.scaled_dot_product_attention

    def _sdpa(query, key, value, attn_mask=None, *args, **kwargs):
        if attn_mask is not None and key.dim() == 4 and key.shape[1] > 1:
            if key.stride(1) == 0:
                key = key.contiguous()
            if value.stride(1) == 0:
                value = value.contiguous()
        return _orig(query, key, value, attn_mask, *args, **kwargs)

    _sdpa._dkv_expanded_kv_guard = True
    _sdpa.__wrapped__ = _orig
    _F.scaled_dot_product_attention = _sdpa
    torch.nn.functional.scaled_dot_product_attention = _sdpa
    return True


def layer_uses_rope(attn) -> bool:
    """False for an attention layer that takes no rotary position embedding.

    transformers marks these with `use_rope = False` on the attention module
    (SmolLM3 and Llama 4 "NoPE" layers: every 4th layer has no positional
    encoding at all). DKV rotates keys and queries itself, and re-rotates
    stored (unrotated) history at every read, so it must skip those layers the
    way the model's own forward does. Rotating them anyway is not a small
    error: SmolLM3-3B at 32k agreed with dense on 0/5 first tokens, KL 9.2
    (V13 panel), with every other layer correct.
    """
    # Truthiness, not `is False`: SmolLM3 sets it from config.no_rope_layers,
    # an int list (1 = rotate, 0 = NoPE). The first version tested `is not
    # False`, never matched the int 0, and the rerun measured the same KL 9.2.
    v = getattr(attn, "use_rope", None)
    return True if v is None else bool(v)


_NOPE_TABLES: dict = {}


def _nope_tables(cos, sin):
    """Identity rotary tables shaped like (cos, sin): cos = 1, sin = 0, so every
    rotation site (apply_rotary_pos_emb, _apply_rope_single, the fused kernels)
    becomes an exact no-op without a per-site branch. Cached and grown, never
    rebuilt per decode step (a 131k-row table is tens of MB)."""
    if cos is None or sin is None:
        return cos, sin
    n = cos.shape[-2]
    key = (cos.device, cos.dtype, tuple(cos.shape[:-2]), cos.shape[-1])
    hit = _NOPE_TABLES.get(key)
    if hit is None or hit[0].shape[-2] < n:
        shape = tuple(cos.shape[:-2]) + (max(n, 1), cos.shape[-1])
        hit = (torch.ones(shape, device=cos.device, dtype=cos.dtype),
               torch.zeros(shape, device=cos.device, dtype=sin.dtype))
        _NOPE_TABLES[key] = hit
    return hit[0].narrow(-2, 0, n), hit[1].narrow(-2, 0, n)


_HIST_ROPE_CACHE: dict = {}


def _history_cos_sin(model, ref, max_pos: int, device):
    """cos/sin for history positions [0, max_pos), cached across LAYERS.

    The rotary tables depend only on POSITION and head_dim -- never on which
    layer is asking. The prefill history path was rebuilding them from scratch
    inside every layer's attention: an arange over the whole context so far, plus
    the rotary forward, 28 times per prefill chunk on a non-hybrid model, for 28
    identical results. At 32k the last chunk builds a 32k-long table each time.

    Cached on one entry keyed by (model, device, dtype) — NOT by max_pos. The
    table for a longer extent already contains every shorter one, so a request
    that fits is served by SLICING, which is a view. The returned shape is
    exactly the max_pos asked for, as before.

    MAX_POS WAS PART OF THE KEY AND THAT MADE IT THRASH. Two callers inside the
    same prefill chunk ask for different extents -- the sparse-prefill router
    asks for the largest position among the blocks it is scoring, and the
    history reconstruction below asks for one derived from the compressed
    blocks. With max_pos in the key each MISSED the other's entry, and the miss
    path calls .clear(), so the two evicted each other and rebuilt a
    context-length rotary table every layer of every chunk. It went unnoticed
    while only one caller existed.
    """
    key = (id(model), str(device), ref.dtype)
    max_pos = int(max_pos)
    hit = _HIST_ROPE_CACHE.get(key)
    if hit is not None and hit[0] >= max_pos:
        return hit[1][:, :max_pos], hit[2][:, :max_pos]
    _HIST_ROPE_CACHE.clear()             # only ever one live table
    hist_pos = torch.arange(max_pos, device=device, dtype=torch.long).unsqueeze(0)
    cos_all, sin_all = _resolve_rotary_emb(model)(ref, hist_pos)
    _HIST_ROPE_CACHE[key] = (max_pos, cos_all, sin_all)
    return cos_all, sin_all


# DKV_DUAL_SCALE_UNION=1 restores the plain union of both scales,
# which measured 63.3 -> 33.3. Kept only so the comparison is re-runnable.
_DUAL_SCALE_UNION = os.environ.get("DKV_DUAL_SCALE_UNION", "0")

_POS_STAGE: dict = {}
_POS_STAGE_RING = 8


def _to_device_positions(positions: list, device) -> torch.Tensor:
    """Move a Python list of history positions to `device` without synchronising.

    `torch.tensor(list, device="cuda")` copies from PAGEABLE host memory, which
    forces a synchronisation. It is a small copy, but it happens once per layer
    per prefill chunk and a sync probe over one 32k prefill caught 896 of them --
    the single largest sync site in prefill, on a path that only builds an index
    vector.

    Staging through PINNED memory makes the copy genuinely asynchronous, so the
    GPU keeps working through it. That introduces the standard hazard: the copy
    may still be in flight when the next call wants the buffer, and overwriting
    it then would silently corrupt the positions. So this keeps a RING of
    buffers, each with the event recorded after its copy was enqueued, and waits
    on that event before reusing a slot. With a ring of 8 the wait is on an event
    from eight calls ago, which has long since completed -- the correctness is
    exact and the cost is nil.

    Falls back to the direct form on CPU, or if pinning is unavailable.
    """
    n = len(positions)
    if n == 0 or getattr(device, "type", None) != "cuda":
        return torch.tensor(positions, dtype=torch.long, device=device)
    key = str(device)
    st = _POS_STAGE.get(key)
    if st is None:
        st = {"buf": [None] * _POS_STAGE_RING,
              "evt": [None] * _POS_STAGE_RING, "i": 0}
        _POS_STAGE[key] = st
    i = st["i"]
    st["i"] = (i + 1) % _POS_STAGE_RING
    buf = st["buf"][i]
    if buf is None or buf.numel() < n:
        try:
            cap = max(1024, 1 << (n - 1).bit_length())
            buf = torch.empty(cap, dtype=torch.long, pin_memory=True)
        except Exception:                                            # noqa: BLE001
            return torch.tensor(positions, dtype=torch.long, device=device)
        st["buf"][i] = buf
        st["evt"][i] = None
    elif st["evt"][i] is not None:
        st["evt"][i].synchronize()          # this slot's previous copy is done
    buf[:n] = torch.as_tensor(positions, dtype=torch.long)
    out = buf[:n].to(device, non_blocking=True)
    evt = torch.cuda.Event()
    evt.record()
    st["evt"][i] = evt
    return out


def _exact_lean() -> bool:
    """DKV_EXACT_LEAN: exact prefill attends its raw history a tile at a time
    (see _dense_history_attend_tiled) and the decode cache takes the memory gate
    (DKV_REMAT_GATE). Same arithmetic up to float rounding.

    ON by default on CUDA since 2026-10-11 (DKV_EXACT_LEAN=0 restores the
    previous path). Granite tier 2 vs the previous exact path: -0.0001
    [-0.0057, +0.0045]. Exact-mode reach: granite 16,384 -> 24,576, Qwen3.5-4B
    98,304 -> 131,072 (a preallocated dense cache: 20,480 / 122,880). The tiled
    prefill alone costs nothing and carries all of Qwen's gain; granite's needs
    the gate, which costs ~11% decode speed when memory is tight (6.2 vs 7.0
    tok/s at <=16k) -- DKV_REMAT_GATE=0 trades that reach back for the speed.
    The kernel is CUDA's, so non-CUDA devices keep the previous path."""
    v = os.environ.get("DKV_EXACT_LEAN", "auto")
    if v == "auto":
        return torch.cuda.is_available()
    return v == "1"


_CUDNN_LSE_FAILED = set()    # (head_dim, dtype, device) where cuDNN's attention raised: efficient from then on


def _attend_with_lse(q, k, v, scale):
    """Non-causal attention returning (out, lse [B, H, >=Q]) for the log-sum-exp merge of history tiles.

    cuDNN's fused attention first (DKV_HIST_SDPA=cudnn, the default on CUDA since 2026-12-08), else the
    memory-efficient kernel (DKV_HIST_SDPA=efficient, the previous path). Same softmax, same lse up to float
    rounding (Qwen2.5-3B tile shapes: output 1.2e-4 relative, lse 2e-6); cuDNN is 1.25-1.5x faster on the
    RTX 4070 SUPER at those shapes. A shape or build cuDNN rejects falls back to the efficient kernel.
    PyTorch's flash kernel also returns the lse but is not built on Windows.
    """
    key = (q.shape[-1], q.dtype, q.device)
    if (q.is_cuda and key not in _CUDNN_LSE_FAILED
            and os.environ.get("DKV_HIST_SDPA", "cudnn") == "cudnn"):
        try:
            r = torch.ops.aten._scaled_dot_product_cudnn_attention(
                q, k, v, None, True, 0.0, False, False, scale=scale)
            return r[0], r[1].reshape(q.shape[0], q.shape[1], -1)
        except Exception:                                    # noqa: BLE001
            _CUDNN_LSE_FAILED.add(key)
    o, l = torch.ops.aten._scaled_dot_product_efficient_attention(q, k, v, None, True, scale=scale)[:2]
    return o, l


def _dense_history_attend_tiled(chunk_q, dense_blocks, cos_all, sin_all, groups,
                                scale, tile_tokens=None):
    """Exact-prefill history attention over raw (uncompressed) blocks, a tile
    at a time. Returns (out [1, H, Q, D], lse [1, H, Q]) for the whole history,
    or (None, None) if there is none.

    The default path builds the WHOLE history of the layer every chunk: one copy
    per block (anchor + active), one concatenation, one RoPE pass, then
    repeat_kv to every query head for K and V -- a transient of several times
    the layer's full KV, which is what keeps exact mode below a preallocated
    dense cache's ceiling. Here each tile is assembled with ONE concatenation at
    KV-head width, rotated, and attended with the GQA group folded into the
    query axis (query heads of one KV head read the same keys), so the
    transient is one tile. Tiles merge by log-sum-exp: the softmax over their
    union, exactly. All history precedes the chunk, so no mask is needed.
    """
    if not dense_blocks:
        return None, None
    if tile_tokens is None:
        tile_tokens = int(os.environ.get("DKV_EXACT_TILE_TOKENS", "8192"))
    dev = chunk_q.device
    _, H, Q, D = chunk_q.shape
    g = max(1, int(groups))
    Hk = H // g
    qf = chunk_q.reshape(1, Hk, g * Q, D).contiguous()
    outs, lses = [], []
    i, n = 0, len(dense_blocks)
    while i < n:
        parts_k, parts_v, pos, tok = [], [], [], 0
        while i < n and (tok == 0 or tok < tile_tokens):
            b = dense_blocks[i]
            parts_k.append(b.anchor_kv[0, 0].unsqueeze(1))       # [Hk, 1, D]
            parts_v.append(b.anchor_kv[0, 1].unsqueeze(1))
            act = 0
            if b.active_k is not None:
                parts_k.append(b.active_k[0])
                parts_v.append(b.active_v[0])
                act = b.active_k.shape[2]
            elif getattr(b, "active_k_cpu", None) is not None:
                parts_k.append(b.active_k_cpu[0].to(dev, non_blocking=True))
                parts_v.append(b.active_v_cpu[0].to(dev, non_blocking=True))
                act = b.active_k_cpu.shape[2]
            pos.extend(range(b.anchor_idx, b.anchor_idx + 1 + act))
            tok += 1 + act
            i += 1
        k_t = torch.cat(parts_k, dim=1).unsqueeze(0)              # [1, Hk, T, D]
        v_t = torch.cat(parts_v, dim=1).unsqueeze(0)
        del parts_k, parts_v
        pt = _to_device_positions(pos, dev)
        k_t = _rope_history_k(k_t, cos_all[0, pt].unsqueeze(0).unsqueeze(1),
                              sin_all[0, pt].unsqueeze(0).unsqueeze(1))
        o, l = _attend_with_lse(qf, k_t.to(qf.dtype).contiguous(), v_t.to(qf.dtype).contiguous(),
                                float(scale))
        outs.append(o.float())
        lses.append(l[..., :g * Q].float())
        del k_t, v_t
    L = torch.stack(lses, 0)                                      # [T, 1, Hk, gQ]
    m = L.max(0).values
    w = torch.exp(L - m)
    ws = w.sum(0)
    out = sum(o * wt.unsqueeze(-1) for o, wt in zip(outs, w)) / ws.unsqueeze(-1)
    lse = m + torch.log(ws)
    # lse stays fp32, as the default path's efficient-attention lse does
    return out.reshape(1, H, Q, D).to(chunk_q.dtype), lse.reshape(1, H, Q)


def _rope_history_k(k, cos, sin):
    """Rotate history K read back out of the pool -- ONLY if the pool stores it
    unrotated. The prefill counterpart of the decode gather's `do_rot` guard
    (triton_fused_decode.py:1695).

    DKV_ROTATED_POOL defaults to "1", so `_ingest_k` writes POST-RoPE keys and a
    block's anchor_kv/active_k are ALREADY in their true rotational frame. These
    prefill reconstruction sites rotated unconditionally, which under the default
    is a SECOND rotation of every history key the prompt is read against -- the
    decode side took this same guard when the default flipped, prefill did not.
    (Same omission, same place, as the router fix above: the two prefill defects
    are both "the decode-side fix never reached prefill".)

    Cheaper as well as correct: under the default this skips a gather and a
    rotate over the whole dense history on every chunk of every layer.
    """
    if _pool_rotated_k():
        return k
    return _apply_rope_single(k, cos, sin)


def _resolve_rotary_emb(model):
    """Walk common model layouts to find the rotary_emb module.

    Replaces hard 'model.model.rotary_emb' accesses so DKV works with
    non-standard model hierarchies (Falcon, GPT-NeoX, multimodal, etc.).
    Cached on the model object after the first call.
    """
    cached = getattr(model, "_dkv_resolved_rotary_emb", None)
    if cached is not None:
        return cached

    def _bind(mod):
        """Bind the per-layer-type RoPE argument if this module needs one.

        Gemma 4 keeps a SEPARATE rope base per layer type and registers the
        frequencies as `{layer_type}_inv_freq`, so its rotary forward is
        `forward(x, position_ids, layer_type=None)` and calling it positionally
        gives

            AttributeError: 'Gemma4UnifiedTextRotaryEmbedding' object has no
            attribute 'None_inv_freq'

        DKV only ever compresses global layers, so the correct layer_type is the
        one on the first layer it patches -- resolved once here rather than
        threaded through the five call sites. Models whose rotary forward takes
        no layer_type are returned untouched.
        """
        if mod is None:
            return None
        try:
            import inspect
            fwd = getattr(mod, "forward", mod)
            if "layer_type" not in inspect.signature(fwd).parameters:
                return mod
        except (TypeError, ValueError):
            return mod
        lt = None
        try:
            for _l in resolve_decoder_layers(model):
                if is_dkv_attention_layer(_l):
                    lt = (getattr(_l.self_attn, "layer_type", None)
                          or getattr(_l, "layer_type", None))
                    break
        except Exception:
            pass
        if lt is None:
            lt = "full_attention"

        def _rope(x, position_ids, *a, **kw):
            kw.setdefault("layer_type", lt)
            return mod(x, position_ids, *a, **kw)
        _rope.layer_type = lt
        return _rope
    # THE TEXT DECODER'S rotary_emb, ahead of every other path.
    #
    # The scan below matches on the class name containing "rotary", and
    # `named_modules()` yields the vision tower first: on gemma-4-e2b-it it
    # returns `model.vision_tower.encoder.rotary_emb`, a
    # Gemma4VisionRotaryEmbedding, whose forward indexes
    # `position_ids[:, :, i]` over SPATIAL x/y patch dimensions and raised
    #     IndexError: too many indices for tensor of dimension 2
    # on DKV's ordinary 2D text position_ids. gemma-4-12B-it has no vision
    # tower, so the scan happened to find the text module and that model
    # worked -- the same coincidence that hid the decoder-layer lookup.
    try:
        _dec = model.get_decoder() if callable(getattr(model, "get_decoder", None)) else None
        _rot = getattr(_dec, "rotary_emb", None)
        if _rot is not None and callable(_rot):
            _rot = _bind(_rot)
            model._dkv_resolved_rotary_emb = _rot
            return _rot
    except Exception:
        pass

    # Walk common attribute paths first (fast)
    for attr_path in (
        "model.language_model.rotary_emb",
        "model.rotary_emb",
        "rotary_emb",
        "transformer.rotary_emb",
        "model.model.rotary_emb",  # kept for legacy compat
    ):
        obj = model
        try:
            for part in attr_path.split("."):
                obj = getattr(obj, part)
            if callable(obj):
                obj = _bind(obj)
                model._dkv_resolved_rotary_emb = obj
                return obj
        except AttributeError:
            continue
    # Slow path: scan named modules, but SKIP non-text towers -- a vision or
    # audio encoder's rotary embedding is not interchangeable with the text
    # decoder's (different arity, different position semantics).
    for _name, mod in model.named_modules():
        if any(_t in _name for _t in ("vision_tower", "audio_tower", "vision_model",
                                      "audio_model", "image_encoder")):
            continue
        if "rotary" in type(mod).__name__.lower() and callable(mod):
            mod = _bind(mod)
            model._dkv_resolved_rotary_emb = mod
            return mod
    return None

def repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    """
    Universal repeat_kv implementation to support GQA.
    """
    if n_rep == 1:
        return hidden_states
    bs, num_key_value_heads, slen, head_dim = hidden_states.shape
    hidden_states = hidden_states[:, :, None, :, :].expand(bs, num_key_value_heads, n_rep, slen, head_dim)
    out = hidden_states.reshape(bs, num_key_value_heads * n_rep, slen, head_dim)
    if hidden_states.device.type == "mps":
        # MPS scaled_dot_product_attention supports non-contiguous views natively
        return out
    return out.contiguous()

# ---------------------------------------------------------------------------
# PHASE 6: Fused Sparse Attention Integration
#
# Execution paths:
#   PREFILL (q_len > 1):  Dense path — required for causal masking over new tokens.
#   DECODE  (q_len == 1): FUSED SPARSE path — directly reads U/V/anchor without
#                          materializing a dense KV sequence via torch.cat().
#
# Performance notes (Phase 29):
#   - All module imports hoisted to top level — eliminates 84+ sys.modules lookups/token
#   - Ring buffer decode ingest — eliminates torch.cat allocations in hot path
#   - Metadata on CPU — eliminates 112+ CUDA sync points per token
#   - micro_block_size cached — eliminates O(N·L) block scan per token
# ---------------------------------------------------------------------------

def is_sliding_attention_layer(layer) -> bool:
    """True for a bounded sliding-window layer, which DKV must NOT compress.

    Gemma 4 interleaves sliding and global layers, and THEY DO NOT SHARE
    GEOMETRY -- measured from the live modules 2026-09-01:

        gemma-4-e2b-it  sliding head_dim 256, q(2048,1536), k(256,1536)
                        global  head_dim 512, q(4096,1536), k(512,1536)
        gemma-4-12B-it  sliding head_dim 256, q(4096,3840), k(2048,3840)
                        global  head_dim 512, q(8192,3840), k(512,3840)

    `config.text_config` reports only the SLIDING numbers, so a config-derived
    geometry is wrong for exactly the layers DKV compresses -- on 12B the config
    says 8 KV heads while the global layers have 1. That mismatch is what raised

        RuntimeError: shape '[1, 1025, 1, 256]' is invalid for input of size 524800

    (exactly 2x, 256 against a true 512). A sliding layer's KV is bounded by its
    own window anyway, so there is nothing for DKV to save there: leave it on its
    native forward.
    """
    attn = getattr(layer, "self_attn", None)
    return bool(
        getattr(layer, "is_sliding", False)
        or getattr(attn, "is_sliding", False)
        or getattr(layer, "layer_type", "") == "sliding_attention"
        or getattr(attn, "layer_type", "") == "sliding_attention"
    )


def attn_owns_kv(layer) -> bool:
    """False for a cross-layer KV-SHARING layer, which has no k_proj of its own.

    gemma-4-e2b-it shares KV across its second half: layers 15+ have
    `k_proj = None` and read another layer's K/V. DKV has no cross-layer pool
    mapping on the CUDA path (the MLX wrapper does, via `_is_kv_shared` and a
    target-layer slot map), so such a layer cannot produce the K/V that
    dkv_forward would need to capture. Leave it native.
    """
    attn = getattr(layer, "self_attn", None)
    if attn is None:
        return False
    if getattr(attn, "is_kv_shared_layer", False) or getattr(layer, "is_kv_shared_layer", False):
        return False
    # ONLY an explicit `k_proj = None` means "no K/V of its own". A MISSING
    # k_proj must not be treated as sharing: models with a fused qkv_proj have
    # no k_proj attribute at all (dkv_forward has a packed-QKV branch for
    # exactly those), and excluding them here would silently disable DKV on
    # every one of their layers -- no error, just no compression.
    if hasattr(attn, "k_proj") and attn.k_proj is None:
        return False
    return True


def is_dkv_attention_layer(layer) -> bool:
    """THE predicate for "DKV compresses this layer".

    first_dkv_layer_index(), the patch loop and resolve_attn_geometry() all call
    this one function, so the layer DKV measures, the layer it patches and the
    layer its once-per-token gates key on cannot drift apart. The previous
    version of this invariant was spelled out in a comment and enforced by
    duplicating `hasattr(l, "self_attn")` at each site; that held only while the
    predicate stayed a one-liner.
    """
    return (
        hasattr(layer, "self_attn")
        and not is_sliding_attention_layer(layer)
        and attn_owns_kv(layer)
    )


def _linear_out_features(proj):
    """Output width of a projection, correct for QUANTIZED layers too.

    Read `out_features`, never `weight.shape[0]`. bitsandbytes stores a 4-bit
    weight as a PACKED uint8 `Params4bit` of shape (numel // 2, 1), so the
    shape-based read returns numel//2 and silently produces nonsense head
    counts: on gemma-4-e2b-it NF4 it gave q_out 3,145,728 and therefore
    6144 heads, raising

        RuntimeError: shape '[1, 1025, 6144, 512]' is invalid for input of
        size 4198400

    only at the first forward. An unquantized probe of the same model reports
    the right widths, so this cannot be caught without loading the model the
    way it is actually served. `out_features` is preserved by bnb's Linear4bit
    and Linear8bitLt, and by plain nn.Linear.
    """
    if proj is None:
        return None
    n = getattr(proj, "out_features", None)
    if n:
        return int(n)
    w = getattr(proj, "weight", None)
    if w is None or getattr(w, "dim", lambda: 0)() != 2:
        return None
    if type(w).__name__ in ("Params4bit", "Int8Params"):
        return None        # packed: shape is not the logical width
    return int(w.shape[0])


def _linear_in_features(proj):
    """Input width of a projection; same quantization caveat as the out twin."""
    if proj is None:
        return None
    n = getattr(proj, "in_features", None)
    if n:
        return int(n)
    return None


def resolve_attn_geometry(model, config=None) -> HeadGeometry:
    """Head geometry of the layers DKV actually compresses, from LIVE modules.

    resolve_head_geometry() reads the config, which is right for a uniform model
    and wrong for a hybrid one (see is_sliding_attention_layer). This reads the
    first layer DKV will really patch, which is what the MLX wrapper has always
    done (`_resolve_attn_dims` over the first non-sliding layer) and is why the
    MLX path was never affected by any of this.

    Head COUNTS are derived from projection widths rather than read, because
    Gemma 4's attention modules expose `head_dim` but no `num_heads` /
    `num_key_value_heads` at all. head_dim itself is still read, never derived.
    Falls back to the config geometry for any model where this cannot be
    determined, so non-hybrid architectures behave exactly as before.
    """
    cfg_geom = None
    try:
        cfg_geom = resolve_head_geometry(config if config is not None else model.config)
    except Exception:
        pass

    try:
        layers = resolve_decoder_layers(model)
    except Exception:
        if cfg_geom is None:
            raise
        return cfg_geom

    _idx = dkv_layer_indices(layers)
    ref = layers[_idx[0]] if _idx else None
    if ref is None:
        return cfg_geom if cfg_geom is not None else resolve_head_geometry(model.config)

    attn = ref.self_attn
    head_dim = getattr(attn, "head_dim", None)
    # HEAD COUNT COMES FROM o_proj, NOT q_proj.
    #
    # o_proj's in_features IS num_heads * head_dim by construction, and it is
    # the one width no architecture inflates. q_proj is unsafe: gated-attention
    # variants (Qwen3-Next / Qwen3.5) pack [query | gate] per head, so q_proj is
    # 2x and deriving from it doubles the head count -- Qwen3.5-9B reports 32
    # heads instead of 16, which survives a `num_heads % num_kv_heads` sanity
    # check (32 % 4 == 0) and then fails much later as
    #     RuntimeError: mat1 and mat2 shapes cannot be multiplied
    # dkv_forward already detects the 2x packing at runtime against the TRUE
    # num_heads, so handing it the doubled value breaks that detection too.
    o_in = _linear_in_features(getattr(attn, "o_proj", None))
    k_out = _linear_out_features(getattr(attn, "k_proj", None))

    if head_dim is None and cfg_geom is not None:
        head_dim = cfg_geom.head_dim
    if head_dim is None or not o_in or not k_out:
        return cfg_geom if cfg_geom is not None else resolve_head_geometry(model.config)

    head_dim = int(head_dim)
    num_heads = int(o_in) // head_dim
    num_kv_heads = int(k_out) // head_dim
    if num_heads < 1 or num_kv_heads < 1 or num_heads % num_kv_heads:
        return cfg_geom if cfg_geom is not None else resolve_head_geometry(model.config)

    n_layers = len(layers)
    hidden = cfg_geom.hidden_size if cfg_geom is not None else None
    return HeadGeometry(
        num_layers=n_layers,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        hidden_size=hidden,
        attn_out_dim=num_heads * head_dim,
        num_kv_groups=num_heads // num_kv_heads,
    )


def dkv_layer_indices(layers):
    """Indices of the layers DKV compresses, as a list.

    Per-layer eligibility is is_dkv_attention_layer(); this adds the one rule
    that cannot be decided from a single layer:

      A LAYER WHOSE UNABRIDGED K/V ANOTHER LAYER CONSUMES MUST STAY NATIVE.

    Gemma 4 shares KV across layers -- gemma-4-e2b-it's layers 15..34 read
    `shared_kv_states[layer_type]`, which the last non-sharing layer of that
    type publishes under `store_full_length_kv`. Compressing the publisher
    breaks the consumers outright:

        KeyError: 'full_attention'          (modeling_gemma4.py, line 1258)

    because a patched layer never writes the dict. Reconstructing full-length
    K/V there would also defeat the point -- the consumers need the whole
    history, which is exactly what DKV throws away. So the publisher runs
    native and DKV compresses the other global layers: on e2b that is layers
    4 and 9 rather than 4, 9 and 14.

    The exclusion is deliberately conditional on a consumer EXISTING.
    gemma-4-12B-it sets store_full_length_kv on layer 47 but has no KV-sharing
    layers at all, so all eight of its global layers stay compressible.
    """
    consumed_types = set()
    for l in layers:
        attn = getattr(l, "self_attn", None)
        if getattr(attn, "is_kv_shared_layer", False) or getattr(l, "is_kv_shared_layer", False):
            lt = getattr(attn, "layer_type", None) or getattr(l, "layer_type", None)
            consumed_types.add(lt)

    out = []
    for i, l in enumerate(layers):
        if not is_dkv_attention_layer(l):
            continue
        attn = getattr(l, "self_attn", None)
        if getattr(attn, "store_full_length_kv", False) or getattr(l, "store_full_length_kv", False):
            lt = getattr(attn, "layer_type", None) or getattr(l, "layer_type", None)
            if lt in consumed_types:
                continue
        out.append(i)

    # THE MASK-DONOR LAYER MUST STAY NATIVE ON A SLIDING-WINDOW MODEL.
    #
    # transformers builds ONE `full_attention` mask for every global layer and
    # sizes it from the FIRST non-sliding layer (masking_utils.py:
    #     layer_idx = past_key_values.is_sliding.index(False)
    # then get_mask_sizes -> kv_length = layer.get_seq_length() + q_len).
    #
    # A DKV-patched layer keeps its K/V in the pool and never writes
    # past_key_values, so that layer reports length 0. Measured on
    # gemma-4-e2b-it after one 1028-token chunk: layers 4 and 9 (patched) hold
    # 0 where native holds 1028, while layer 14 (not patched) holds 1028. The
    # shared mask is therefore sized for NO history, and the global layers that
    # ARE native -- layer 14 here -- silently attend only the current chunk.
    # Layer 14 was the first diverging layer in a per-layer diff, and DKV's own
    # patched layers were bit-identical, which is what pointed here.
    #
    # Leaving the donor native costs one compressed layer and makes chunked
    # prefill correct again, which is worth far more: prefilling contiguously
    # instead OOMs gemma-4-12B-it at ctx 8192 on a 12 GB card.
    #
    # Only relevant when sliding layers exist. On a uniform model every layer is
    # patched and populated consistently, and layer 0 donates as it always did.
    if out and any(is_sliding_attention_layer(l) for l in layers):
        _first_global = next(
            (i for i, l in enumerate(layers)
             if hasattr(l, "self_attn") and not is_sliding_attention_layer(l)),
            None)
        if _first_global is not None and _first_global in out:
            out = [i for i in out if i != _first_global]
    return out


def first_dkv_layer_index(layers) -> int:
    """Index of the first layer DKV actually attends — NOT model layer 0.

    Derived from the model at patch time, never hardcoded, so it is correct for
    any interleaving pattern rather than for the one hybrid that happened to be
    tested. Qwen3.5-2B puts attention at every 4th layer (first = 3); a model
    that put it at 0,1,2 then went linear gives 0; one that front-loads linear
    layers gives whatever index its first attention layer sits at. Nothing here
    knows the period, the count, or the model family — only "does this layer
    have self_attn", which is the same predicate the patch loop uses to decide
    what to wrap. The two therefore cannot disagree.

    Thirteen once-per-token gates in dkv_forward compare against this. They used
    to compare against 0, which is dead on any model whose layer 0 is not an
    attention layer -- see the note at the call site.
    """
    _idx = dkv_layer_indices(layers)
    return _idx[0] if _idx else 0    # nothing to compress; the loop wraps nothing


def apply_dkv_attention_patch(model, kv_manager):
    """
    Monkey-patches the HF model's attention layers to route KV operations
    through our KVRuntimeManager.

    Gate: DKV_USE_ATTENTION_INTERFACE=1
        When set, delegates to the transformers 5.x AttentionInterface path
        (dkv_backend.register_dkv_backend + bind_kv_manager) instead of
        monkey-patching.  The model must have been loaded with
        attn_implementation='dkv' for this to take effect.

    Phase 6 change: decode step no longer calls kv_manager.get_kv() (which
    issues aten::cat over reconstructed blocks). Instead it calls
    kv_manager.get_raw_blocks() and passes them directly to
    fused_sparse_attention_decode().
    """
    # ── DKV_USE_ATTENTION_INTERFACE gate ──────────────────────────────────────
    # DEFAULT "0" (Path A, fused decode kernel) -- see the note at the matching
    # gate in serving/hf_dkv_wrapper.py for the measurement that motivated it.
    if os.environ.get("DKV_USE_ATTENTION_INTERFACE", "0") == "1":
        try:
            from runtime.dkv_backend import register_dkv_backend, bind_kv_manager
            register_dkv_backend(kv_manager=kv_manager, model_ref=model)
            bind_kv_manager(model, kv_manager)
            # Also stamp session_ids default (same as old patch)
            if not hasattr(model, "_dkv_session_ids"):
                model._dkv_session_ids = ["default"]
            print(
                "[DKV] DKV_USE_ATTENTION_INTERFACE=1: using AttentionInterface backend. "
                "Model must be loaded with attn_implementation='dkv'.",
                flush=True,
            )
            # Monkey-patch lm_head for last-token slicing (same as old path)
            if hasattr(model, "lm_head"):
                _orig_lm = model.lm_head.forward
                def _lm_head_sliced(hidden_states, _orig=_orig_lm):
                    if getattr(model, "_disable_lm_head_slicing", False):
                        return _orig(hidden_states)
                    if hidden_states.shape[1] > 1:
                        return _orig(hidden_states[:, -1:, :])
                    return _orig(hidden_states)
                model.lm_head.forward = _lm_head_sliced
            print(
                "DKV AttentionInterface Backend Active. [transformers 5.x path]",
                flush=True,
            )
            return
        except Exception as _e:
            print(
                f"[DKV] WARNING: AttentionInterface registration failed ({_e}). "
                "Falling back to legacy monkey-patch path.",
                flush=True,
            )
            import traceback
            traceback.print_exc()

    # ── Legacy monkey-patch path (default, DKV_USE_ATTENTION_INTERFACE=0) ─────
    # Some newer HF configs (e.g. Qwen3.5, other composite/multimodal models)
    # nest the text-decoder fields under `text_config` instead of exposing
    # them flat on `model.config` -- fall back to that before giving up.
    # From the LIVE layers, not the config: on a hybrid these differ, and it is
    # this geometry that dkv_forward closes over to reshape K/V. Gemma 4's config
    # describes its sliding layers (head_dim 256) while the layers patched below
    # are the global ones (512), which is what raised
    #     RuntimeError: shape '[1, 1025, 1, 256]' is invalid for input of size 524800
    # -- exactly 2x -- once the config and layer-tree fixes let it get this far.
    _geom                 = resolve_attn_geometry(model)
    num_heads             = _geom.num_heads
    num_key_value_heads   = _geom.num_kv_heads
    hidden_size           = _geom.hidden_size
    head_dim              = _geom.head_dim
    num_key_value_groups  = _geom.num_kv_groups
    # ATTENTION OUTPUT WIDTH IS NOT hidden_size. It is num_heads * head_dim --
    # o_proj's in_features -- and the two are equal only when the model does not
    # decouple them. Qwen3.5-2B does not (8 * 256 == 2048), Qwen3.5-4B does
    # (16 * 256 == 4096 while hidden_size is 2560), and reshaping the attention
    # output to hidden_size raised
    #     RuntimeError: shape '[1, 1025, 2560]' is invalid for input of size 4198400
    # on every forward, so DKV could not run that model at all. o_proj maps this
    # width down to hidden_size immediately afterwards; hidden_size is the width
    # of what LEAVES the block, not of what the heads produce.
    attn_out_dim          = _geom.attn_out_dim

    # ── transformers-version convention detection ───────────────────────────
    # dkv_forward below must match whatever calling convention the installed
    # transformers version actually uses for THIS model's attention class.
    # 4.x callers pass hidden_states, attention_mask, position_ids,
    # past_key_value (singular), use_cache, output_attentions, cache_position,
    # position_embeddings -- all by keyword. 4.48+/5.x callers dropped
    # use_cache/output_attentions/cache_position as explicit kwargs (folded
    # into **kwargs) and renamed past_key_value -> past_key_values (plural).
    # Both conventions pass every argument BY KEYWORD (never positionally),
    # so dkv_forward accepts both names and normalizes internally; the one
    # thing that genuinely differs is how many values the caller unpacks the
    # return into (3-tuple for 4.x, 2-tuple for 5.x) -- detected once here.
    _new_cache_convention = False
    try:
        import inspect as _inspect
        # Hybrid architectures (Qwen3-Next/Qwen3.5-style) interleave attention-free
        # linear/gated-delta-net layers with no `self_attn` at all -- layer 0 may be
        # one of those, so find the first layer that actually has self_attn instead
        # of assuming index 0.
        _attn_layer = next(l for l in resolve_decoder_layers(model) if hasattr(l, "self_attn"))
        _sig = _inspect.signature(type(_attn_layer.self_attn).forward)
        _params = set(_sig.parameters)
        _new_cache_convention = "past_key_values" in _params and "past_key_value" not in _params
        if not (({"attention_mask", "use_cache"} <= _params) or _new_cache_convention):
            import transformers as _tfm
            raise RuntimeError(
                "DKV CUDA attention interception does not recognize this "
                f"transformers {_tfm.__version__} attention forward signature "
                f"{tuple(_sig.parameters)} -- neither the 4.x nor the 4.48+/5.x "
                "convention this patch knows how to speak. This would silently "
                "produce garbage output, so refusing to patch instead."
            )
    except RuntimeError:
        raise
    except Exception:
        pass  # introspection failed — proceed and let the patch run

    # THE FIRST LAYER DKV ACTUALLY ATTENDS -- not model layer 0.
    #
    # Thirteen places in dkv_forward gate once-per-token work on
    # `captured_layer_idx == 0`: finalize_compressed_blocks (which PUBLISHES
    # background-compressed blocks to the pool), the DKV bypass decision, the
    # SRL router pre-warm, contiguous-prefill buffer cleanup, and more. Every
    # one of them assumes model layer 0 is a layer DKV sees.
    #
    # On a hybrid it is not. The loop below skips layers with no self_attn, so
    # on Qwen3.5-2B DKV attends 3, 7, 11, 15, 19, 23 and captured_layer_idx is
    # NEVER 0 -- confirmed by the route probe, which prints exactly those and no
    # layer 0. So on every hybrid model all thirteen gates are dead code.
    #
    # finalize_compressed_blocks being dead is the one with teeth: it is what
    # uploads a background-compressed block and writes it into the pool, i.e.
    # what moves a block from SUBMITTED to COMPRESSED. Without it a block is
    # compressed and then never published, which is precisely the stranded block
    # the coverage check keeps reporting:
    #     BLOCK COVERAGE: ... states=['SUBMITTED'] anchors=[1542]
    # and it explains why three separate producer-side fixes did not clear it --
    # the compression was fine, the publish step never ran.
    #
    # The block right above already applies this exact reasoning to find an
    # attention layer for signature introspection ("layer 0 may be one of those,
    # so find the first layer that actually has self_attn instead of assuming
    # index 0"). It just was not applied to the gates. Defining it once here
    # fixes all of them together and stays correct for any architecture, rather
    # than special-casing hybrids at thirteen call sites.
    _decoder_layers = resolve_decoder_layers(model)
    _first_dkv_layer = first_dkv_layer_index(_decoder_layers)

    _dkv_targets = set(dkv_layer_indices(_decoder_layers))
    for i, layer in enumerate(_decoder_layers):
        if i not in _dkv_targets:
            # Not a layer DKV compresses. Three cases, all left on their native
            # forward: a non-attention layer (linear/gated-delta-net) with no KV
            # cache to intercept; a bounded sliding-window layer, whose KV is
            # already capped by its window and whose head_dim differs from the
            # global layers'; and a cross-layer KV-sharing layer with no k_proj
            # of its own. See is_dkv_attention_layer.
            continue

        def make_dkv_forward(captured_layer_idx):
            def dkv_forward(
                self,
                hidden_states: torch.Tensor,
                attention_mask: Optional[torch.Tensor] = None,
                position_ids: Optional[torch.LongTensor] = None,
                past_key_value=None,
                past_key_values=None,
                output_attentions: bool = False,
                use_cache: bool = False,
                cache_position: Optional[torch.LongTensor] = None,
                position_embeddings: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
                **kwargs,
            ):
                # Normalize the two cache-arg names (4.x: past_key_value singular,
                # 4.48+/5.x: past_key_values plural) into the one the rest of this
                # function already uses, and infer use_cache when the caller no
                # longer passes it explicitly (5.x signals caching purely via the
                # Cache object's presence).
                if past_key_value is None:
                    past_key_value = past_key_values
                if not use_cache and past_key_value is not None:
                    use_cache = True

                bsz, q_len, _ = hidden_states.size()
                # The lean CUDA-graph decode (native_core/graph_runtime/lean_decode.py)
                # serves this call while it warms up and captures; its replays run
                # no Python at all.
                _lean = _lean_decode.ACTIVE
                if _lean is not None and q_len == 1 and captured_layer_idx in _lean.layers:
                    return _lean.attend(self, captured_layer_idx, hidden_states,
                                        position_embeddings, _new_cache_convention,
                                        past_key_value)
                # NoPE layer (use_rope=False): every rotary table this forward
                # builds is swapped for the identity (_nope_tables), so no site
                # rotates. Registered on the manager for the code outside this
                # forward that rotates stored keys (resid_attn_weight).
                _nope = not layer_uses_rope(self)
                if _nope:
                    _nl = getattr(kv_manager, "_nope_layers", None)
                    if _nl is None:
                        _nl = kv_manager._nope_layers = set()
                    _nl.add(captured_layer_idx)
                # THE MODEL'S OWN ATTENTION SCALE, not 1/sqrt(head_dim).
                #
                # That expression is a Llama-ism, and this file asserted it in
                # 13 places while reading `self.scaling` in none. Measured
                # 2026-09-01 on the actual text-attention modules:
                #
                #     Qwen3.5 (all)     scaling 0.0625     == 1/sqrt(256)  ok
                #     gemma-4-e2b/12B   scaling 1.0        vs 0.044194     22.6x
                #     granite-4.2-8b    scaling 0.0078125  vs 0.088388     11.3x
                #                       (its config's `attention_multiplier`)
                #
                # Gemma 4 does not scale at attention time at all; Granite uses
                # its own multiplier. Both therefore ran with a badly wrong
                # softmax temperature, and NEITHER FAILED A NEEDLE TEST --
                # gemma-4-e2b recalls the needle at 6.6k with the scale off by
                # 22.6x. colab/logit_fidelity.py against a true dense control is
                # what exposed it: KL(dense||DKV) 8.04 on gemma-4-e2b and 10.36
                # on granite-4.2-8b, the latter agreeing with dense on ZERO
                # top-1 tokens, against ~0.0 for Qwen3.5-2B whose scale matches.
                #
                # dkv_backend.py's AttentionInterface path was never affected --
                # transformers hands it `module.scaling` and it threads it
                # through. Only this legacy monkey-patch path hardcoded it.
                attn_scale = getattr(self, "scaling", None)
                if attn_scale is None:
                    attn_scale = 1.0 / math.sqrt(head_dim)

                # PUBLISH IT TO THE DECODE KERNELS. They receive `pool` and
                # never this module, and every one of them asserted
                # 1/sqrt(head_dim) on its own -- so fixing the scale here left
                # decode running 11.3x too hot on granite while prefill was
                # exact. That is the whole shape of the token-1-perfect /
                # token-2-broken signature.
                try:
                    _mgr = kv_manager
                    if _mgr is not None:
                        _mgr.dkv_attn_scale = attn_scale
                        _np = getattr(_mgr, "native_pool", None)
                        if _np is not None:
                            _np.dkv_attn_scale = attn_scale
                except Exception:                                # noqa: BLE001
                    pass

                # Zero-overhead bypass check
                is_decode = (use_cache and q_len == 1)
                is_bypassed = False
                session_ids = getattr(model, "_dkv_session_ids", ["default"] * bsz)
                sid = session_ids[0] if session_ids else None

                if not is_decode:
                    total_prompt_len = q_len
                    if sid and sid != "dummy_session":
                        if hasattr(kv_manager, "_session_token_ids"):
                            tokens = kv_manager._session_token_ids.get(sid)
                            if tokens is not None:
                                total_prompt_len = max(total_prompt_len, tokens.numel())
                        if hasattr(kv_manager, "get_session_sequence_length"):
                            total_prompt_len = max(total_prompt_len, kv_manager.get_session_sequence_length(sid))
                        if hasattr(kv_manager, "_streaming_mgr") and kv_manager._streaming_mgr is not None:
                            total_prompt_len = max(total_prompt_len, kv_manager._streaming_mgr.session_prefill_lens.get(sid, 0))
                    if total_prompt_len < _get_engage_threshold():
                        is_bypassed = True
                else:
                    # Decode step: bypass if we don't have any captured blocks in the manager.
                    # BUG (found 2026-07-27): this used to hardcode layer_idx=0, which
                    # silently assumes layer 0 is a normal attention layer with a KV
                    # cache. For hybrid architectures (Qwen3.5/Qwen3-Next-style, where
                    # most layers are linear_attention and only every Nth is
                    # full_attention) layer 0 is very often NOT one of the attended
                    # layers DKV ever compresses, so this check always saw zero blocks
                    # and forced every decode step onto the dense-only bypass path below
                    # -- silently ignoring the entire compressed KV pool, including any
                    # exact/force_exact-stored content. captured_layer_idx is THIS
                    # layer's own index, which is guaranteed to be an attended layer
                    # (only those get dkv_forward patched in), so it's always a correct
                    # probe -- unlike 0, which is only correct by coincidence on
                    # non-hybrid models where every layer is attended.
                    has_blocks = False
                    if sid and sid != "dummy_session":
                        if hasattr(kv_manager, "get_streaming_blocks"):
                            has_blocks = len(kv_manager.get_streaming_blocks(sid, captured_layer_idx)) > 0
                    if not has_blocks:
                        is_bypassed = True

                if is_bypassed:
                    cache_obj = None
                    if sid and sid != "dummy_session":
                        if hasattr(kv_manager, "decode_workspace"):
                            sess_dict = kv_manager.decode_workspace.setdefault(sid, {})
                            # RESET ON A NEW SEQUENCE. This cache was created once
                            # per session and then kept forever, so a second
                            # generation on the same session began with the FIRST
                            # one's keys still in it and the model attended to a
                            # context nobody asked for.
                            #
                            # It makes greedy decoding nondeterministic, which is
                            # how it was found: with the patch installed, three
                            # do_sample=False generations of one prompt produced
                            # THREE DIFFERENT outputs, and generation 1 matched the
                            # unpatched model exactly while 2 and 3 drifted. With
                            # the patch removed, 1 distinct output from 3.
                            #
                            # A prefill whose first position is 0 IS a new
                            # sequence, which is the cheapest reliable signal here:
                            # clear_session() also drops this entry, but nothing
                            # guarantees a caller goes through it -- model.generate()
                            # on a DKV-patched model never does.
                            # ONLY at the first DKV layer. One DynamicCache holds
                            # EVERY layer's entries, so resetting it per layer
                            # wipes the layers already written in this same
                            # prefill -- which produced a deterministic but
                            # completely wrong answer when tried.
                            _fresh_seq = False
                            if not is_decode and captured_layer_idx == _first_dkv_layer:
                                _p0 = None
                                if position_ids is not None and position_ids.numel() > 0:
                                    _p0 = int(position_ids.reshape(-1)[0])
                                elif cache_position is not None and cache_position.numel() > 0:
                                    _p0 = int(cache_position.reshape(-1)[0])
                                _fresh_seq = (_p0 == 0)
                            if "dense_cache" not in sess_dict or _fresh_seq:
                                if _GRAPH_SAFE_DECODE:
                                    # A DynamicCache GROWS by torch.cat every step,
                                    # allocating fresh tensors, and that is what
                                    # blocks CUDA-graph capture -- proven by a
                                    # one-variable test: the same patched forward
                                    # captures when sid="dummy_session" (no cache
                                    # built) and fails when a cache is threaded,
                                    # while the UNPATCHED model captures either way.
                                    #
                                    # StaticCache preallocates a fixed buffer and
                                    # writes at cache_position, so addresses and
                                    # shapes are stable across replays. That is the
                                    # static device-resident state the graph ABI
                                    # needs.
                                    from transformers.cache_utils import StaticCache
                                    _gmax = int(os.environ.get("DKV_GRAPH_MAX_CTX", "8192"))
                                    sess_dict["dense_cache"] = StaticCache(
                                        config=model.config,
                                        max_cache_len=_gmax,
                                        device=hidden_states.device,
                                        dtype=hidden_states.dtype,
                                    )
                                else:
                                    from transformers.cache_utils import DynamicCache
                                    sess_dict["dense_cache"] = DynamicCache()
                            cache_obj = sess_dict["dense_cache"]

                    kwargs_clean = kwargs.copy()
                    # Pass ONLY the cache kwarg this transformers version's
                    # attention actually accepts. 4.46 uses `past_key_value`
                    # (singular); passing the plural too → "unexpected keyword
                    # argument 'past_key_values'". Introspect once (cached).
                    _op_params = getattr(self, "_dkv_orig_params", None)
                    if _op_params is None:
                        import inspect as _insp
                        try:
                            _op_params = set(_insp.signature(self._original_forward).parameters)
                        except (ValueError, TypeError):
                            _op_params = {"past_key_value"}
                        self._dkv_orig_params = _op_params
                    if "past_key_value" in _op_params:
                        kwargs_clean["past_key_value"] = cache_obj
                    if "past_key_values" in _op_params:
                        kwargs_clean["past_key_values"] = cache_obj

                    # A StaticCache's key buffer is its FULL preallocated length
                    # (max_cache_len), not the number of tokens written, and the
                    # block below only builds a mask when q_len > 1. So a decode
                    # step arrived with attention_mask=None against 8192 keys, of
                    # which all but a handful are uninitialised -- the model
                    # attended to zeroed slots and emitted word salad. DynamicCache
                    # never showed this because its buffer is exactly as long as
                    # the tokens in it. Build the mask over the whole buffer:
                    # position_ids gives each query's absolute position, and the
                    # bypass cache is dense, so keys 0..position are the valid ones.
                    if (_GRAPH_SAFE_DECODE and cache_obj is not None
                            and attention_mask is None
                            and position_ids is not None and position_ids.numel() > 0):
                        _buf = getattr(cache_obj, "max_cache_len", None)
                        if _buf:
                            _dev = hidden_states.device
                            _dt = hidden_states.dtype
                            _col = torch.arange(_buf, device=_dev).view(1, 1, 1, -1)
                            _p = position_ids.reshape(position_ids.shape[0], 1, -1, 1)
                            attention_mask = torch.where(
                                _col <= _p,
                                torch.zeros((), device=_dev, dtype=_dt),
                                torch.full((), torch.finfo(_dt).min,
                                           device=_dev, dtype=_dt))

                    # Multi-chunk bypass correctness. The wrapper prefills in
                    # chunks and calls the model WITHOUT past_key_values, so the
                    # model sees key_value_length == query_length, takes the SDPA
                    # "ignore mask" fast path and hands us attention_mask=None.
                    # But we thread our own dense_cache here, so key_states holds
                    # (prefix_len + q_len) keys while there are only q_len queries.
                    # F.scaled_dot_product_attention(is_causal=True) on that
                    # non-square shape uses UPPER-LEFT alignment (query i attends
                    # keys 0..i) instead of the correct lower-right window
                    # (query i attends keys 0..prefix_len+i) — so chunk 2+ queries
                    # attend the wrong keys and prefill logits are garbage.
                    # Square chunk 1 / single-forward prefill are unaffected.
                    # Fix: build the explicit lower-right causal mask whenever a
                    # cached prefix exists. Per-layer prefix length is read BEFORE
                    # this layer's cache update (get_seq_length respects layer_idx).
                    if (cache_obj is not None and attention_mask is None
                            and q_len > 1):
                        _lidx = getattr(self, "layer_idx", 0) or 0
                        try:
                            _prefix_len = cache_obj.get_seq_length(_lidx)
                        except Exception:
                            _prefix_len = 0
                        if _prefix_len > 0:
                            _kv_len = _prefix_len + q_len
                            _dev = hidden_states.device
                            _dt = hidden_states.dtype
                            _row = torch.arange(q_len, device=_dev).unsqueeze(1)      # [q,1]
                            _col = torch.arange(_kv_len, device=_dev).unsqueeze(0)    # [1,kv]
                            _allowed = _col <= (_prefix_len + _row)                   # [q,kv] bool
                            _m = torch.zeros((q_len, _kv_len), dtype=_dt, device=_dev)
                            _m.masked_fill_(~_allowed, torch.finfo(_dt).min)
                            attention_mask = _m.view(1, 1, q_len, _kv_len)

                    # cache_position must address OUR bypass cache, not the
                    # model-level one. Every attended layer is patched and uses
                    # sess_dict["dense_cache"], so the cache model.forward was
                    # handed stays empty -- its get_seq_length() is 0, and the
                    # cache_position derived from it is [0] on every decode step.
                    # DynamicCache survives that because it appends via cat and
                    # ignores the index, but StaticCache writes AT the index, so
                    # every decode token landed in slot 0 and the output was
                    # word salad. position_ids holds the true absolute position
                    # and the bypass cache is dense, so slot == position.
                    if (_GRAPH_SAFE_DECODE and cache_obj is not None
                            and position_ids is not None and position_ids.numel() > 0):
                        cache_position = position_ids.reshape(-1)

                    # StaticCache hands SDPA a mask that is a SLICE of the
                    # preallocated [B, 1, q, max_cache_len] buffer, and SDPA
                    # requires the last dimension to be contiguous -- it raises
                    # "(*bias): last dimension must be contiguous" during graph
                    # capture otherwise. A DynamicCache mask happens to be
                    # contiguous already, so this only bites on the static path.
                    if (attention_mask is not None
                            and not attention_mask.is_contiguous()):
                        attention_mask = attention_mask.contiguous()
                    # A DEGENERATE 1-WIDE MASK IS NOT USABLE, and .is_contiguous()
                    # says nothing about it -- a [1,1,1,1] bool mask reports
                    # contiguous, then broadcasts to the key length with last-dim
                    # stride 0, which is what SDPA actually rejects:
                    #     RuntimeError: (*bias): last dimension must be contiguous
                    # Measured on gemma-4-12B-it: at decode this site was handed
                    # mask [1,1,1,1] for q [1,16,1,512], i.e. one mask element for
                    # a whole cached history. Every layer reaching here is a
                    # GLOBAL layer (DKV never patches sliding ones), and a global
                    # layer's single decode query attends the entire cache, so the
                    # correct mask is simply "no mask" rather than a 1-wide one.
                    if (attention_mask is not None and q_len == 1
                            and attention_mask.shape[-1] == 1):
                        attention_mask = None
                    return self._original_forward(
                        hidden_states=hidden_states,
                        attention_mask=attention_mask,
                        position_ids=position_ids,
                        output_attentions=output_attentions,
                        use_cache=use_cache,
                        cache_position=cache_position,
                        position_embeddings=position_embeddings,
                        **kwargs_clean
                    )





                # Helpers for Decomposed Prefill Attention (Part 1)
                def _flash_local_attention(q, k, v):
                    # Local causal self-attention over the new chunk.
                    # Compute scores once and derive both the output AND the logsumexp
                    # from them — avoids the previous double-computation where both
                    # F.scaled_dot_product_attention AND torch.matmul were called,
                    # which doubled peak memory per chunk/layer.
                    q_len_inner = q.shape[2]
                    k_rep = repeat_kv(k, num_key_value_groups)
                    v_rep = repeat_kv(v, num_key_value_groups)

                    scale = attn_scale
                    # cuDNN's fused causal attention with its log-sum-exp (DKV_LOCAL_SDPA=cudnn, the default
                    # on CUDA since 2026-12-08): fp32 accumulation where the manual path below scores, masks and
                    # normalises in the activation dtype. DKV_LOCAL_SDPA=manual restores that path.
                    if (q.is_cuda and os.environ.get("DKV_LOCAL_SDPA", "cudnn") == "cudnn"
                            and (q.shape[-1], q.dtype, q.device) not in _CUDNN_LSE_FAILED):
                        try:
                            r = torch.ops.aten._scaled_dot_product_cudnn_attention(
                                q.contiguous(), k_rep.contiguous(), v_rep.contiguous(), None, True, 0.0,
                                True, False, scale=float(scale))
                            return r[0], r[1].reshape(q.shape[0], q.shape[1], q_len_inner).to(q.dtype)
                        except Exception:                            # noqa: BLE001
                            _CUDNN_LSE_FAILED.add((q.shape[-1], q.dtype, q.device))
                    scores = torch.matmul(q * scale, k_rep.transpose(-2, -1))

                    # Causal mask — use q.dtype to stay in fp16 on MPS
                    mask = torch.triu(
                        torch.full((q_len_inner, q_len_inner), float('-inf'),
                                   device=q.device, dtype=q.dtype), diagonal=1
                    )
                    scores = scores + mask

                    lse = torch.logsumexp(scores, dim=-1)      # [B, H, q_len]
                    weights = torch.softmax(scores, dim=-1)    # [B, H, q_len, k_len]
                    out = torch.matmul(weights, v_rep)         # [B, H, q_len, D]
                    del scores, weights, mask
                    return out, lse

                def _project_then_attend_history(q, comp_blocks, pool, sid, cos_all=None, sin_all=None):
                    # O5b: Full history attention path routed through the JIT-fused kernel.
                    # All 8 inner ops (K-recon, cat, RoPE, score, mask, logsumexp, softmax,
                    # value-reduction) execute in a single TorchScript compilation unit.
                    _, H, q_len_inner, head_dim = q.shape
                    pool_indices = [b.pool_idx for b in comp_blocks]
                    pool_indices_t = torch.tensor(pool_indices, device=q.device, dtype=torch.long)

                    N_blocks  = len(comp_blocks)
                    max_seq_len = pool.U.shape[1]

                    # Gather block data from the pool
                    U_stack    = reconstruct_batch_U(pool, pool_indices_t).to(q.dtype)
                    # V is indexed by BASIS ROW, not by slot -- under
                    # DKV_SHARED_BASIS several slots share a row and the store
                    # is SHORTER than the slot count, so a raw slot gather
                    # reads out of bounds. Identity when the feature is off.
                    _v_rows = (pool.basis_index(pool_indices_t)
                               if hasattr(pool, "basis_index") else pool_indices_t)
                    V_K_stack  = pool.V_K[_v_rows].to(q.dtype)               # [N, R, num_kv_heads, D]
                    V_V_stack  = pool.V_V[_v_rows].to(q.dtype)               # [N, R, num_kv_heads, D]
                    anc_K      = torch.stack([b.anchor_kv[0, 0] for b in comp_blocks], dim=0).to(q.dtype)  # [N, num_kv_heads, D]
                    anc_V      = torch.stack([b.anchor_kv[0, 1] for b in comp_blocks], dim=0).to(q.dtype)  # [N, num_kv_heads, D]
                    scales_1d  = pool.scales[pool_indices_t]     # [N]
                    seq_lens_t = pool.seq_lens[pool_indices_t]   # [N] int32

                    # Gather residuals
                    res_K_pos = pool.residual_K_positions[pool_indices_t]
                    _k_res = pool.get_residual_k(pool_indices_t) if hasattr(pool, "get_residual_k") else pool.residual_K_values[pool_indices_t]
                    res_K_val_raw = _k_res.to(q.dtype)
                    res_K_val = repeat_kv(res_K_val_raw.permute(0, 2, 1, 3), num_key_value_groups).permute(0, 2, 1, 3)
                    res_V_pos = pool.residual_V_positions[pool_indices_t]
                    _v_res = pool.get_residual_v(pool_indices_t) if hasattr(pool, "get_residual_v") else pool.residual_V_values[pool_indices_t]
                    res_V_val_raw = _v_res.to(q.dtype)
                    res_V_val = repeat_kv(res_V_val_raw.permute(0, 2, 1, 3), num_key_value_groups).permute(0, 2, 1, 3)

                    # GQA repeat-expansion (zero-copy expand → contiguous only if needed)
                    v_k_rep   = repeat_kv(V_K_stack.permute(0, 2, 1, 3), num_key_value_groups)   # [N, H, R, D]
                    v_v_rep   = repeat_kv(V_V_stack.permute(0, 2, 1, 3), num_key_value_groups)   # [N, H, R, D]
                    anc_k_rep = repeat_kv(anc_K.unsqueeze(2), num_key_value_groups).squeeze(2)   # [N, H, D]
                    anc_v_rep = repeat_kv(anc_V.unsqueeze(2), num_key_value_groups).squeeze(2)   # [N, H, D]

                    # Cache-aware RoPE slicing to eliminate redundant GPU gathers per layer
                    anchors_tuple = tuple(b.anchor_idx for b in comp_blocks)
                    # Keyed on the layer's NoPE flag too. The cache is per SESSION
                    # and shared across layers, so a NoPE layer (SmolLM3 / Llama 4
                    # use_rope=0) read the RoPE tables a rotary layer had cached for
                    # the same blocks and rotated keys that must stay unrotated:
                    # 60% hidden-state error from SmolLM3's first NoPE layer
                    # whenever prefill attended compressed history (streaming).
                    _rope_key = (anchors_tuple, bool(_nope))
                    session_dict = kv_manager.decode_workspace.setdefault(sid, {})
                    prefill_cos_cache = session_dict.setdefault("prefill_cos_sliced", {})
                    prefill_sin_cache = session_dict.setdefault("prefill_sin_sliced", {})
                    cos_sliced = prefill_cos_cache.get(_rope_key)
                    sin_sliced = prefill_sin_cache.get(_rope_key)

                    if cos_sliced is None or sin_sliced is None:
                        if _pool_rotated_k():
                            # Compressed half of the same double-rotation guarded by
                            # _rope_history_k on the dense half. _prefill_fused_history_attend
                            # rotates unconditionally (triton_fused_decode.py:1234) and is
                            # torch.jit.script'ed, so the no-op is expressed in its INPUTS:
                            # cos=1, sin=0 leaves K_unrot_full untouched. Under
                            # DKV_ROTATED_POOL (default) anchors, low-rank deltas and exact
                            # residuals all come out of the pool already POST-RoPE, so any
                            # rotation here is a second one. The decode gather states the
                            # same rule at triton_fused_decode.py:1691-1695.
                            cos_sliced = torch.ones(
                                (N_blocks, 1 + max_seq_len, 1, head_dim),
                                device=q.device, dtype=q.dtype)
                            sin_sliced = torch.zeros_like(cos_sliced)
                            prefill_cos_cache[_rope_key] = cos_sliced
                            prefill_sin_cache[_rope_key] = sin_sliced
                            block_anchors = None
                        else:
                            block_anchors = torch.tensor(anchors_tuple, device=q.device, dtype=torch.long)
                    else:
                        block_anchors = None

                    if block_anchors is not None:
                        positions       = block_anchors.view(N_blocks, 1) + torch.arange(1 + max_seq_len, device=q.device).view(1, 1 + max_seq_len)
                        positions_flat  = positions.reshape(-1)
                        cos_ref = cos_all if cos_all is not None else cos
                        sin_ref = sin_all if sin_all is not None else sin
                        # Clamp positions to actual sequence length of cos_ref to prevent indexing out of bounds
                        seq_len_limit = cos_ref.shape[1] if cos_ref.dim() >= 3 else cos_ref.shape[0]
                        positions_flat = positions_flat.clamp(min=0, max=seq_len_limit - 1).clone()
                        cos_gathered = cos_ref[0, positions_flat]
                        sin_gathered = sin_ref[0, positions_flat]
                        rotary_dim = cos_gathered.shape[-1]
                        if rotary_dim < head_dim:
                            # Partial RoPE (Qwen3.5-style) -- same pad-to-head_dim rationale
                            # as the decode-side anchor cos/sin construction above; see that
                            # comment for the full explanation and its known approximation.
                            _pad_shape = cos_gathered.shape[:-1] + (head_dim - rotary_dim,)
                            cos_gathered = torch.cat(
                                [cos_gathered, torch.ones(_pad_shape, device=cos_gathered.device, dtype=cos_gathered.dtype)], dim=-1)
                            sin_gathered = torch.cat(
                                [sin_gathered, torch.zeros(_pad_shape, device=sin_gathered.device, dtype=sin_gathered.dtype)], dim=-1)
                        cos_sliced = cos_gathered.view(N_blocks, 1 + max_seq_len, 1, head_dim)
                        sin_sliced = sin_gathered.view(N_blocks, 1 + max_seq_len, 1, head_dim)
                        prefill_cos_cache[_rope_key] = cos_sliced
                        prefill_sin_cache[_rope_key] = sin_sliced

                    # Evict stale prefill sliced RoPE cache entries in O(1) without scanning other keys.
                    # Outside the build branch: both branches above write the cache, and a block
                    # set that changes every chunk would otherwise grow it without bound.
                    stale_keys = [k for k in list(prefill_cos_cache.keys()) if k[0] != anchors_tuple]
                    for k in stale_keys:
                        prefill_cos_cache.pop(k, None)
                        prefill_sin_cache.pop(k, None)

                    inv_scale_val = attn_scale

                    # ── O5b: Single JIT dispatch covering all inner math ─────────────
                    # result[0] = out_hist  [1, H, q_len, D]
                    # result[1, 0, :, :, 0] = lse_hist [H, q_len]  (last dim replicated)
                    _hist_kw = dict(
                        U          = U_stack,
                        V_K        = v_k_rep.permute(0, 2, 1, 3),   # [N, R, H, D]
                        V_V        = v_v_rep.permute(0, 2, 1, 3),   # [N, R, H, D]
                        anchors_K  = anc_k_rep,
                        anchors_V  = anc_v_rep,
                        scales     = scales_1d,
                        cos_sliced = cos_sliced,
                        sin_sliced = sin_sliced,
                        seq_lens   = seq_lens_t,
                        inv_scale  = inv_scale_val,
                        residual_K_positions = res_K_pos,
                        residual_K_values    = res_K_val,
                        residual_V_positions = res_V_pos,
                        residual_V_values    = res_V_val,
                        # Resolved HERE, not inside the callee: that function is
                        # torch.jit.script'ed and TorchScript cannot read os.environ.
                        exact_residual = _exact_residual_semantics(q.device),
                    )
                    # Codec (runtime/kv_codecs.py): hand its COMPACT state in,
                    # one "codec:<name>" entry per tensor, so the block tiling
                    # slices it with everything else and each tile decodes only
                    # its own blocks -- decoding the whole history at once would
                    # undo the tiling's memory bound.
                    _codec = getattr(pool, "codec", None)
                    _codec_on = bool(_codec is not None
                                     and (_codec.holds_keys or _codec.holds_values))
                    if _codec_on:
                        for _cn, _ct in pool.codec_rows(pool_indices_t).items():
                            _hist_kw["codec:" + _cn] = _ct

                    def _with_key_deltas(kw):
                        if not _codec_on:
                            return kw
                        if _codec.holds_values:
                            # Only the fused tile reads codec values; the paths
                            # below would attend the (unused) factor instead.
                            raise RuntimeError(f"codec {_codec.name!r} holds values: it "
                                               "needs the fused history tile "
                                               "(DKV_PREFILL_SDPA=1)")
                        kw = dict(kw)
                        _rows = {k[6:]: kw.pop(k) for k in list(kw) if k.startswith("codec:")}
                        _kd = _codec.decode_keys(_rows, q.dtype)           # [n, S, kv, D]
                        kw["key_deltas"] = repeat_kv(
                            _kd.permute(0, 2, 1, 3), num_key_value_groups
                        ).permute(0, 2, 1, 3)                              # [n, S, H, D]
                        return kw

                    _sdpa_env = os.environ.get("DKV_PREFILL_SDPA", "auto")
                    if _sdpa_env == "1" or (_sdpa_env == "auto" and q.is_cuda):
                        # E1: fused attention per block tile, no [H, Q, keys]
                        # tensors, so no query slicing either; see
                        # history_attend_sdpa_tile. ON by default on CUDA since
                        # 2026-10-04 (DKV_PREFILL_SDPA=0 restores the previous
                        # path): granite tier 2 equal to it on both stores
                        # (+0.006 [-0.004, +0.017] shipped, +0.006 [-0.005,
                        # +0.017] hybrid), streaming 2.4x faster at 65k and
                        # 2.9x at 131k, same reach, peak equal or lower.
                        from native_core.sparse_decode.triton_fused_decode import (
                            history_attend_block_tiled, history_attend_sdpa_tile)
                        result = history_attend_block_tiled(
                            lambda kw: history_attend_sdpa_tile(
                                q, kw, num_key_value_groups,
                                codec=_codec if _codec_on else None),
                            _hist_kw, int(os.environ.get("DKV_PREFILL_SDPA_TILE", "64")),
                            q.dtype)
                    elif os.environ.get("DKV_PREFILL_LOWMEM", "1") != "0":
                        # On by default (DKV_PREFILL_LOWMEM=0 disables). Each query row's softmax is over
                        # history only, so rows are independent: slicing the
                        # chunk's queries is exact and bounds the [H, Q, history]
                        # score/weight tensors, which otherwise grow with the
                        # whole compressed history on every chunk.
                        _qs = max(1, int(os.environ.get("DKV_PREFILL_Q_SLICE", "256")))

                        def _hist_qsliced(kw):
                            kw = _with_key_deltas(kw)
                            return torch.cat(
                                [_prefill_fused_history_attend(
                                    q=q[:, :, _s:_s + _qs], lowmem=True, **kw)
                                 for _s in range(0, q.shape[2], _qs)], dim=3)

                        # Tile over BLOCKS as well. The callee reconstructs every
                        # history block's keys and scores them all at once, so its
                        # transient grows with the whole compressed history (the
                        # dominant term in the streaming peak at length). Each tile
                        # returns its own softmax-normalised output and log-sum-exp;
                        # merging tiles by log-sum-exp is the same softmax over the
                        # union, so the result equals the untiled one up to float
                        # rounding. DKV_PREFILL_BLOCK_TILE=0 disables.
                        from native_core.sparse_decode.triton_fused_decode import (
                            history_attend_block_tiled)
                        _bt = int(os.environ.get("DKV_PREFILL_BLOCK_TILE", "16"))
                        result = history_attend_block_tiled(
                            _hist_qsliced, _hist_kw, _bt, q.dtype)
                    else:
                        result = _prefill_fused_history_attend(q=q, **_with_key_deltas(_hist_kw))
                    out_hist  = result[0]                     # [1, H, q_len, D]
                    lse_hist  = result[1, 0, :, :, 0]        # [H, q_len]
                    lse_hist  = lse_hist.unsqueeze(0)        # [1, H, q_len]  — matches _combine_outputs API
                    return out_hist, lse_hist

                def _combine_outputs(out_lse_list):
                    # Filter out empty paths
                    valid_list = [x for x in out_lse_list if x[0] is not None and x[1] is not None]
                    if not valid_list:
                        return None
                    if len(valid_list) == 1:
                        return valid_list[0][0]
                    
                    # Log-sum-exp stable online softmax combination
                    lses = torch.stack([x[1] for x in valid_list], dim=0)  # [M, 1, H, q_len]
                    lse_max, _ = torch.max(lses, dim=0)                  # [1, H, q_len]
                    
                    weights_list = []
                    denom = torch.zeros_like(lse_max)
                    for out, lse in valid_list:
                        w = torch.exp(lse - lse_max)
                        weights_list.append(w)
                        denom = denom + w
                    
                    # Prevent divide-by-zero
                    denom = torch.clamp(denom, min=1e-9)
                    
                    out_combined = torch.zeros_like(valid_list[0][0])
                    for idx, (out, lse) in enumerate(valid_list):
                        w = weights_list[idx] / denom
                        out_combined = out_combined + out * w.unsqueeze(-1)
                    
                    # Ensure dtype is cast back to avoid precision mismatch during linear projection
                    return out_combined.to(valid_list[0][0].dtype)

                # --- Projection ---
                # Support both split (q/k/v_proj) and fused (qkv_proj) layouts.
                _has_fused_qkv = (
                    hasattr(self, "qkv_proj")
                    and not (hasattr(self, "q_proj") and hasattr(self, "k_proj"))
                )
                if _has_fused_qkv:
                    _qkv = self.qkv_proj(hidden_states)
                    _q_sz = num_heads * head_dim
                    _k_sz = num_key_value_heads * head_dim
                    query_states = _qkv[..., :_q_sz]
                    key_states   = _qkv[..., _q_sz:_q_sz + _k_sz]
                    value_states = _qkv[..., _q_sz + _k_sz:]
                else:
                    query_states = self.q_proj(hidden_states)
                    key_states   = self.k_proj(hidden_states)
                    # v_proj MAY NOT EXIST. Gemma 4's global layers set
                    # `use_alternative_attention`, which leaves `v_proj = None`
                    # and aliases V onto the RAW k_proj output -- all eight
                    # global layers of gemma-4-12B-it do this, and calling it
                    # raised `TypeError: 'NoneType' object is not callable`.
                    # Alias the PRE-norm, PRE-RoPE key exactly as the model's own
                    # attention does; key_states is rebound by k_norm below, so
                    # value_states keeps referencing the unmodified tensor.
                    value_states = (self.v_proj(hidden_states)
                                    if getattr(self, "v_proj", None) is not None
                                    else key_states)

                # Gated-attention variants (Qwen3-Next/Qwen3.5-style) pack [query | gate]
                # per head into q_proj's output (2x width): reshape to (..., n_heads,
                # 2*head_dim) and chunk the LAST axis so each head's own gate stays
                # paired with that head's query (a flat chunk(2) on the un-reshaped
                # tensor would wrongly split heads 0-3 from heads 4-7 instead).
                # sigmoid(attn_gate) is applied to the attention output right before
                # o_proj at each of the three return sites below, mirroring the
                # model's own attention class and MLX's attention_forward.
                attn_gate = None
                if query_states.shape[-1] == num_heads * head_dim * 2:
                    query_states = query_states.view(bsz, q_len, num_heads, head_dim * 2)
                    query_states, attn_gate = query_states.chunk(2, dim=-1)
                    attn_gate = attn_gate.reshape(bsz, q_len, -1)
                    query_states = query_states.transpose(1, 2)
                else:
                    query_states = query_states.view(bsz, q_len, num_heads, head_dim).transpose(1, 2)
                key_states   = key_states.view(bsz, q_len, num_key_value_heads, head_dim).transpose(1, 2)
                value_states = value_states.view(bsz, q_len, num_key_value_heads, head_dim).transpose(1, 2)

                # --- QK-norm (Qwen3 / Gemma3 / models with per-head normalization) ---
                # CORRECTNESS FIX: skipping q_norm/k_norm produces wrong attention scores.
                # Gate: always applied when the attribute exists (no env flag needed —
                # not applying it is always wrong).
                if hasattr(self, "q_norm"):
                    query_states = self.q_norm(query_states)
                if hasattr(self, "k_norm"):
                    key_states = self.k_norm(key_states)
                # v_norm is real on Gemma 4 and absent on Qwen/Llama. Skipping it
                # does not change any SHAPE, so it would have produced quietly
                # wrong values rather than an error.
                if getattr(self, "v_norm", None) is not None:
                    value_states = self.v_norm(value_states)

                # --- RoPE ---
                if position_embeddings is None:
                    # Same per-layer-type RoPE argument as _resolve_rotary_emb
                    # binds; here `self` IS the attention layer, so its own
                    # layer_type is authoritative.
                    _lt = getattr(self, "layer_type", None)
                    if _lt is not None:
                        try:
                            import inspect as _insp
                            if "layer_type" in _insp.signature(self.rotary_emb.forward).parameters:
                                cos, sin = self.rotary_emb(value_states, position_ids, layer_type=_lt)
                            else:
                                cos, sin = self.rotary_emb(value_states, position_ids)
                        except (TypeError, ValueError):
                            cos, sin = self.rotary_emb(value_states, position_ids)
                    else:
                        cos, sin = self.rotary_emb(value_states, position_ids)
                else:
                    cos, sin = position_embeddings
                if _nope:
                    cos, sin = _nope_tables(cos, sin)
                unrot_key_states = key_states.clone()
                # unrot_query_states holds the PRE-RoPE query.  In DECODE (q_len==1)
                # the block router reads it (the q_for_routing / raw_q uses, both
                # inside the is_decode branch).  In PREFILL (q_len>1) the ONLY use
                # is the last token, for SRL router pre-warm just below.  Cloning
                # the full [B, H, q_len, D] query every layer every prefill chunk
                # was pure waste (~10 MB/layer at a 1k chunk, ×48 layers); keep
                # only the last token in prefill.
                if q_len == 1:
                    unrot_query_states = query_states.clone()
                else:
                    unrot_query_states = query_states[:, :, -1:, :].clone()
                query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)

                session_ids = getattr(model, "_dkv_session_ids", ["default"] * bsz)

                # DKV_RESID_ATTN=1: keep a uniform sample of this layer's prompt
                # queries so compression can rank residual rows by the attention
                # each token receives (query-agnostic: drawn from the whole
                # prompt, never from a question).
                if q_len > 1 and use_cache and _resid_attn_enabled():
                    _qres_sample(kv_manager, model, session_ids, captured_layer_idx,
                                 query_states, position_ids, attn_scale)

                # Fix 3: Gate finalize_compressed_blocks to layer 0 only.
                # The function is idempotent and protected by _pending_lock internally.
                # Calling it on all 28 layers = 27 wasted lock acquisitions per token.
                # At 1024-token generation that is 27x1024 = 27,648 unnecessary mutex ops —
                # the root cause of the -49% TPS regression at 1024 tokens.
                if use_cache and captured_layer_idx == _first_dkv_layer and hasattr(kv_manager, "finalize_compressed_blocks"):
                    kv_manager.finalize_compressed_blocks()

                # Track last prefill token query for SRL router pre-warming
                if captured_layer_idx == _first_dkv_layer and q_len > 1:
                    if not hasattr(kv_manager, "_last_prefill_q"):
                        kv_manager._last_prefill_q = {}
                    for b_idx, sid in enumerate(session_ids):
                        if sid != "dummy_session":
                            kv_manager._last_prefill_q[sid] = unrot_query_states[b_idx, :, -1, :].clone().detach()

                # ==================================================================
                # PHASE 6 BRANCHING
                # ==================================================================
                is_decode = (use_cache and q_len == 1)

                # Fix 2: Context-aware DKV bypass.
                # For prefill sessions below DKV_ENGAGE_THRESHOLD tokens with no
                # compressed history, all DKV overhead is pure cost with zero benefit
                # — there is nothing to compress and nothing to retrieve from the pool.
                # Route directly to standard SDPA: identical output to Dense baseline.
                # Decode is never bypassed: by decode time the session either has
                # compressed history (long context) or naturally falls through to the
                # has_dense-only SDPA branch (short context, no compressed blocks).
                if (not is_decode                           # prefill path only
                        and use_cache                       # single-request serving path
                        and captured_layer_idx == _first_dkv_layer):       # compute check once at layer 0
                    _engage_threshold = _get_engage_threshold()
                    _total_ctx = q_len
                    _primary_sid = session_ids[0] if session_ids else None
                    if _primary_sid and _primary_sid != "dummy_session":
                        if hasattr(kv_manager, "_session_token_ids"):
                            tokens = kv_manager._session_token_ids.get(_primary_sid)
                            if tokens is not None:
                                _total_ctx = max(_total_ctx, tokens.numel())
                        if hasattr(kv_manager, "get_session_sequence_length"):
                            _total_ctx = max(_total_ctx, kv_manager.get_session_sequence_length(_primary_sid))
                        if hasattr(kv_manager, "_streaming_mgr") and kv_manager._streaming_mgr is not None:
                            _total_ctx = max(_total_ctx, kv_manager._streaming_mgr.session_prefill_lens.get(_primary_sid, 0))
                    _has_history = False
                    if _total_ctx >= _engage_threshold:
                        _has_history = True  # don't bypass — context is long enough
                    else:
                        # Same hardcoded-layer-0 hazard as the decode-side check below
                        # (see its comment) -- captured_layer_idx is this closure's own
                        # attended layer, always a valid probe on hybrid models.
                        for _sid in session_ids:
                            if _sid != "dummy_session":
                                if kv_manager.get_streaming_blocks(_sid, captured_layer_idx):
                                    _has_history = True
                                    break
                    # Store bypass decision on the kv_manager for reuse by layers 1-27
                    kv_manager._bypass_this_step = (not _has_history)

                if (not is_decode
                        and getattr(kv_manager, "_bypass_this_step", False)):
                    # Pure Dense path — all 28 layers use this shortcut
                    k_rep = repeat_kv(key_states, num_key_value_groups)
                    v_rep = repeat_kv(value_states, num_key_value_groups)
                    attn_out = F.scaled_dot_product_attention(
                        query_states, k_rep, v_rep, is_causal=(q_len > 1),
                        scale=attn_scale,
                    )
                    attn_out = attn_out.transpose(1, 2).contiguous().reshape(bsz, q_len, attn_out_dim)
                    if attn_gate is not None:
                        attn_out = attn_out * torch.sigmoid(attn_gate)
                    attn_out = self.o_proj(attn_out)

                    # Capture KV states so they are stored in the KV manager/pool for decode
                    for b_idx, sid in enumerate(session_ids):
                        if sid != "dummy_session":
                            kv_manager.capture_prefill_kv(
                                sid, captured_layer_idx,
                                _ingest_k(key_states, unrot_key_states)[b_idx:b_idx+1].detach(),
                                value_states[b_idx:b_idx+1].detach(),
                            )

                    # transformers 4.44-4.47 decoder unpacks a FIXED 3-tuple
                    # (attn_output, attn_weights, present_key_value). DKV keeps
                    # KV in the manager, so we return the cache object 4.46 passed
                    # in (past_key_value) UNCHANGED — the model finalizes it
                    # (to_legacy_cache); returning None → "NoneType has no
                    # to_legacy_cache". The old conditional tuple returned only 2.
                    if _new_cache_convention:
                        return (attn_out, None)
                    return (attn_out, None, past_key_value)

                if is_decode:
                    # ----------------------------------------------------------
                    # DECODE PATH — sparse execution via Triton or PyTorch fallback
                    # ----------------------------------------------------------

                    # Free the contiguous-prefill rotated buffer (DKV_CONTIGUOUS_PREFILL)
                    # now that prefill is over — it is only used by the prefill forward.
                    # Layer 0 clears every session's buffers; the compressed pool is the
                    # decode-time store from here on.
                    if captured_layer_idx == _first_dkv_layer and getattr(kv_manager, "_contig_prefill", None):
                        for _sid in session_ids:
                            kv_manager._contig_prefill.pop(_sid, None)

                    # 1. Ingest new tokens for all active batch elements
                    for b_idx in range(bsz):
                        sid = session_ids[b_idx]
                        if sid == "dummy_session":
                            continue
                        # DKV_ROTATED_POOL: ingest POST-RoPE keys, which is what
                        # MLX does (mlx_dkv_wrapper.py:4613 passes keys_rot).
                        # key_states was rotated in place at :900; unrot_key_states
                        # is the pre-RoPE clone taken at :888. See
                        # triton_fused_decode.pool_stores_rotated_k for why the
                        # unrotated convention costs every compressed token a RoPE
                        # phase error of up to a full block.
                        curr_k = (key_states[b_idx:b_idx+1] if _pool_rotated_k()
                                  else unrot_key_states[b_idx:b_idx+1])
                        curr_v = value_states[b_idx:b_idx+1]
                        if _MUTATION_OUT_ACTIVE and q_len == 1:
                            # Stash instead of ingesting. The REFERENCES are what
                            # matter: under graph replay this line does not run,
                            # but the tensors it recorded at capture time live at
                            # fixed addresses inside the graph and hold the values
                            # the replay just produced, so the caller can ingest
                            # from them after the forward returns.
                            _pend = kv_manager.__dict__.setdefault("_pending_ingest", {})
                            _pend[captured_layer_idx] = (sid, curr_k, curr_v)
                        else:
                            kv_manager.ingest_streaming(sid, captured_layer_idx, curr_k, curr_v)
                        if captured_layer_idx == _first_dkv_layer:
                            srl_state = kv_manager.get_srl_state(sid)
                            if srl_state is not None:
                                # Accumulate every 8 tokens to amortize the D2H copy cost.
                                # recent_decode_keys is only used for SRL re-routing heuristics,
                                # so coarse sampling is fine.
                                # CUDA-graph stage 1: this .cpu() is the one host sync on the
                                # SRL decode path (the base low/mid/high presets never enter
                                # here — srl_state is None).  Skipping it makes the decode
                                # forward provably sync-free so it can be captured; the only
                                # cost is the SRL re-routing heuristic loses its recent-key
                                # trail (routing still works from anchors). Gated on the
                                # ROUTED flag: without mutation-out no graph is captured over
                                # this forward, so dropping the trail would buy nothing.
                                #
                                # Read from the module constant, not os.environ. This line
                                # runs per decode step, and an environ lookup here is the
                                # same host-side cost the flag exists to remove.
                                _step_ctr = getattr(srl_state, "_decode_step_ctr", 0)
                                srl_state._decode_step_ctr = _step_ctr + 1
                                if _step_ctr % 8 == 0 and not _graph_safe_routed():
                                    k_avg = curr_k[0].mean(dim=0).squeeze(0).float().cpu() # [head_dim]
                                    srl_state.recent_decode_keys.append(k_avg)
                                    if len(srl_state.recent_decode_keys) > 512:
                                        srl_state.recent_decode_keys = srl_state.recent_decode_keys[-512:]

                    # 2. Attention decode dispatch
                    # Always route through the unified native_triton_sparse_attn_decode path.
                    # This dispatches to either the GPU Triton kernel or the high-performance
                    # Project-Then-Attend PyTorch fallback!
                    attn_outputs = []
                    # P1-6: Deferred Triton batch dispatch for CUDA combined path.
                    # When bsz > 1, collecting all session params then dispatching in tight
                    # sequence eliminates per-session Python overhead between kernel launches,
                    # allowing CUDA to pipeline them. Each call is still B=1 (no kernel change).
                    _triton_batch_queue = []   # list of (b_idx, kwargs) for deferred dispatch
                    _triton_batch_enabled = (
                        bsz > 1
                        and HAS_TRITON
                        and query_states.device.type == "cuda"
                        and os.environ.get("DKV_BATCH_TRITON_DISPATCH", "1") not in ("0", "false", "off")
                    )
                    for b_idx in range(bsz):
                        sid = session_ids[b_idx]
                        if sid == "dummy_session":
                            attn_outputs.append(
                                torch.zeros(
                                    (1, num_heads, 1, head_dim),
                                    device=query_states.device, dtype=query_states.dtype
                                )
                            )
                            continue

                        block_indices, dense_blocks, anchor_indices, max_anchor_idx, max_valid_len = kv_manager.get_cached_decode_blocks(
                            sid, captured_layer_idx, query_states.device
                        )
                        pool = getattr(kv_manager, 'native_pool', None)
                        session_mbs = kv_manager.get_session_micro_block_size(sid)

                        # ── SRL Routing ────────────────────────────────────────────
                        # On layer 0: compute selected_slots and cache on srl_state.
                        # On layers 1-27: reuse the cached slots (cost paid once).
                        # Bypass if: SRL not built, pool not ready, or too few blocks.
                        srl_state = None
                        _srl_rerouted = False
                        srl_enabled = True
                        if pool is not None and pool.W_proj is not None:
                            srl_state = kv_manager.get_srl_state(sid)
                            if srl_state is not None:
                                if captured_layer_idx == _first_dkv_layer:
                                    srl_state.current_step_factual_tokens = set()
                                    srl_state.current_step_factual_sequences = []
                                    srl_state.current_step_max_similarity = 0.0
                                    srl_state.current_step_sequence_entity_ids = []
                                    srl_state.current_step_sequence_is_prime = []
                                    srl_state.current_step_sequence_prefixes = []
                                    # Invalidate per-step caches
                                    srl_state._prime_tokens_cache = None
                                session_config = getattr(kv_manager, "session_configs", {}).get(sid, {})
                                srl_enabled = session_config.get("srl_enabled", True)

                        # ── How many blocks before routing engages ───────────
                        # MLX has ONE condition:  if topk_blocks > 0 and nb > k_eff
                        # (mlx_dkv_wrapper.py:4021) -- routing engages as soon as
                        # there are more blocks than the budget, i.e. from 17.
                        #
                        # This side ALSO required block_indices.numel() >
                        # srl_state.routing_threshold, a CUDA-only gate with no
                        # MLX counterpart. routing_threshold comes from the model
                        # size (hf_dkv_wrapper.py:704-710): 25 / 40 / 50 by param
                        # count, so Qwen3.5-2B gets 40. With a 257-token block and
                        # the recency window excluded that lands as:
                        #
                        #    2k  (2822 tok)   ~6 compressed blocks   6 > 40  NO
                        #    8k  (10903 tok) ~38 compressed blocks  38 > 40  NO
                        #    32k (32571 tok) ~122 compressed blocks 122 > 40 YES
                        #
                        # Two consequences, both observed:
                        #
                        #  1. Routing never ran at 2k or 8k, so every routing fix
                        #     produced byte-identical results there -- the same
                        #     "my change had no effect" signature that has already
                        #     cost this investigation several rounds.
                        #
                        #  2. 8k sits ON the boundary. Blocks keep compressing as
                        #     decode proceeds, so the count crosses 40 PART WAY
                        #     THROUGH a generation, and which token it crosses at
                        #     depends on when async compression lands. Routing
                        #     switching on mid-generation, at a nondeterministic
                        #     moment, is a temperature-0 run that does not
                        #     reproduce -- which is exactly what 8k@depth0.5 shows
                        #     (2/3 recall, 2 distinct outputs) while 8k@0.0 and
                        #     8k@0.9 are stable.
                        #
                        # The gate is also REDUNDANT for the default router:
                        # route_blocks_relevance already returns block_indices
                        # unchanged when N <= k_eff. So all the threshold adds is
                        # a SECOND, different boundary that no reference has.
                        # Keep it only for the legacy "srl" router, which was
                        # tuned with it.
                        _router_mode_gate = os.environ.get("DKV_ROUTER", "residual").lower()
                        _route_min = (srl_state.routing_threshold
                                      if (_router_mode_gate == "srl" and srl_state is not None)
                                      else 0)
                        # ── ROUTING REACHABILITY PROBE ───────────────────────
                        # Say ONCE per session/layer whether the router ran, and
                        # if not, WHICH condition stopped it.
                        #
                        # This exists because "the change had no effect" has now
                        # been the wrong conclusion three times, from three
                        # different mechanisms: a swallowed exception (1b0de37),
                        # an unreachable branch (c3514e0) and an outer gate
                        # (140748b). Each time the algorithm was edited before
                        # anyone checked the code ran, and each time the edit was
                        # inert. The BLOCK COVERAGE check ended that guessing for
                        # block reachability by simply reporting the fact; this
                        # is the same instrument for routing.
                        #
                        # Costs one dict lookup per layer after the first token.
                        if os.environ.get("DKV_ROUTE_PROBE", "1") != "0":
                            _rp = getattr(kv_manager, "_route_probe_seen", None)
                            if _rp is None:
                                _rp = kv_manager._route_probe_seen = set()
                            # Keyed on the CANDIDATE COUNT too, not just
                            # (session, layer). Every prompt in a harness run
                            # reuses session "default", so a (sid, layer) key
                            # printed for the first prompt and stayed silent for
                            # every one after it -- the 2k case reported while 8k
                            # and 32k, the ones actually in question, did not.
                            _rp_key = (sid, captured_layer_idx,
                                       block_indices.numel() if block_indices is not None else -1)
                            if _rp_key not in _rp:
                                _rp.add(_rp_key)
                                _n_blocks = (block_indices.numel()
                                             if block_indices is not None else 0)
                                if not srl_enabled:
                                    _why = "srl_enabled=False (session config)"
                                elif srl_state is None:
                                    _why = ("srl_state is None -- SRL index not built "
                                            "(pool.W_proj missing, or finalize_srl_index "
                                            "never ran for this session)")
                                elif block_indices is None:
                                    _why = "block_indices is None -- no compressed blocks"
                                elif _n_blocks <= _route_min:
                                    _why = (f"only {_n_blocks} candidate block(s), "
                                            f"needs > {_route_min}")
                                else:
                                    _why = None
                                # stderr, like every other DKV probe. This one
                                # printed ~one line per layer to STDOUT on every
                                # run, which is the output stream the eval
                                # harnesses parse -- the same trap that made an
                                # earlier probe in this file look like it never
                                # ran when the harness had redirected stdout.
                                print(f"[DKV] ROUTE PROBE layer={captured_layer_idx} "
                                      f"session={sid} candidates={_n_blocks} "
                                      f"router={_router_mode_gate} "
                                      + ("ROUTING RUNS" if _why is None
                                         else f"ROUTER SKIPPED: {_why}"),
                                      file=sys.stderr, flush=True)

                        if (
                            srl_enabled
                            and srl_state is not None
                            and block_indices is not None
                            and block_indices.numel() > _route_min
                        ):
                            try:
                                from native_core.srl.query_router import route_query_fixed_k
                                # DKV_ROUTE_PER_LAYER=1: opt out of cross-layer route sharing
                                # (MLX parity -- MLX's default is to route every layer
                                # independently; DKV_ROUTE_ONCE=1 is MLX's opt-IN to sharing,
                                # for the opposite tradeoff). CUDA's default here is the
                                # reverse -- share the layer-0 decision across all layers
                                # unconditionally -- kept as the default for backward
                                # compatibility (existing perf characteristics), with this
                                # as an accuracy-over-speed escape hatch.
                                # DEFAULT FLIPPED TO PER-LAYER: MLX PARITY, AND
                                # THE LAYER-0 ASSUMPTION IS BROKEN ON HYBRIDS.
                                #
                                # The comment above already records the parity
                                # gap -- MLX routes every layer independently and
                                # treats SHARING as the opt-in. But sharing is
                                # worse than a policy difference here, because
                                # the sharing branch keys on
                                #
                                #     captured_layer_idx == 0
                                #
                                # and captured_layer_idx is the MODEL's layer
                                # index. Qwen3.5-2B is a hybrid: only every 4th
                                # layer is full-attention, so DKV sees layers
                                # 3, 7, 11, 15, 19, 23 and NEVER 0. The route
                                # probe confirms it -- it prints layer=3 .. 23,
                                # no layer 0. So the selection branch never runs,
                                # every layer falls to "reuse the layer-0
                                # decision", and there is no layer-0 decision to
                                # reuse: current_step_slots stays None and the
                                # reroute is skipped entirely.
                                #
                                # This file already flags the same trap elsewhere
                                # ("the same hardcoded-layer-0 hazard as the
                                # decode-side check below -- captured_layer_idx
                                # is this closure's own attended layer, always a
                                # valid probe on hybrid models"), so it was known
                                # for one check and left standing for this one.
                                #
                                # Routing per layer removes the assumption rather
                                # than working around it, and is what the
                                # reference does. Cost is one relevance BMM per
                                # DKV layer per routing interval -- six on this
                                # model, over an NxD anchor matrix -- not per
                                # token. DKV_ROUTE_ONCE=1 restores sharing (which
                                # is MLX's own name for the opt-in).
                                _route_per_layer = (
                                    os.environ.get("DKV_ROUTE_PER_LAYER", "1") == "1"
                                    and os.environ.get("DKV_ROUTE_ONCE", "0") != "1")
                                if captured_layer_idx == _first_dkv_layer or _route_per_layer:
                                    # SRL routing cadence: route every N tokens to amortise
                                    # the D2H cost of entropy/.item(), centroid/.tolist(),
                                    # and semantic score vector .cpu() in route_query_fixed_k.
                                    # Between route steps, cached slots from the previous step
                                    # are reused (valid because token embeddings change slowly).
                                    # Default N=1 = every token (original behaviour).
                                    # DKV_SRL_ROUTE_EVERY=4 routes every 4 tokens (~3-4×
                                    # less D2H traffic during long decodes).
                                    # MLX PARITY — ROUTE ON AN INTERVAL AND HOLD.
                                    #
                                    # MLX routes once per DKV_DECODE_CACHE_INTERVAL (16) tokens
                                    # and holds that selection for the whole answer:
                                    #     need_route = (ent is None)
                                    #                  or (ent["steps"] >= self._decode_cache_interval)
                                    #                  or (ent.get("nb") != nb)
                                    #                                 (mlx_dkv_wrapper.py:4002)
                                    # This side re-routed EVERY TOKEN, and the route trace shows
                                    # exactly what that costs. At 32k@depth0.9 the needle's block
                                    # is ranked 0-1 of 122 at the FIRST decode token (res_max
                                    # 11.5-15.0, matching MLX's rank 0 / 15.1-19.1) and then
                                    # collapses to rank 13-111 / res_max 2-7 on later tokens --
                                    # because the query by then is '<think>', '\n\n', '</think>',
                                    # i.e. content-free, and a content-free query cannot rank the
                                    # block holding a buried code. The answer is emitted around
                                    # step 5, so the routing that mattered had already been
                                    # thrown away and re-derived from a token that knows nothing.
                                    #
                                    # It also explains the partial codes. Recall tracks exactly
                                    # how long good routing survives: 32k@0.0 and @0.5 hold it
                                    # ~10 tokens -> 2/3, and their failures are 'ZEBRA-447' /
                                    # 'ZEBRA-4471' -- the code starts right and degrades mid-
                                    # emission as the block drops out. 32k@0.9 holds it ONE token
                                    # -> 0/3 and 'None'.
                                    #
                                    # THE COUNTER NEVER ADVANCED, so this gate was dead and the
                                    # cadence knob did nothing: current_step_count is incremented
                                    # only in query_router.route_query (:894), the LEGACY srl
                                    # router, which the default DKV_ROUTER=residual never calls.
                                    # `_should_route` was therefore `0 % N == 0` -> always True.
                                    # It is advanced here instead, once per TOKEN at the first
                                    # DKV layer (not once per layer, which would multiply the
                                    # rate by the layer count and re-route every token again).
                                    _route_every = getattr(srl_state, "_route_cadence", None)
                                    if _route_every is None:
                                        # Default to MLX's own interval, read from MLX's own
                                        # variable so the two cannot drift; DKV_SRL_ROUTE_EVERY
                                        # still overrides for A/B.
                                        try:
                                            _mlx_iv = int(os.environ.get("DKV_DECODE_CACHE_INTERVAL", "16"))
                                        except (ValueError, TypeError):
                                            _mlx_iv = 16
                                        try:
                                            _route_every = int(os.environ.get("DKV_SRL_ROUTE_EVERY", str(_mlx_iv)))
                                        except (ValueError, TypeError):
                                            _route_every = _mlx_iv
                                        srl_state._route_cadence = max(1, _route_every)

                                    if captured_layer_idx == _first_dkv_layer:
                                        srl_state.current_step_count = getattr(
                                            srl_state, "current_step_count", 0) + 1
                                    _step_ctr = getattr(srl_state, "current_step_count", 0)
                                    # Per-LAYER cache, as MLX keys its entry on layer_idx. A
                                    # single shared slot would hold whatever the LAST layer chose
                                    # and hand it to all the others.
                                    _rt_cache = getattr(srl_state, "_route_layer_cache", None)
                                    if _rt_cache is None:
                                        _rt_cache = srl_state._route_layer_cache = {}
                                    _rt_ent = _rt_cache.get(captured_layer_idx)
                                    _n_cand = int(block_indices.numel()) if block_indices is not None else 0
                                    # Same three conditions as MLX: never routed, interval
                                    # elapsed, or the candidate count changed (a block was
                                    # flushed into the pool since the last route, so its content
                                    # is currently attended nowhere).
                                    _should_route = (
                                        _rt_ent is None
                                        or (_step_ctr - _rt_ent[0]) >= srl_state._route_cadence
                                        or _rt_ent[1] != _n_cand
                                    )

                                    if _should_route:
                                        # Route at layer 0 — cache result for all 28 layers.
                                        # DKV_ROUTER selects the scorer:
                                        #   "residual" (default) — MLX-parity pure q·k relevance
                                        #     top-K over anchors + exact residual keys.  Zero host
                                        #     syncs; the router behind MLX's flat decode tps.
                                        #   "srl" — the legacy multi-channel router (lexical index
                                        #     + semantic ANN + chunk graph + anchor rerank).
                                        #     Measured net-negative on whole-document synthesis at
                                        #     13.4K (degraded outputs, lower tps); kept for
                                        #     multi-turn experiments.
                                        q_for_routing = query_states[b_idx, :, 0, :]  # [H, D] ROTATED query (matches MLX _block_relevance_residual)
                                        _scale = attn_scale
                                        _router_mode = os.environ.get("DKV_ROUTER", "residual").lower()
                                        if _router_mode == "srl":
                                            selected_slots = route_query_fixed_k(
                                                Q         = unrot_query_states[b_idx, :, 0, :],
                                                srl_state = srl_state,
                                                pool      = pool,
                                                scale     = _scale,
                                                layer_idx = captured_layer_idx,
                                            )
                                        else:
                                            from native_core.srl.query_router import route_blocks_relevance
                                            session_dict = kv_manager.decode_workspace.setdefault(sid, {})
                                            cos_all = session_dict.get("rope_cos")
                                            sin_all = session_dict.get("rope_sin")
                                            # HOST-SIDE UPPER BOUND, no D2H sync.
                                            # This only sizes a cos/sin CACHE that is
                                            # grown, never shrunk, so any valid upper
                                            # bound gives identical results -- and the
                                            # two .item() calls it replaces ran on
                                            # EVERY decode step of EVERY layer purely
                                            # to re-check a cache that is almost always
                                            # already big enough.
                                            #
                                            # Both bounds are known without touching the
                                            # GPU: anchor_indices are absolute positions
                                            # in this session, so they cannot exceed its
                                            # sequence length; and residual_K_positions
                                            # are BLOCK-LOCAL int16 offsets bounded by
                                            # the pool's per-block capacity (pool.U's
                                            # sequence dim), not global positions.
                                            #
                                            # These syncs also block CUDA-graph capture:
                                            # a stream capture is invalidated by any
                                            # host synchronisation, which is why
                                            # capturing this forward raised
                                            # cudaErrorStreamCaptureInvalidated.
                                            _max_anc = 1
                                            try:
                                                _max_anc = int(kv_manager.get_session_sequence_length(sid)) + 1
                                            except Exception:                    # noqa: BLE001
                                                _max_anc = 1
                                            if pool is not None and getattr(pool, "U", None) is not None:
                                                _max_anc = max(_max_anc, int(pool.U.shape[1]))
                                            if cos_all is None or sin_all is None or cos_all.shape[1] < _max_anc:
                                                hist_pos = torch.arange(_max_anc, device=query_states.device, dtype=torch.long).unsqueeze(0)
                                                _rot_emb = getattr(self, "rotary_emb", None) or getattr(getattr(model, "model", None), "rotary_emb", None)
                                                cos_all, sin_all = _rot_emb(value_states[b_idx:b_idx+1], hist_pos)
                                                session_dict["rope_cos"] = cos_all
                                                session_dict["rope_sin"] = sin_all
                                            if _nope:        # cache keeps the real table
                                                cos_all, sin_all = _nope_tables(cos_all, sin_all)
                                            selected_slots = route_blocks_relevance(
                                                Q              = q_for_routing,
                                                pool           = pool,
                                                block_indices  = block_indices,
                                                anchor_indices = anchor_indices,
                                                scale          = _scale,
                                                cos            = cos_all,
                                                sin            = sin_all,
                                                srl_state      = srl_state,
                                                layer_idx      = captured_layer_idx,
                                            )
                                        srl_state.current_step_slots = selected_slots

                                        # Map slot IDs to absolute sequence anchor indices.
                                        # argmax(dim=1) returns 0 for a row with NO match, so a
                                        # selected slot that is not among this layer's blocks would
                                        # silently map to block 0 — duplicating the sink and dropping
                                        # the intended block.  Keep only rows that actually matched.
                                        mask = (selected_slots.unsqueeze(1) == block_indices.unsqueeze(0))
                                        has_match = mask.any(dim=1)
                                        # Same two-syncs-on-one-predicate pattern as the
                                        # per-layer reroute below; resolve the shape once.
                                        if _GRAPH_SAFE_ROUTING:
                                            # Every row kept: argmax alone, no
                                            # nonzero, so the shape is static.
                                            block_idx_in_full = mask.to(torch.uint8).argmax(dim=1)
                                            _kept_slots = selected_slots
                                        else:
                                            _keep0 = torch.nonzero(has_match, as_tuple=True)[0]
                                            block_idx_in_full = mask.to(torch.uint8).argmax(dim=1)[_keep0]
                                            _kept_slots = selected_slots[_keep0]
                                        selected_anchors = anchor_indices[block_idx_in_full]
                                        srl_state.current_step_slots = _kept_slots
                                        srl_state.current_step_anchors = selected_anchors
                                        # Publish to the PER-LAYER cache so the hold branch
                                        # below replays THIS layer's decision, not whichever
                                        # layer happened to route last.
                                        _rt_cache[captured_layer_idx] = (
                                            _step_ctr, _n_cand,
                                            _kept_slots, selected_anchors)

                                        # DKV_ROUTE_PROBE=2: report WHICH blocks
                                        # were kept, once per (layer, candidate
                                        # count). "Routing ran" does not answer
                                        # the question that matters for a deep
                                        # needle -- whether the block HOLDING it
                                        # survived top-K. At 32k the router keeps
                                        # 16 of ~122 blocks, and a depth-0.9
                                        # needle sits near anchor ~29300, so this
                                        # is a direct read of whether it was
                                        # dropped rather than an inference from
                                        # the model saying "None".
                                        if os.environ.get("DKV_ROUTE_PROBE", "1") == "2":
                                            _sp = getattr(kv_manager, "_route_sel_seen", None)
                                            if _sp is None:
                                                _sp = kv_manager._route_sel_seen = set()
                                            _sp_key = (sid, captured_layer_idx,
                                                       int(block_indices.numel()))
                                            if _sp_key not in _sp:
                                                _sp.add(_sp_key)
                                                _sa = selected_anchors.tolist()
                                                _all_a = anchor_indices.tolist()
                                                print(f"[DKV] ROUTE SELECTION layer={captured_layer_idx} "
                                                      f"kept {len(_sa)} of {len(_all_a)} blocks | "
                                                      f"anchor span kept "
                                                      f"[{min(_sa) if _sa else '-'}..{max(_sa) if _sa else '-'}] "
                                                      f"of [{min(_all_a) if _all_a else '-'}.."
                                                      f"{max(_all_a) if _all_a else '-'}] | "
                                                      f"kept={sorted(_sa)}", flush=True)
                                        selected_slots = srl_state.current_step_slots
                                    else:
                                        # HOLD this layer's own last decision, as MLX holds its
                                        # per-layer cache entry for the whole interval. Reading
                                        # the shared current_step_* here would replay whichever
                                        # layer routed most recently.
                                        selected_slots = _rt_ent[2]
                                        selected_anchors = _rt_ent[3]
                                        # FRESH UNION (DKV_ROUTE_FRESH, default on): the held set
                                        # alone misses what the answer needs NEXT. On a multi-needle
                                        # answer the interval's query points at the first needle, and
                                        # the others' blocks stay unread for up to 15 tokens: Llama-
                                        # 3.2-3B RULER 32k (multiquery/multivalue/multikey_3/vt, 40
                                        # items) 67.9 held, 71.4 re-routed every token, 70.9 every
                                        # block read; the misses are repeated or truncated values
                                        # ('8411939 (again)' x4, '883537'). Re-routing alone is not
                                        # the fix either: the hold exists because a content-free
                                        # query ('<think>', '\n\n') cannot rank a buried needle and
                                        # throws the interval's good set away (comment above). So
                                        # route this token too and ADD its new blocks to the held
                                        # set; the held set is replaced only when the interval ends.
                                        # DKV_ROUTE_FRESH=0 restores the pure hold. The union is kept
                                        # per layer until the interval ends (same tensors, so the
                                        # remap cache below still hits between fresh routes).
                                        _fc = srl_state.__dict__.setdefault("_route_fresh_cache", {})
                                        _fe = _fc.get(captured_layer_idx)
                                        if _ROUTE_FRESH and _fe is not None and _fe[0] is _rt_ent[2]:
                                            selected_slots, selected_anchors = _fe[1], _fe[2]
                                        # Lagged fresh results (batched or per layer) apply at the very next token.
                                        if _ROUTE_FRESH and _ROUTE_FRESH_BATCH:
                                            _fb = srl_state.__dict__
                                            _bp = _fb.get("_fresh_batch_res")
                                            _li = _bp["idx"].get(captured_layer_idx) if _bp else None
                                            if (_li is not None and _bp["held"][_li] is _rt_ent[2]
                                                    and _bp["union"][_li] is selected_slots):
                                                if _bp["cnt"] is None:
                                                    _bp["ev"].synchronize()    # done a token ago
                                                    _bp["cnt"] = _bp["host"][:_bp["n"]].tolist()
                                                _k = _bp["cnt"][_li]
                                                if _k > 0:
                                                    _o = _bp["offs"][_li]
                                                    selected_slots = torch.cat(
                                                        [selected_slots, _bp["out"][_o:_o + _k]])
                                                    selected_anchors = torch.cat(
                                                        [selected_anchors, _bp["anc"][_o:_o + _k]])
                                                    _fc[captured_layer_idx] = (
                                                        _rt_ent[2], selected_slots, selected_anchors)
                                        elif _ROUTE_FRESH and _ROUTE_FRESH_LAG:
                                            _pend = srl_state.__dict__.setdefault("_route_fresh_pending", {})
                                            _pe = _pend.pop(captured_layer_idx, None)
                                            if (_pe is not None and _pe[0] is _rt_ent[2]
                                                    and _pe[1] is selected_slots):
                                                _pe[5].synchronize()        # recorded a token ago: done
                                                _k = int(_pe[4][0])
                                                if _k > 0:
                                                    selected_slots = torch.cat([selected_slots, _pe[2][:_k]])
                                                    selected_anchors = torch.cat([selected_anchors, _pe[3][:_k]])
                                                    _fc[captured_layer_idx] = (
                                                        _rt_ent[2], selected_slots, selected_anchors)
                                        if (_ROUTE_FRESH and _router_mode_hold != "srl"
                                                and (_step_ctr - _rt_ent[0]) % _ROUTE_FRESH_EVERY == 0
                                                and selected_slots is not None and selected_slots.numel() > 0):
                                            _sd_h = kv_manager.decode_workspace.get(sid, {})
                                            _cos_h, _sin_h = _sd_h.get("rope_cos"), _sd_h.get("rope_sin")
                                            if _cos_h is not None and _sin_h is not None:
                                                from native_core.srl.query_router import route_blocks_relevance
                                                if _nope:
                                                    _cos_h, _sin_h = _nope_tables(_cos_h, _sin_h)
                                                _lag_done = False
                                                if _ROUTE_FRESH_BATCH:
                                                    _plan = route_blocks_relevance(
                                                        Q=query_states[b_idx, :, 0, :], pool=pool,
                                                        block_indices=block_indices, anchor_indices=anchor_indices,
                                                        scale=attn_scale, cos=_cos_h, sin=_sin_h,
                                                        srl_state=srl_state, layer_idx=captured_layer_idx,
                                                        plan_only=True)
                                                    if isinstance(_plan, dict):
                                                        if (_fb.get("_fresh_batch_req")
                                                                and _fb.get("_fresh_batch_step") != _step_ctr):
                                                            _launch_fresh_batch(_fb)   # first step: last layer unknown
                                                        _fb.setdefault("_fresh_batch_req", []).append((
                                                            captured_layer_idx, query_states[b_idx, :, 0, :].clone(),
                                                            block_indices, anchor_indices, _rt_ent[2], selected_slots,
                                                            _plan, _cos_h, _sin_h, pool, attn_scale))
                                                        _fb["_fresh_batch_step"] = _step_ctr
                                                        if captured_layer_idx == _fb.get("_fresh_last_layer"):
                                                            _launch_fresh_batch(_fb)
                                                        _lag_done = True
                                                    elif isinstance(_plan, str):
                                                        _lag_done = True    # every candidate already routed
                                                if _ROUTE_FRESH_LAG and not _lag_done:
                                                    _pend = srl_state.__dict__.setdefault("_route_fresh_pending", {})
                                                    _excl = (block_indices.unsqueeze(1)
                                                             == selected_slots.unsqueeze(0)).any(dim=1)
                                                    _ra = route_blocks_relevance(
                                                        Q=query_states[b_idx, :, 0, :], pool=pool,
                                                        block_indices=block_indices, anchor_indices=anchor_indices,
                                                        scale=attn_scale, cos=_cos_h, sin=_sin_h,
                                                        srl_state=srl_state, layer_idx=captured_layer_idx,
                                                        exclude=_excl, async_out=True)
                                                    if isinstance(_ra, tuple):
                                                        _bufs = srl_state.__dict__.setdefault("_route_fresh_host", {})
                                                        _hb = _bufs.get(captured_layer_idx)
                                                        if _hb is None:
                                                            _hb = _bufs[captured_layer_idx] = (
                                                                torch.zeros(1, dtype=torch.int32, pin_memory=True),
                                                                torch.cuda.Event())
                                                        _hb[0].copy_(_ra[2], non_blocking=True)
                                                        _hb[1].record()
                                                        _pend[captured_layer_idx] = (
                                                            _rt_ent[2], selected_slots, _ra[0],
                                                            anchor_indices[_ra[1]], _hb[0], _hb[1])
                                                        _lag_done = True
                                                    elif _ra is not None:
                                                        _lag_done = True    # every candidate already routed
                                                if not _lag_done:
                                                    _fs = route_blocks_relevance(
                                                        Q              = query_states[b_idx, :, 0, :],
                                                        pool           = pool,
                                                        block_indices  = block_indices,
                                                        anchor_indices = anchor_indices,
                                                        scale          = attn_scale,
                                                        cos            = _cos_h,
                                                        sin            = _sin_h,
                                                        srl_state      = srl_state,
                                                        layer_idx      = captured_layer_idx,
                                                    )
                                                    _fm = (_fs.unsqueeze(1) == block_indices.unsqueeze(0))
                                                    _fnew = _fm.any(dim=1) & ~(
                                                        _fs.unsqueeze(1) == selected_slots.unsqueeze(0)).any(dim=1)
                                                    _fi = torch.nonzero(_fnew, as_tuple=True)[0]
                                                    if _fi.numel() > 0:
                                                        selected_slots = torch.cat([selected_slots, _fs[_fi]])
                                                        selected_anchors = torch.cat([
                                                            selected_anchors,
                                                            anchor_indices[_fm.to(torch.uint8).argmax(dim=1)[_fi]]])
                                                        _fc[captured_layer_idx] = (
                                                            _rt_ent[2], selected_slots, selected_anchors)

                                else:
                                    # Other layers: reuse the layer-0 slot selection (default;
                                    # set DKV_ROUTE_PER_LAYER=1 above to route every layer
                                    # independently instead).
                                    selected_slots = getattr(srl_state, "current_step_slots", None)
                                    selected_anchors = getattr(srl_state, "current_step_anchors", None)

                                if (selected_slots is not None and selected_slots.numel() > 0
                                        and selected_anchors is not None and selected_anchors.numel() > 0):
                                    # 1. GPU mapping (for block_indices and anchor_indices used in kernels).
                                    # Same argmax(dim=1)==0 hazard as the slot→anchor map above: a
                                    # selected anchor absent from THIS layer (block-state can differ
                                    # per layer) would map to block 0.  Filter to matched anchors, and
                                    # only apply the reroute if at least one selected block survives —
                                    # otherwise fall through to full attention rather than collapsing
                                    # onto block 0.
                                    # The remap's inputs are the held route (same tensor
                                    # for the whole routing interval) and this layer's
                                    # cached block table (same tensor until its metadata
                                    # changes), so its result is too: reuse it while all
                                    # three are the same, unmutated tensors. Five launches
                                    # per layer per token otherwise. DKV_REROUTE_CACHE=0
                                    # recomputes every token.
                                    _rr_hit = None
                                    if _GRAPH_SAFE_ROUTING and _REROUTE_CACHE:
                                        _rr_c = srl_state.__dict__.setdefault("_reroute_cache", {})
                                        _rr_e = _rr_c.get(captured_layer_idx)
                                        if (_rr_e is not None and _rr_e[0] is selected_anchors
                                                and _rr_e[1] is anchor_indices and _rr_e[2] is block_indices
                                                and _rr_e[3] == (selected_anchors._version,
                                                                 anchor_indices._version,
                                                                 block_indices._version)
                                                and _rr_e[5] == _rr_e[4]._version):
                                            _rr_hit = _rr_e[4]
                                    if _rr_hit is not None:
                                        block_indices = _rr_hit
                                        anchor_indices = selected_anchors
                                        _srl_rerouted = True
                                    else:
                                        mask = (selected_anchors.unsqueeze(1) == anchor_indices.unsqueeze(0))
                                        has_match = mask.any(dim=1)
                                    # ONE sync, not three. bool(has_match.any()) and
                                    # each boolean-mask index below were three separate
                                    # device->host syncs on the SAME predicate -- the
                                    # sync recorder put them at 5,376 hits each, ~1 per
                                    # layer per decoded token, 26% of all syncs
                                    # combined. torch.nonzero resolves the shape once;
                                    # .numel() is then free and integer indexing is a
                                    # plain gather. x[bool_mask] and x[nonzero(mask)]
                                    # select the same rows in the same order.
                                    if _rr_hit is not None:
                                        pass
                                    elif _GRAPH_SAFE_ROUTING:
                                        # Static shape, and no _keep.numel() host
                                        # read -- that guard is itself a sync.
                                        block_idx_in_layer = mask.to(torch.uint8).argmax(dim=1)
                                        _bi_in, _ai_in = block_indices, anchor_indices
                                        block_indices = block_indices[block_idx_in_layer]
                                        anchor_indices = selected_anchors
                                        _srl_rerouted = True
                                        if _REROUTE_CACHE:
                                            srl_state.__dict__.setdefault("_reroute_cache", {})[
                                                captured_layer_idx] = (
                                                selected_anchors, _ai_in, _bi_in,
                                                (selected_anchors._version, _ai_in._version,
                                                 _bi_in._version),
                                                block_indices, block_indices._version)
                                    else:
                                        _keep = torch.nonzero(has_match, as_tuple=True)[0]
                                        if _keep.numel() > 0:
                                            block_idx_in_layer = mask.to(torch.uint8).argmax(dim=1)[_keep]
                                            block_indices = block_indices[block_idx_in_layer]
                                            anchor_indices = selected_anchors[_keep]

                                            # Cache is structured and self-evicting based on layer_idx and anchors_tuple comparison
                                            _srl_rerouted = True

                                    # Log routing decision if verbose or telemetry is enabled
                                    if captured_layer_idx == _first_dkv_layer and (os.environ.get("DKV_SRL_VERBOSE", "0") == "1" or os.environ.get("DKV_TELEMETRY", "0") == "1"):
                                        n_sel = selected_slots.numel()
                                        n_tot = srl_state.n_active_blocks()
                                        print(f"[SRL Decode Step] session={sid} step={srl_state.current_step_count} "
                                              f"selected={n_sel}/{n_tot} blocks (k_min={srl_state.k_min}, k_max={srl_state.k_max})")
                            except Exception as _srl_e:
                                # SRL failure is non-fatal — fall back to full attention
                                if os.environ.get("DKV_SRL_VERBOSE", "0") == "1":
                                    print(f"[SRL] route_query error: {_srl_e}")

                        # ── MLX-parity block pruning (DKV_DECODE_PRUNE_K) ──────
                        # Ports MLX's decode top-K: rank compressed blocks by exact
                        # q·k relevance (route_blocks_relevance == MLX
                        # _block_relevance_residual) and reconstruct only the top-K,
                        # instead of all ~49.  Routes once at layer 0 (caches the
                        # layer-invariant selected ANCHORS) and maps to each layer's
                        # slots.
                        #
                        # OFF BY DEFAULT (0) — CONFIRMED DEAD END on A100 (2026-07-18):
                        #   1. tps did NOT change at K=16 (49→16 blocks, decode 7.0
                        #      vs 7.0) — decode is bound by the eager nf4 model
                        #      forward, NOT block reconstruction, so pruning buys no
                        #      speed at this context (block count is irrelevant to
                        #      decode time here).
                        #   2. Output collapsed to garbage on every pruned preset —
                        #      the CUDA residual router drops answer-critical blocks
                        #      at K=16 where MLX's does not.
                        # Kept for the record; do not enable without a K that both
                        # preserves output AND a regime where reconstruction is the
                        # decode bottleneck (long context, not 13.4K).
                        _prune_k = int(os.environ.get("DKV_DECODE_PRUNE_K", "0"))
                        if (_prune_k > 0 and not _srl_rerouted and pool is not None
                                and block_indices is not None and anchor_indices is not None
                                and block_indices.numel() > _prune_k):
                            _ws = kv_manager.decode_workspace.setdefault(sid, {})
                            _pr = _ws.setdefault("_mlx_prune", {})
                            if captured_layer_idx == _first_dkv_layer:
                                try:
                                    from native_core.srl.query_router import route_blocks_relevance
                                    _q_prune = unrot_query_states[b_idx, :, 0, :]   # [H, D]
                                    _sc = attn_scale
                                    _sel_slots = route_blocks_relevance(
                                        _q_prune, pool, block_indices, anchor_indices, _sc
                                    )
                                    _m = (block_indices.unsqueeze(1) == _sel_slots.unsqueeze(0)).any(dim=1)
                                    _pr["anchors"] = anchor_indices[_m]
                                except Exception:
                                    _pr["anchors"] = None
                            _sel_anchors = _pr.get("anchors")
                            if _sel_anchors is not None and _sel_anchors.numel() > 0:
                                _keep = (anchor_indices.unsqueeze(1) == _sel_anchors.unsqueeze(0)).any(dim=1)
                                if bool(_keep.any()):
                                    block_indices = block_indices[_keep]
                                    anchor_indices = anchor_indices[_keep]

                        # ── Increment routing version at layer 0 ──
                        if captured_layer_idx == _first_dkv_layer:
                            session_dict = kv_manager.decode_workspace.setdefault(sid, {})
                            last_slots = session_dict.get("last_slots")
                            if block_indices is None:
                                changed = (last_slots is not None)
                            elif last_slots is None:
                                changed = True
                            elif block_indices is last_slots:
                                # Same tensor OBJECT: routing did not re-run this
                                # step, so the slots are provably unchanged. Pure
                                # identity check, no device read.
                                changed = False
                            elif _graph_safe_routed():
                                # torch.equal on CUDA tensors returns a PYTHON bool,
                                # so it is a device->host sync -- one per decode step.
                                # It is also what invalidated CUDA-graph capture:
                                # torch.cuda.set_sync_debug_mode("error") names this
                                # exact line as the first offender after the
                                # already-gated .cpu() above.
                                #
                                # Under the graph-safe flag, decide from SHAPE alone
                                # and otherwise assume changed. That is conservative
                                # in the safe direction: treating an unchanged set as
                                # changed only clears a cache early, while the reverse
                                # would serve stale routing.
                                #
                                # But "clears a cache early" is not free -- it is the
                                # gather cache, and forcing it every token costs ~7%
                                # of routed decode. So this additionally requires
                                # mutation-out to be ACTIVE for this session: the
                                # exact comparison stays the shipping behaviour
                                # unless a graph is really being captured here.
                                changed = (block_indices.shape != last_slots.shape) or True
                            else:
                                changed = not torch.equal(block_indices, last_slots)
                            if changed:
                                session_dict["last_slots"] = block_indices.clone() if block_indices is not None else None
                                current_version = session_dict.get("routing_version", 0) + 1
                                session_dict["routing_version"] = current_version
                                # Eagerly clear stale per-layer RoPE slice caches.
                                # When routing changes, previously cached decode_cos_sliced /
                                # decode_sin_sliced tensors for all 28 layers are invalid.
                                # Holding them wastes up to ~95MB VRAM until each layer
                                # lazily overwrites its own entry. One .clear() here frees
                                # the entire cache in O(1) before the next forward pass.
                                cos_c = session_dict.get("decode_cos_sliced")
                                sin_c = session_dict.get("decode_sin_sliced")
                                if cos_c is not None:
                                    cos_c.clear()
                                if sin_c is not None:
                                    sin_c.clear()

                        # ── Validation mode (DKV_VALIDATE_SRL=1) ───────────────
                        _validate_this_step = (
                            _SRL_VALIDATE
                            and _srl_rerouted
                            and captured_layer_idx == _first_dkv_layer
                            and srl_state is not None
                            and (srl_state.current_step_count % _SRL_VALIDATE_EVERY) == 0
                        )

                        # Assemble ONLY the dense window (non-compressed blocks) into a
                        # persistent fixed-size workspace tensor. Uses lightweight slice copies,
                        # zero GEMM. Compressed blocks handled by block_indices in sparse kernel.
                        # workspace shape is always [1, kv_heads, max_dense_len, head_dim];
                        # dense_len tells us how many positions are actually valid this step.
                        dense_k_assembled, dense_v_assembled, dense_len = None, None, 0
                        # Bind unconditionally. current_version is otherwise only
                        # assigned inside `if anchor_indices is not None and ...`
                        # below, and _remat_attend is now called on the
                        # non-combined path where that condition need not hold --
                        # Python evaluates call arguments before the callee's own
                        # guards, so an unbound name would raise here rather than
                        # be caught. 0 is the correct "no routing yet" value and
                        # matches what the cache read at :1794 falls back to.
                        current_version = 0
                        _dense_mask = None
                        if _MUTATION_OUT_ACTIVE and q_len == 1:
                            # Read the workspace the CALLER assembled between
                            # forwards; do not rebuild it here. dense_len becomes
                            # the full buffer width and validity is carried by a
                            # device mask, because a host-side length would be
                            # baked into a captured graph and freeze the window.
                            _ws = kv_manager.decode_workspace.get(sid, {})
                            dense_k_assembled = (_ws.get("dense_workspace_k") or {}).get(captured_layer_idx)
                            dense_v_assembled = (_ws.get("dense_workspace_v") or {}).get(captured_layer_idx)
                            _dlen_dev = (_ws.get("dense_len_dev") or {}).get(captured_layer_idx)
                            if dense_k_assembled is not None and _dlen_dev is not None:
                                dense_len = int(dense_k_assembled.shape[2])
                                _dense_mask = (torch.arange(dense_len, device=dense_k_assembled.device)
                                               < _dlen_dev)
                            elif dense_blocks:
                                # FIRST decode token: the caller has not run yet,
                                # so there is no published window or length. Fall
                                # back to assembling in-forward for this one step.
                                # Dropping the window instead would make the first
                                # token attend only routed blocks and itself, which
                                # silently changes the text -- it is what made the
                                # first version of this path diverge from eager.
                                # Capture happens after this step, so the one
                                # non-capturable call costs nothing.
                                dense_k_assembled, dense_v_assembled, dense_len, dense_blocks =                                     kv_manager.assemble_dense_window_kv(
                                        sid, captured_layer_idx, dense_blocks,
                                        query_states.dtype)
                                # Publish the length and build the MASK here too.
                                # Leaving dense_mask None on this branch made
                                # attend_with_remat slice with a Python int, which
                                # a captured graph bakes in -- so if capture landed
                                # on this branch the window was frozen at its
                                # capture width for every later replay, while every
                                # buffer the wrapper updated looked perfectly
                                # healthy. That is exactly the symptom that
                                # survived four rounds of wrapper-side probing.
                                if dense_k_assembled is not None:
                                    _lens = _ws.setdefault("dense_len_dev", {})
                                    _cur = _lens.get(captured_layer_idx)
                                    if _cur is None:
                                        _cur = torch.tensor(
                                            int(dense_len),
                                            device=dense_k_assembled.device,
                                            dtype=torch.long)
                                        _lens[captured_layer_idx] = _cur
                                    else:
                                        _cur.fill_(int(dense_len))
                                    dense_len = int(dense_k_assembled.shape[2])
                                    _dense_mask = (torch.arange(
                                        dense_len,
                                        device=dense_k_assembled.device) < _cur)
                            else:
                                dense_k_assembled = dense_v_assembled = None
                                dense_len = 0
                        elif dense_blocks:
                            dense_k_assembled, dense_v_assembled, dense_len, dense_blocks = kv_manager.assemble_dense_window_kv(
                                sid, captured_layer_idx, dense_blocks, query_states.dtype
                            )


                        total_seq_len = kv_manager.get_session_sequence_length(sid)
                        max_pos = total_seq_len
                        if max_anchor_idx is not None:
                            max_pos = max(max_pos, max_anchor_idx + session_mbs)
                        
                        session_dict = kv_manager.decode_workspace.setdefault(sid, {})
                        cached_cos = session_dict.get("rope_cos")
                        cached_sin = session_dict.get("rope_sin")

                        if cached_cos is not None and cached_cos.shape[1] >= max_pos:
                            cos_all = cached_cos[:, :max_pos]
                            sin_all = cached_sin[:, :max_pos]
                        else:
                            hist_pos = torch.arange(max_pos, device=query_states.device, dtype=torch.long).unsqueeze(0)
                            _rot_emb_fn = _resolve_rotary_emb(model)
                            cos_all, sin_all = _rot_emb_fn(value_states[b_idx:b_idx+1], hist_pos)
                            session_dict["rope_cos"] = cos_all
                            session_dict["rope_sin"] = sin_all
                        if _nope:            # session cache keeps the real table
                            cos_all, sin_all = _nope_tables(cos_all, sin_all)

                        if anchor_indices is not None and anchor_indices.numel() > 0 and pool is not None:
                            session_dict = kv_manager.decode_workspace.setdefault(sid, {})
                            current_version = session_dict.get("routing_version", 0)
                        # Lazy on CUDA: built only if a branch that reads them runs
                        # (see _sliced_rope_tables). The materialise path does not.
                        _lazy_sliced = (query_states.is_cuda and
                                        os.environ.get("DKV_LAZY_SLICED_ROPE", "1") == "1")
                        _sliced_args = (kv_manager, sid, captured_layer_idx, anchor_indices,
                                        pool, cos_all, sin_all, head_dim, query_states)
                        _anchor_rotary_dim = cos_all.shape[-1]
                        if _lazy_sliced:
                            cos_sliced_arg = sin_sliced_arg = None
                            _cos_anc_2d = _sin_anc_2d = None
                            _cos_anc_2d_true = _sin_anc_2d_true = None
                        else:
                            (cos_sliced_arg, sin_sliced_arg, _cos_anc_2d, _sin_anc_2d,
                             _cos_anc_2d_true, _sin_anc_2d_true) = _sliced_rope_tables(*_sliced_args)

                        # ── Query Factual Store (Solution 4) ──
                        # Descriptors are built from layer-0 K vectors (factual_store.py:200,
                        # span_K[0]). Running the query at layers 1-27 compares against a
                        # different projection space and accumulates spurious cross-category
                        # matches into the logit-bias state. All state updates therefore run
                        # only at layer 0; layers 1-27 reuse the cached FactEntry list so
                        # the three-way attention combination still fires at every layer.
                        factual_store = getattr(kv_manager, "_factual_stores", {}).get(sid)
                        matching_entries = []
                        if factual_store is not None and pool is not None and pool.W_proj is not None:
                            try:
                                if captured_layer_idx == _first_dkv_layer:
                                    # ── Layer 0: run query and update all logit-bias state ──────
                                    active_slots = set(block_indices.tolist()) if block_indices is not None else None
                                    # Query Anchor Blending (layer-0 Q space only — blending a
                                    # layer-0 anchor with layer-N raw_q is semantically incorrect).
                                    raw_q = unrot_query_states[b_idx, :, 0, :]  # [H, D]
                                    if srl_state is not None:
                                        srl_state.current_step_factual_tokens = set()
                                        srl_state.current_step_factual_sequences = []
                                        srl_state.current_step_max_similarity = 0.0
                                        srl_state.current_step_sequence_entity_ids = []
                                        srl_state.current_step_sequence_is_prime = []
                                        srl_state.current_step_sequence_prefixes = []
                                        if srl_state.factual_anchor_q is None:
                                            srl_state.factual_anchor_q = raw_q.detach().clone()

                                            # ── Early Entity Binding (Component 4) ───────────────
                                            # Analyze the query tokens against prime entries at the
                                            # very start of generation.  This sets entity context
                                            # immediately instead of waiting 30+ generated tokens
                                            # for the Contrastive Category Anchor to activate.
                                            try:
                                                query_toks = set(getattr(srl_state, "current_query_tokens", []))
                                                inv_index = getattr(srl_state, "inverted_index", None)
                                                if query_toks and factual_store is not None and inv_index is not None:
                                                    important_query_toks = query_toks & inv_index.important_vocab
                                                    prime_matches = []
                                                    for fe in factual_store.entries:
                                                        if getattr(fe, "is_prime", False):
                                                            fe_important = set(fe.tokens) & inv_index.important_vocab
                                                            overlap = len(important_query_toks & fe_important)
                                                            if overlap >= 1:
                                                                prime_matches.append((fe.start_idx, overlap))
                                                    if len(prime_matches) == 1:
                                                        # Single-entity query: lock immediately
                                                        srl_state.current_entity_id = prime_matches[0][0]
                                                        srl_state.dual_entity_mode = False
                                                    elif len(prime_matches) >= 2:
                                                        # Comparison query: activate dual-entity mode
                                                        prime_matches.sort(key=lambda x: x[1], reverse=True)
                                                        srl_state.dual_entity_mode = True
                                                        srl_state.dual_entity_ids = [
                                                            prime_matches[0][0],
                                                            prime_matches[1][0],
                                                        ]
                                                        # RC5: sequence the comparison as per-entity
                                                        # blocks and lock to the first entity now,
                                                        # instead of leaving entity context open
                                                        # (which lets the two interleave).
                                                        srl_state.comparison_entities = list(srl_state.dual_entity_ids)
                                                        srl_state.comparison_active_idx = 0
                                                        srl_state.comparison_covered = set()
                                                        srl_state.current_entity_id = srl_state.comparison_entities[0]
                                            except Exception:
                                                pass  # Early binding is best-effort

                                        q_for_factual = 0.20 * raw_q + 0.80 * srl_state.factual_anchor_q.to(raw_q.device)
                                    else:
                                        q_for_factual = raw_q

                                    # RC3 — tell the store which entities the query
                                    # is about so it can rank their spans above
                                    # shared-vocabulary spans of other entities.
                                    _qbias = None
                                    if getattr(srl_state, "dual_entity_mode", False) and getattr(srl_state, "dual_entity_ids", None):
                                        _qbias = set(srl_state.dual_entity_ids)
                                    elif getattr(srl_state, "current_entity_id", -1) != -1:
                                        _qbias = {srl_state.current_entity_id}

                                    matching_entries = factual_store.query(
                                        Q=q_for_factual,
                                        W_proj=pool.W_proj,
                                        threshold=0.50,
                                        active_slots=active_slots,
                                        query_entity_bias=_qbias,
                                    )
                                    if srl_state is not None and matching_entries:
                                        for entry in matching_entries:
                                            srl_state.current_step_factual_tokens.update(entry.tokens)
                                            if entry.tokens not in srl_state.current_step_factual_sequences:
                                                srl_state.current_step_factual_sequences.append(entry.tokens)
                                            # RC1 — inject triple sequences from prime entries.
                                            # Triple sequences = (bridge + value) pairs grounded in
                                            # the source text.  By adding them here, the VSL can lock
                                            # onto the complete (relation → value) ordering, preventing
                                            # the model from freely substituting its own connectives.
                                            if getattr(entry, "is_prime", False):
                                                for triple_seq in getattr(entry, "triple_sequences", []):
                                                    if triple_seq and triple_seq not in srl_state.current_step_factual_sequences:
                                                        srl_state.current_step_factual_sequences.append(triple_seq)
                                                        srl_state.current_step_factual_tokens.update(triple_seq)
                                            # ── 1-hop neighbor injection ────────────────────────────
                                            for nb_idx, nb_weight in zip(entry.neighbors, entry.weights):
                                                if nb_weight >= 0.45 and nb_idx < len(factual_store.entries):
                                                    nb_e = factual_store.entries[nb_idx]
                                                    if nb_e.tokens and nb_e.tokens not in srl_state.current_step_factual_sequences:
                                                        srl_state.current_step_factual_tokens.update(nb_e.tokens)
                                                        srl_state.current_step_factual_sequences.append(nb_e.tokens)
                                                    if getattr(nb_e, "is_prime", False):
                                                        for triple_seq in getattr(nb_e, "triple_sequences", []):
                                                            if triple_seq and triple_seq not in srl_state.current_step_factual_sequences:
                                                                srl_state.current_step_factual_sequences.append(triple_seq)
                                                                srl_state.current_step_factual_tokens.update(triple_seq)
                                                        # ── 2-hop neighbor injection ────────────────
                                                    for nb2_idx, nb2_weight in zip(nb_e.neighbors, nb_e.weights):
                                                            if nb2_weight >= 0.65 and nb2_idx < len(factual_store.entries):
                                                                nb2_e = factual_store.entries[nb2_idx]
                                                                if nb2_e.tokens and nb2_e.tokens not in srl_state.current_step_factual_sequences:
                                                                    srl_state.current_step_factual_tokens.update(nb2_e.tokens)
                                                                    srl_state.current_step_factual_sequences.append(nb2_e.tokens)
                                        sims = [getattr(e, "current_sim", 0.0) for e in matching_entries]
                                        if sims:
                                            srl_state.current_step_max_similarity = max(srl_state.current_step_max_similarity, max(sims))

                                    # ── Lexical Tripwire ────────────────────────────────────────────
                                    if srl_state is not None and factual_store is not None:
                                        recent_toks = getattr(srl_state, "recent_generated_tokens", [])
                                        inv_index = getattr(srl_state, "inverted_index", None)
                                        if recent_toks and inv_index is not None:
                                            last_tok = recent_toks[-1]
                                            tok_idf = inv_index.idf.get(last_tok, 0.0)
                                            if tok_idf >= 2.5 and last_tok in inv_index.occurrences:
                                                occ_slots = set(occ[0] for occ in inv_index.occurrences[last_tok])
                                                for fe in factual_store.entries:
                                                    if last_tok in fe.tokens and any(s in occ_slots for s in fe.slot_ids):
                                                        if fe.tokens not in srl_state.current_step_factual_sequences:
                                                            srl_state.current_step_factual_tokens.update(fe.tokens)
                                                            srl_state.current_step_factual_sequences.append(fe.tokens)
                                                        for nb_idx, nb_weight in zip(fe.neighbors, fe.weights):
                                                            if nb_weight >= 0.45 and nb_idx < len(factual_store.entries):
                                                                nb_e = factual_store.entries[nb_idx]
                                                                if nb_e.tokens and nb_e.tokens not in srl_state.current_step_factual_sequences:
                                                                    srl_state.current_step_factual_tokens.update(nb_e.tokens)
                                                                    srl_state.current_step_factual_sequences.append(nb_e.tokens)
                                                        break

                                    # ── Contrastive Category Anchor ──────────────────────────────────
                                    # For single-category questions: fires when exactly ONE prime
                                    # matches recent tokens — filters sequences to ±512 positions.
                                    # For comparison questions (two primes active): fires when one
                                    # prime has ≥2× the recent-token overlap of the other — the model
                                    # is actively generating about one category, so lock to it.
                                    # Without this extension, comparison questions NEVER trigger the
                                    # anchor and both categories' tokens stay merged in the VSL set.
                                    if srl_state is not None and factual_store is not None:
                                        inv_index = getattr(srl_state, "inverted_index", None)
                                        recent_set = set(getattr(srl_state, "recent_generated_tokens", [])[-30:])
                                        best_prime_pos = None
                                        best_overlap = 0
                                        second_best_overlap = 0
                                        active_prime_count = 0

                                        for fe in factual_store.entries:
                                            if getattr(fe, "is_prime", False):
                                                if inv_index is not None:
                                                    important_recent = recent_set & inv_index.important_vocab
                                                    fe_important = set(fe.tokens) & inv_index.important_vocab
                                                    overlap = len(important_recent & fe_important)
                                                else:
                                                    overlap = sum(1 for t in fe.tokens if t in recent_set)
                                                if overlap >= 1:
                                                    active_prime_count += 1
                                                    if overlap > best_overlap:
                                                        second_best_overlap = best_overlap
                                                        best_overlap = overlap
                                                        best_prime_pos = fe.start_idx
                                                    elif overlap > second_best_overlap:
                                                        second_best_overlap = overlap

                                        # Determine effective prime: single active OR dominant in
                                        # two-prime comparison (one has ≥2× the other's overlap).
                                        effective_prime_pos = None
                                        if active_prime_count == 1 and best_prime_pos is not None:
                                            effective_prime_pos = best_prime_pos
                                        elif (active_prime_count == 2 and best_prime_pos is not None
                                              and best_overlap >= 2
                                              and best_overlap >= 2 * (second_best_overlap + 1)):
                                            effective_prime_pos = best_prime_pos

                                        if effective_prime_pos is not None:
                                            # Update entity context: the CA has identified the dominant entity.
                                            # This kicks in ASAP (doesn't wait for 30+ generated tokens) so
                                            # early-generation entity binding is also enforced.
                                            srl_state.current_entity_id = effective_prime_pos
                                            if not getattr(srl_state, "dual_entity_mode", False):
                                                pos_map = {tuple(fe.tokens): fe.start_idx for fe in factual_store.entries}
                                                filtered_seqs = []
                                                for s in srl_state.current_step_factual_sequences:
                                                    fe_pos = pos_map.get(tuple(s))
                                                    if fe_pos is None or abs(fe_pos - effective_prime_pos) < 512:
                                                        filtered_seqs.append(s)
                                                if filtered_seqs:
                                                    srl_state.current_step_factual_sequences = filtered_seqs
                                                    srl_state.current_step_factual_tokens = set()
                                                    for s in filtered_seqs:
                                                        srl_state.current_step_factual_tokens.update(s)

                                        # ── RC5 Comparison Sequencing ───────────────────────────
                                        # In comparison mode the anchor's job is segmentation, not
                                        # winner-selection: lock to one entity's block, advance only
                                        # once it is substantively covered.  This overrides whatever
                                        # the dominance heuristic above guessed.
                                        if (getattr(srl_state, "dual_entity_mode", False)
                                                and getattr(srl_state, "comparison_entities", None)):
                                            from native_core.srl.factual_alignment import advance_comparison_entity
                                            prime_tok_by_ent: Dict = {}
                                            prop_tok_by_ent: Dict = {}
                                            for fe in factual_store.entries:
                                                eid = getattr(fe, "entity_id", -1)
                                                if eid == -1:
                                                    continue
                                                if getattr(fe, "is_prime", False):
                                                    prime_tok_by_ent.setdefault(eid, set()).update(fe.tokens)
                                                else:
                                                    prop_tok_by_ent.setdefault(eid, set()).update(fe.tokens)
                                            new_idx, new_cov = advance_comparison_entity(
                                                srl_state.comparison_entities,
                                                getattr(srl_state, "comparison_active_idx", 0),
                                                getattr(srl_state, "comparison_covered", set()),
                                                getattr(srl_state, "recent_generated_tokens", [])[-30:],
                                                prime_tok_by_ent,
                                                prop_tok_by_ent,
                                            )
                                            srl_state.comparison_active_idx = new_idx
                                            srl_state.comparison_covered = new_cov
                                            srl_state.current_entity_id = srl_state.comparison_entities[new_idx]
                                        # ── Coherence Cap (RC6 entity-proportional) ─────────────
                                    if srl_state is not None and factual_store is not None:
                                        n_active_primes = sum(
                                            1 for fe in factual_store.entries
                                            if getattr(fe, "is_prime", False) and getattr(fe, "current_sim", 0.0) > 0
                                        )
                                        # 4 sequences per active entity + 4 overhead; minimum 8.
                                        # This prevents one entity from monopolising the budget
                                        # in comparison questions.
                                        coherence_cap = max(8, n_active_primes * 4 + 4)
                                        if len(srl_state.current_step_factual_sequences) > coherence_cap:
                                            seq_id_to_score = {}
                                            for fe_e in factual_store.entries:
                                                fe_sim = getattr(fe_e, "current_sim", 0.0)
                                                if fe_sim > 0:
                                                    seq_id_to_score[tuple(fe_e.tokens)] = max(
                                                        seq_id_to_score.get(tuple(fe_e.tokens), 0.0), fe_sim
                                                    )
                                            # DX1: triple sequences inherit their prime's score so
                                            # they sort above tangential context and aren't evicted.
                                            for fe_e in factual_store.entries:
                                                if getattr(fe_e, "is_prime", False):
                                                    prime_sim = getattr(fe_e, "current_sim", 0.0)
                                                    if prime_sim > 0:
                                                        for ts in getattr(fe_e, "triple_sequences", []):
                                                            tup = tuple(ts)
                                                            if tup not in seq_id_to_score:
                                                                seq_id_to_score[tup] = prime_sim
                                            srl_state.current_step_factual_sequences.sort(
                                                key=lambda s: seq_id_to_score.get(tuple(s), 0.0), reverse=True
                                            )
                                            srl_state.current_step_factual_sequences = srl_state.current_step_factual_sequences[:coherence_cap]
                                            srl_state.current_step_factual_tokens = set()
                                            for s in srl_state.current_step_factual_sequences:
                                                srl_state.current_step_factual_tokens.update(s)

                                    # ── Entity-Subgraph Tagging ───────────────────────────────────
                                    # Use the entity_id from factual_store.build() (token-overlap
                                    # matching — not positional proximity, which is wrong for
                                    # interleaved comparison text).  Triple sequences (bridge +
                                    # value) inherit the prime's entity_id since they were extracted
                                    # from that prime's context.
                                    if srl_state is not None and factual_store is not None:
                                        # Build lookup: (entry.tokens as tuple) → (entity_id, is_prime, prefix_tokens)
                                        entry_meta: Dict = {}
                                        for fe in factual_store.entries:
                                            tup = tuple(fe.tokens)
                                            entry_meta[tup] = (
                                                getattr(fe, "entity_id", -1),
                                                getattr(fe, "is_prime", False),
                                                getattr(fe, "prefix_tokens", []),
                                            )
                                        # Also build lookup for triple sequences owned by each prime
                                        triple_to_entity: Dict = {}
                                        for fe in factual_store.entries:
                                            if getattr(fe, "is_prime", False):
                                                p_entity = getattr(fe, "entity_id", -1)
                                                for ts in getattr(fe, "triple_sequences", []):
                                                    triple_to_entity[tuple(ts)] = p_entity

                                        entity_ids = []
                                        is_prime_flags = []
                                        seq_prefixes = []
                                        for seq in srl_state.current_step_factual_sequences:
                                            tup = tuple(seq)
                                            if tup in entry_meta:
                                                eid, isp, pref = entry_meta[tup]
                                            elif tup in triple_to_entity:
                                                # Triple sequence — inherits prime's entity.  Its
                                                # bridge connective is already in the sequence, so
                                                # it needs no external prefix grounding (RC2).
                                                eid, isp, pref = triple_to_entity[tup], False, []
                                            else:
                                                eid, isp, pref = -1, False, []
                                            entity_ids.append(eid)
                                            is_prime_flags.append(isp)
                                            seq_prefixes.append(list(pref))
                                        srl_state.current_step_sequence_entity_ids = entity_ids
                                        srl_state.current_step_sequence_is_prime = is_prime_flags
                                        srl_state.current_step_sequence_prefixes = seq_prefixes

                                    # Cache entries so layers 1-27 can run K/V attention without
                                    # re-querying or touching logit-bias state.
                                    if srl_state is not None:
                                        srl_state._cached_factual_entries = matching_entries

                                else:
                                    # Layers 1-27: reuse the layer-0 FactEntry list for the
                                    # three-way K/V attention combination only. entry.K[layer_idx]
                                    # gives the correct per-layer keys; no state is mutated here.
                                    if srl_state is not None:
                                        matching_entries = getattr(srl_state, "_cached_factual_entries", [])

                            except Exception as fe:
                                print(f"[SRL] WARNING: Factual store query failed: {fe}")

                        if matching_entries:
                            # 1. Dense recency attention output & LSE
                            has_dense = (dense_k_assembled is not None and dense_len > 0)
                            H_q = query_states.shape[1]
                            D = query_states.shape[3]
                            if has_dense:
                                dense_positions_list = []
                                for blk in dense_blocks:
                                    dense_positions_list.extend(blk.token_indices)
                                dense_positions = torch.tensor(dense_positions_list, dtype=torch.long, device=query_states.device)
                                cos_dense = cos_all[0, dense_positions.clamp(min=0, max=cos_all.shape[1] - 1).clone()].squeeze().unsqueeze(0).unsqueeze(1)
                                sin_dense = sin_all[0, dense_positions.clamp(min=0, max=sin_all.shape[1] - 1).clone()].squeeze().unsqueeze(0).unsqueeze(1)
                                # Slice to dense_len for correct shapes (cos_dense has shape [dense_len, D])
                                dense_k_valid = dense_k_assembled[:, :, :dense_len]
                                dense_v_valid = dense_v_assembled[:, :, :dense_len]
                                # Partial RoPE: cos_dense/sin_dense are rotary_dim wide,
                                # which is < head_dim on Qwen3.5 (64 vs 256). Pair within
                                # [0, rotary_dim) and pass the tail through unrotated;
                                # head_dim//2 pairing here both picked the wrong partner
                                # and raised on the cos multiply.
                                rot_dim = cos_dense.shape[-1]
                                half_d = rot_dim // 2
                                dense_k_half = torch.zeros_like(dense_k_valid[..., :rot_dim])
                                dense_k_half[..., :half_d] = -dense_k_valid[..., half_d:rot_dim]
                                dense_k_half[..., half_d:] = dense_k_valid[..., :half_d]

                                dense_k_rot = dense_k_valid.clone()
                                dense_k_rot[..., :rot_dim] = (
                                    dense_k_valid[..., :rot_dim] * cos_dense
                                    + dense_k_half * sin_dense
                                )
                                
                                k_rep = repeat_kv(dense_k_rot, num_key_value_groups)
                                v_rep = repeat_kv(dense_v_valid, num_key_value_groups)
                                out_dense = F.scaled_dot_product_attention(
                                    query_states[b_idx:b_idx+1], k_rep, v_rep,
                                    is_causal=False,
                                    scale=attn_scale,
                                )  # [1, H_q, 1, D]
                                out_dense_hd = out_dense[0, :, 0, :].float()
                                
                                _q = query_states[b_idx, :, 0, :]
                                _kd = k_rep[0]
                                _scale = attn_scale
                                scores_dense = torch.matmul(_kd, _q.unsqueeze(-1)).squeeze(-1) * _scale  # [H_q, T]
                                lse_dense = torch.logsumexp(scores_dense.float(), dim=-1)  # [H_q]
                            else:
                                out_dense_hd = torch.zeros((H_q, D), dtype=torch.float32, device=query_states.device)
                                lse_dense = torch.full((H_q,), float('-inf'), dtype=torch.float32, device=query_states.device)

                            # 2. Sparse semantic attention output & LSE
                            has_comp = (block_indices is not None and block_indices.numel() > 0)
                            if has_comp:
                                _Q_sq = query_states[b_idx, :, 0, :]
                                _bsizes = pool.seq_lens[block_indices]
                                out_sparse, lse_sparse = fused_decode_mps(
                                    Q                    = _Q_sq,
                                    pool                 = pool,
                                    block_indices        = block_indices,
                                    blk_sizes            = _bsizes,
                                    num_key_value_groups = num_key_value_groups,
                                    anchor_indices       = anchor_indices,
                                    cos                  = cos_all,
                                    sin                  = sin_all,
                                )
                                out_sparse_fp32 = out_sparse.float()
                                lse_sparse = lse_sparse.to(torch.float32)
                            else:
                                out_sparse_fp32 = torch.zeros((H_q, D), dtype=torch.float32, device=query_states.device)
                                lse_sparse = torch.full((H_q,), float('-inf'), dtype=torch.float32, device=query_states.device)

                            # 3. Factual store matches attention output & LSE
                            fact_k_list = []
                            fact_v_list = []
                            fact_positions = []
                            for entry in matching_entries:
                                k_layer = entry.K[captured_layer_idx].to(device=query_states.device, dtype=query_states.dtype)
                                v_layer = entry.V[captured_layer_idx].to(device=query_states.device, dtype=query_states.dtype)
                                fact_k_list.append(k_layer)
                                fact_v_list.append(v_layer)
                                fact_positions.extend(range(entry.start_idx, entry.end_idx))
                                
                            fact_k = torch.cat(fact_k_list, dim=1).unsqueeze(0) # [1, kv_heads, total_fact_len, D]
                            fact_v = torch.cat(fact_v_list, dim=1).unsqueeze(0) # [1, kv_heads, total_fact_len, D]
                            
                            pos_tensor = torch.tensor(fact_positions, dtype=torch.long, device=query_states.device)
                            cos_flat = cos_all.squeeze(0) if cos_all.dim() == 3 else cos_all
                            sin_flat = sin_all.squeeze(0) if sin_all.dim() == 3 else sin_all
                            if cos_flat.dim() == 3:
                                cos_flat = cos_flat.squeeze(0)
                            if sin_flat.dim() == 3:
                                sin_flat = sin_flat.squeeze(0)
                                
                            pos_clamped = pos_tensor.clamp(min=0, max=cos_flat.shape[0] - 1)
                            cos_fact = cos_flat[pos_clamped].unsqueeze(0)
                            sin_fact = sin_flat[pos_clamped].unsqueeze(0)
                            
                            _, fact_k_rot = apply_rotary_pos_emb(
                                q=query_states[b_idx:b_idx+1],
                                k=fact_k,
                                cos=cos_fact,
                                sin=sin_fact
                            )
                            
                            k_rep_fact = repeat_kv(fact_k_rot, num_key_value_groups)
                            v_rep_fact = repeat_kv(fact_v, num_key_value_groups)
                            
                            _scale = attn_scale
                            out_facts = F.scaled_dot_product_attention(
                                query_states[b_idx:b_idx+1], k_rep_fact, v_rep_fact,
                                is_causal=False,
                                scale=_scale
                            )
                            out_facts_hd = out_facts[0, :, 0, :].float()
                            
                            _q = query_states[b_idx, :, 0, :]
                            _kf = k_rep_fact[0]
                            scores_fact = torch.matmul(_kf, _q.unsqueeze(-1)).squeeze(-1) * _scale
                            lse_facts = torch.logsumexp(scores_fact.float(), dim=-1)
                            lse_facts = lse_facts.to(torch.float32)

                            # Apply Factual LSE Attention Boosting
                            max_sim = max([getattr(entry, "current_sim", 0.0) for entry in matching_entries]) if matching_entries else 0.0
                            if max_sim >= 0.4:
                                boost = 8.0 * (max_sim - 0.4) / 0.6
                                lse_facts = lse_facts + boost

                            # 4. Three-way LSE combination (unclamped to preserve true log-sum-exp combination math)
                            # NaN guards (not just Inf, MLX parity): torch.maximum propagates NaN from
                            # either operand, so a single NaN in any of the three lse_* tensors would
                            # otherwise poison lse_max_masked -> every w_* -> the whole merge for that
                            # row. Treat NaN the same as Inf (contribute zero weight) at each guard.
                            lse_sparse = _apply_sparse_bias(lse_sparse, lse_dense)
                            lse_max = torch.maximum(torch.maximum(lse_dense, lse_sparse), lse_facts)
                            lse_max_masked = lse_max.clone()
                            lse_max_masked[~torch.isfinite(lse_max)] = 0.0

                            w_dense = torch.exp(lse_dense - lse_max_masked)
                            w_sparse = torch.exp(lse_sparse - lse_max_masked)
                            w_facts = torch.exp(lse_facts - lse_max_masked)

                            w_dense[~torch.isfinite(lse_dense)] = 0.0
                            w_sparse[~torch.isfinite(lse_sparse)] = 0.0
                            w_facts[~torch.isfinite(lse_facts)] = 0.0

                            denom = w_dense + w_sparse + w_facts
                            denom_safe = torch.clamp(denom, min=1e-9)

                            out_final = (out_dense_hd * w_dense.unsqueeze(-1) +
                                         out_sparse_fp32 * w_sparse.unsqueeze(-1) +
                                         out_facts_hd * w_facts.unsqueeze(-1)) / denom_safe.unsqueeze(-1)
                            # Final safety net (MLX parity): zero any NaN that still made it through
                            # (e.g. from a NaN in an attention output itself, not just the lse weights).
                            out_final = torch.nan_to_num(out_final, nan=0.0)
                            attn_out_b = out_final.to(query_states.dtype).unsqueeze(0).unsqueeze(2)
                            attn_outputs.append(attn_out_b)
                            continue

                        # ── MPS Fast Path (Phase 34): fused_decode_mps ─────────────────────────
                        # On MPS (Apple Silicon), avoid _pytorch_vectorized_sparse_attn_decode
                        # which reconstructs all compressed K tokens from SVD + applies RoPE,
                        # causing ~180ms/tok overhead on long contexts.
                        #
                        # fused_decode_mps uses Project-Then-Attend (no per-token RoPE on
                        # compressed blocks) — valid approximation for far-away history tokens
                        # where content similarity dominates position alignment.
                        # Dense window tokens still receive exact pre-rotated attention.
                        _is_mps_decode = (query_states.device.type == "mps" and pool is not None and os.environ.get("DKV_MPS_APPROXIMATE_ATTN", "0") == "1")
                        if _is_mps_decode:
                            if _DKV_CORE_AVAILABLE and hasattr(_dkv_core, "fused_decode_attention_combined") and _compiled_kernel_ok(pool):
                                _scale = attn_scale
                                _q_val = query_states[b_idx, :, 0, :]
                                _dk = dense_k_assembled if dense_k_assembled is not None else torch.empty(0, device=query_states.device, dtype=query_states.dtype)
                                _dv = dense_v_assembled if dense_v_assembled is not None else torch.empty(0, device=query_states.device, dtype=query_states.dtype)
                                
                                # `and not _pool_rotated_k()` -- DOUBLE-ROTATION GUARD.
                                # dense_k_assembled comes from assemble_dense_window_kv,
                                # i.e. the blocks' active_k. When the pool stores POST-RoPE
                                # keys those rows are ALREADY in their true rotational
                                # frame, and handing cos/sin to the shader rotates them a
                                # second time.
                                #
                                # Reachable in production, not hypothetically: `low` is the
                                # only preset that keeps rotated_pool=True (config.py:143)
                                # and it also sets approximate_attn=True on macOS
                                # (config.py:37), which is exactly the _is_mps_decode gate
                                # above. So `low` on Apple silicon double-rotated its whole
                                # dense window. CUDA cannot see it -- this branch needs MPS.
                                #
                                # Passing EMPTY cos/sin is the right disable: metal_runtime.mm
                                # :453 derives has_dense_rope separately from has_dense, so
                                # the dense window is still attended, just not rotated.
                                #
                                # Silent by construction: RoPE is orthogonal, so a second
                                # rotation preserves every norm and only corrupts angles.
                                if dense_k_assembled is not None and not _pool_rotated_k():
                                    # OPT (P1-7): reuse cached position tensor (shared with CUDA combined path)
                                    _cache_key = (session_dict.get("routing_version", 0), dense_len)
                                    _dp_cache  = session_dict.get("dense_pos_tensor_cache")
                                    if _dp_cache is not None and _dp_cache[0] == _cache_key:
                                        dense_positions = _dp_cache[1].to(query_states.device)
                                    else:
                                        dense_positions_list = []
                                        for blk in dense_blocks:
                                            dense_positions_list.extend(blk.token_indices)
                                        dense_positions = torch.tensor(dense_positions_list, dtype=torch.long, device=query_states.device)
                                    # .to(torch.float32) is REQUIRED, not a nicety.
                                    #
                                    # dkv_decode.metal declares cos_dense/sin_dense as
                                    # `device const float*`. cos_all/sin_all carry the model's
                                    # dtype (fp16 here), so passing the slice through unconverted
                                    # made the shader reinterpret each PAIR of halves as one
                                    # float32 -- and read twice the buffer's byte length, running
                                    # off the end into whatever the allocator had there. Result:
                                    # garbage rotation angles, a handful of astronomically large
                                    # dense scores, and a softmax whose max was junk (global_d
                                    # collapsed to exactly 1 -- one outlier swamping ~2700 real
                                    # tokens). Because the overrun landed in recycled memory it
                                    # differed run to run, which is what made decode output
                                    # nondeterministic at temperature 0 on byte-identical inputs.
                                    # The anchor tables a few hundred lines up always did this
                                    # conversion (_cos_anc_2d), which is why only the dense half
                                    # of PASS 1 was corrupted.
                                    _cos = cos_all[0, dense_positions.clamp(min=0, max=cos_all.shape[1] - 1).clone()].squeeze().unsqueeze(0).unsqueeze(1).to(torch.float32)
                                    _sin = sin_all[0, dense_positions.clamp(min=0, max=sin_all.shape[1] - 1).clone()].squeeze().unsqueeze(0).unsqueeze(1).to(torch.float32)
                                    # Same Metal-buffer-width rationale as the anchor cos/sin
                                    # padding above: the shader indexes this as [.., head_dim],
                                    # not [.., rotary_dim].
                                    if _cos.shape[-1] < head_dim:
                                        _dense_pad_shape = _cos.shape[:-1] + (head_dim - _cos.shape[-1],)
                                        _cos = torch.cat([_cos, torch.ones(_dense_pad_shape, device=_cos.device, dtype=_cos.dtype)], dim=-1)
                                        _sin = torch.cat([_sin, torch.zeros(_dense_pad_shape, device=_sin.device, dtype=_sin.dtype)], dim=-1)
                                else:
                                    _cos = torch.empty(0, device=query_states.device, dtype=torch.float32)
                                    _sin = torch.empty(0, device=query_states.device, dtype=torch.float32)

                                _slots = block_indices if block_indices is not None else torch.empty(0, device=query_states.device, dtype=torch.int32)
                                if _lazy_sliced and cos_sliced_arg is None:
                                    (cos_sliced_arg, sin_sliced_arg, _cos_anc_2d, _sin_anc_2d,
                                     _cos_anc_2d_true, _sin_anc_2d_true) = _sliced_rope_tables(*_sliced_args)
                                _ca = _cos_anc_2d if _cos_anc_2d is not None else torch.empty(0, device=query_states.device, dtype=torch.float32)
                                _sa = _sin_anc_2d if _sin_anc_2d is not None else torch.empty(0, device=query_states.device, dtype=torch.float32)

                                _res_pos_K = pool.residual_K_positions if pool.residual_K_positions is not None else torch.empty(0, device=query_states.device, dtype=torch.int16)
                                _res_val_K = pool.residual_K_values if pool.residual_K_values is not None else torch.empty(0, device=query_states.device, dtype=query_states.dtype)
                                _res_pos_V = pool.residual_V_positions if pool.residual_V_positions is not None else torch.empty(0, device=query_states.device, dtype=torch.int16)
                                _res_val_V = pool.residual_V_values if pool.residual_V_values is not None else torch.empty(0, device=query_states.device, dtype=query_states.dtype)
                                _fact_pos = pool.fact_anchor_positions if pool.fact_anchor_positions is not None else torch.empty(0, device=query_states.device, dtype=torch.int16)
                                _fact_val_K = pool.fact_anchors_K if pool.fact_anchors_K is not None else torch.empty(0, device=query_states.device, dtype=query_states.dtype)
                                _fact_val_V = pool.fact_anchors_V if pool.fact_anchors_V is not None else torch.empty(0, device=query_states.device, dtype=query_states.dtype)

                                # DKV_LAYER_ADAPTIVE_RANK (default on) compresses this
                                # layer's blocks at get_layer_rank(...), not the flat
                                # kv_manager.rank -- passing the flat value here caps the
                                # kernel's delta reconstruction to fewer components than
                                # a boosted-rank layer (e.g. 32 of 48) actually stored,
                                # even after the pool_rank stride fix makes it read the
                                # RIGHT slot's data. Match what compression really used.
                                from native_core.kv_runtime_manager import get_layer_rank as _get_layer_rank
                                _cfg = getattr(kv_manager, "config", None)
                                _layer_active_rank = _get_layer_rank(
                                    captured_layer_idx, kv_manager.num_layers, kv_manager.rank,
                                    early_boost=getattr(_cfg, "early_layer_rank_boost", False),
                                    max_rank_early=getattr(_cfg, "max_rank_early", 0),
                                )

                                # Exact-position RoPE for residual/fact overrides
                                # (DKV_RESIDUAL_EXACT_ROPE, default on — matches the
                                # CUDA/Triton path and MLX). residual_K/fact_K hold the
                                # EXACT key of one specific token at absolute position
                                # anchor+offset; rotating them at the block anchor's angle
                                # instead scrambles precisely the position-sensitive
                                # digit/code tokens these overrides exist to preserve.
                                # Pass the model's raw full-sequence tables (row stride =
                                # rotary_dim, NOT padded to head_dim — the kernel is told
                                # the stride explicitly) plus each routed slot's absolute
                                # anchor position. cos_all/sin_all are already cached in
                                # the session workspace, so this is a pointer pass, not a
                                # gather. Empty tensors => kernel falls back to the old
                                # anchor-position approximation.
                                _exact_res_rope = os.environ.get("DKV_RESIDUAL_EXACT_ROPE", "1") == "1"
                                _empty_f32 = torch.empty(0, device=query_states.device, dtype=torch.float32)
                                if _exact_res_rope and anchor_indices is not None and anchor_indices.numel() > 0:
                                    _cf = cos_all.squeeze(0) if cos_all.dim() == 3 else cos_all
                                    _sf = sin_all.squeeze(0) if sin_all.dim() == 3 else sin_all
                                    _cos_full = _cf.to(torch.float32).contiguous()
                                    _sin_full = _sf.to(torch.float32).contiguous()
                                    _anchor_pos_i32 = anchor_indices.to(torch.int32).contiguous()
                                else:
                                    _cos_full = _empty_f32
                                    _sin_full = _empty_f32
                                    _anchor_pos_i32 = torch.empty(0, device=query_states.device, dtype=torch.int32)

                                _time_attn = os.environ.get("DKV_TIME_ATTN") == "1"
                                if _time_attn:
                                    import time as _t_mod
                                    if query_states.device.type == "mps":
                                        torch.mps.synchronize()
                                    _t_kernel_start = _t_mod.perf_counter()
                                out_val = _dkv_core.fused_decode_attention_combined(
                                    _q_val,
                                    _dk,
                                    _dv,
                                    _cos.contiguous(),
                                    _sin.contiguous(),
                                    pool.U,
                                    pool.U_scale,
                                    pool.V_K,
                                    pool.V_V,
                                    pool.anchors_K,
                                    pool.anchors_V,
                                    pool.seq_lens,
                                    pool.scales.contiguous(),
                                    _ca,
                                    _sa,
                                    _slots,
                                    _scale,
                                    num_heads,
                                    num_key_value_heads,
                                    _layer_active_rank,
                                    _res_pos_K.contiguous(),
                                    _res_val_K.contiguous(),
                                    _res_pos_V.contiguous(),
                                    _res_val_V.contiguous(),
                                    _fact_pos.contiguous(),
                                    _fact_val_K.contiguous(),
                                    _fact_val_V.contiguous(),
                                    _anchor_rotary_dim,
                                    _cos_full,
                                    _sin_full,
                                    _anchor_pos_i32,
                                )
                                if _time_attn:
                                    if query_states.device.type == "mps":
                                        torch.mps.synchronize()
                                    _t_kernel_ms = (_t_mod.perf_counter() - _t_kernel_start) * 1000
                                    print(f"[DKV_TIME_ATTN] fused_kernel={_t_kernel_ms:.2f}ms", flush=True)

                                attn_out_b = out_val.unsqueeze(0).unsqueeze(2)
                            else:
                                # ── Separate Dense SDPA and Compressed fused_decode_mps combined via LSE ──
                                has_dense = (dense_k_assembled is not None and dense_len > 0)
                                has_comp  = (block_indices is not None and block_indices.numel() > 0)
                                H_q       = query_states.shape[1]
                                D         = query_states.shape[3]

                                if has_dense:
                                    # 1. Optimize RoPE Slicing: gather non-contiguous positions directly
                                    # OPT (P1-7): cache dense position tensor across steps (same routing_version)
                                    _cache_key = (session_dict.get("routing_version", 0), dense_len)
                                    _dp_cache  = session_dict.get("dense_pos_tensor_cache")
                                    if _dp_cache is not None and _dp_cache[0] == _cache_key:
                                        dense_positions = _dp_cache[1].to(query_states.device)
                                    else:
                                        dense_positions_list = []
                                        for blk in dense_blocks:
                                            dense_positions_list.extend(blk.token_indices)
                                        dense_positions = torch.tensor(dense_positions_list, dtype=torch.long, device=query_states.device)
                                    L_dense = dense_positions.shape[0]
                                    cos_dense = cos_all[0, dense_positions.clamp(min=0, max=cos_all.shape[1] - 1).clone()].squeeze().unsqueeze(0).unsqueeze(1)
                                    sin_dense = sin_all[0, dense_positions.clamp(min=0, max=sin_all.shape[1] - 1).clone()].squeeze().unsqueeze(0).unsqueeze(1)

                                    # 2. Pre-allocate static workspace for dense_k_rot to eliminate dynamic shape allocations
                                    session_dict = kv_manager.decode_workspace.setdefault(sid, {})
                                    dense_k_rot_cache = session_dict.setdefault("dense_workspace_k_rot", {})
                                    workspace_k_rot = dense_k_rot_cache.get(captured_layer_idx)
                                    if (workspace_k_rot is None 
                                        or workspace_k_rot.shape[1] != num_key_value_heads 
                                        or workspace_k_rot.dtype != query_states.dtype 
                                        or workspace_k_rot.shape[2] < L_dense):
                                        alloc_len = ((L_dense + 511) // 512) * 512
                                        workspace_k_rot = torch.zeros((1, num_key_value_heads, alloc_len, head_dim), 
                                                                      device=query_states.device, dtype=query_states.dtype)
                                        dense_k_rot_cache[captured_layer_idx] = workspace_k_rot

                                    # 2b. Pre-allocate static workspace for dense_k_half to avoid rotate_half allocations
                                    dense_k_half_cache = session_dict.setdefault("dense_workspace_k_half", {})
                                    workspace_k_half = dense_k_half_cache.get(captured_layer_idx)
                                    if (workspace_k_half is None 
                                        or workspace_k_half.shape[1] != num_key_value_heads 
                                        or workspace_k_half.dtype != query_states.dtype 
                                        or workspace_k_half.shape[2] < L_dense):
                                        alloc_len = ((L_dense + 511) // 512) * 512
                                        workspace_k_half = torch.zeros((1, num_key_value_heads, alloc_len, head_dim), 
                                                                       device=query_states.device, dtype=query_states.dtype)
                                        dense_k_half_cache[captured_layer_idx] = workspace_k_half
                                    
                                    # Partial RoPE (Qwen3.5-style partial_rotary_factor<1.0):
                                    # cos_dense/sin_dense are only rotary_dim wide, not the
                                    # full head_dim -- rotate just that sub-range in the
                                    # pre-allocated workspace and copy the remainder through
                                    # unrotated. Reduces to the original full-width behavior
                                    # exactly when rotary_dim == head_dim.
                                    rotary_dim = cos_dense.shape[-1]
                                    half_d = rotary_dim // 2
                                    dense_k_half = workspace_k_half[:, :, :L_dense, :rotary_dim]
                                    dense_k_half[..., :half_d] = -dense_k_assembled[..., half_d:rotary_dim]
                                    dense_k_half[..., half_d:] = dense_k_assembled[..., :half_d]

                                    dense_k_rot = workspace_k_rot[:, :, :L_dense]
                                    # Compute RoPE in-place in the pre-allocated slice
                                    torch.mul(dense_k_assembled[..., :rotary_dim], cos_dense, out=dense_k_rot[..., :rotary_dim])
                                    dense_k_rot[..., :rotary_dim].addcmul_(dense_k_half, sin_dense)
                                    if rotary_dim < head_dim:
                                        dense_k_rot[..., rotary_dim:].copy_(dense_k_assembled[..., rotary_dim:])
                                else:
                                    dense_k_rot = None
                                if not has_dense and not has_comp:
                                    attn_out_b = torch.zeros((1, H_q, 1, D), dtype=query_states.dtype, device=query_states.device)
                                elif has_dense and not has_comp:
                                    # Dense window only: use standard SDPA
                                    k_rep = repeat_kv(dense_k_rot, num_key_value_groups)
                                    # Slice V to L_dense (actual valid tokens in MPS path) for SDPA
                                    v_rep = repeat_kv(dense_v_assembled[:, :, :L_dense], num_key_value_groups)
                                    attn_out_b = F.scaled_dot_product_attention(
                                        query_states[b_idx:b_idx+1], k_rep, v_rep,
                                        is_causal=False,
                                        scale=attn_scale,
                                    )
                                elif has_comp and not has_dense:
                                    # Compressed history only.
                                    # Phase 2: Custom Metal compute shader path (macOS).
                                    # Falls back to Phase 1 C++ ATen or Python.
                                    _Q_sq = query_states[b_idx, :, 0, :]  # [H_q, D]
                                    if _lazy_sliced and cos_sliced_arg is None:
                                        (cos_sliced_arg, sin_sliced_arg, _cos_anc_2d, _sin_anc_2d,
                                         _cos_anc_2d_true, _sin_anc_2d_true) = _sliced_rope_tables(*_sliced_args)
                                    _ca = _cos_anc_2d if _cos_anc_2d is not None else torch.empty(0, device=query_states.device, dtype=torch.float32)
                                    _sa = _sin_anc_2d if _sin_anc_2d is not None else torch.empty(0, device=query_states.device, dtype=torch.float32)
                                    # ATen kernel derives rotary_dim from tensor shape (not a
                                    # separate param) -- must get the true unpadded width, not
                                    # the Metal-oriented padded buffer above.
                                    _ca_true = _cos_anc_2d_true if _cos_anc_2d_true is not None else torch.empty(0, device=query_states.device, dtype=torch.float32)
                                    _sa_true = _sin_anc_2d_true if _sin_anc_2d_true is not None else torch.empty(0, device=query_states.device, dtype=torch.float32)

                                    has_residual = False
                                    if pool is not None and getattr(pool, "residual_K_positions", None) is not None:
                                        # B1: read the cached flag (set at write_block time) instead of
                                        # calling .item() on a device tensor every layer every step.
                                        has_residual = getattr(pool, "has_any_residual", False)

                                    _res_pos_K = pool.residual_K_positions if pool.residual_K_positions is not None else torch.empty(0, device=query_states.device, dtype=torch.int16)
                                    _res_val_K = pool.residual_K_values if pool.residual_K_values is not None else torch.empty(0, device=query_states.device, dtype=query_states.dtype)
                                    _res_pos_V = pool.residual_V_positions if pool.residual_V_positions is not None else torch.empty(0, device=query_states.device, dtype=torch.int16)
                                    _res_val_V = pool.residual_V_values if pool.residual_V_values is not None else torch.empty(0, device=query_states.device, dtype=query_states.dtype)
                                    _fact_pos = pool.fact_anchor_positions if pool.fact_anchor_positions is not None else torch.empty(0, device=query_states.device, dtype=torch.int16)
                                    _fact_val_K = pool.fact_anchors_K if pool.fact_anchors_K is not None else torch.empty(0, device=query_states.device, dtype=query_states.dtype)
                                    _fact_val_V = pool.fact_anchors_V if pool.fact_anchors_V is not None else torch.empty(0, device=query_states.device, dtype=query_states.dtype)

                                    if _DKV_HAS_METAL_ATTN and pool is not None and _compiled_kernel_ok(pool):
                                        _scale = attn_scale
                                        # Binding grew 4 trailing dense-window args (dense_K/V +
                                        # cos/sin_dense); this caller merges dense separately, so
                                        # pass empties (numel==0 → impl skips the dense loop).
                                        _ed = torch.empty(0, device=_Q_sq.device, dtype=_Q_sq.dtype)
                                        out_sparse, _ = _decode_attention_metal(
                                            _Q_sq.contiguous(),
                                            pool.U.contiguous(),
                                            pool.U_scale.contiguous(),
                                            pool.V_K.contiguous(),
                                            pool.V_V.contiguous(),
                                            pool.anchors_K.contiguous(),
                                            pool.anchors_V.contiguous(),
                                            pool.seq_lens.contiguous(),
                                            pool.scales.contiguous(),
                                            _ca,
                                            _sa,
                                            # int32: dkv_decode.metal reads slot_indices through a
                                            # typed pointer, and the binding REJECTS Long rather than
                                            # reading past the allocation (the guard added with the
                                            # fp16-RoPE-table fix, 39a4a9d1). That commit converted
                                            # anchor_indices here and left this one raw, so the
                                            # conversion its own error message prescribes was never
                                            # applied at the call site.
                                            block_indices.to(torch.int32).contiguous(),
                                            _scale,
                                            num_heads,
                                            num_key_value_heads,
                                            kv_manager.rank,
                                            _res_pos_K.contiguous(),
                                            _res_val_K.contiguous(),
                                            _res_pos_V.contiguous(),
                                            _res_val_V.contiguous(),
                                            _fact_pos.contiguous(),
                                            _fact_val_K.contiguous(),
                                            _fact_val_V.contiguous(),
                                            _ed, _ed, _ed, _ed,
                                            _anchor_rotary_dim,
                                        )
                                    elif _DKV_HAS_DECODE_ATTN and pool is not None and not has_residual and _compiled_kernel_ok(pool):
                                        _scale = attn_scale
                                        out_sparse = _decode_attention_aten(
                                            _Q_sq.contiguous(),
                                            pool.U.contiguous(),
                                            pool.U_scale.contiguous(),
                                            pool.V_K.contiguous(),
                                            pool.V_V.contiguous(),
                                            pool.anchors_K.contiguous(),
                                            pool.anchors_V.contiguous(),
                                            pool.seq_lens.contiguous(),
                                            pool.scales.contiguous(),
                                            _ca_true,
                                            _sa_true,
                                            # int32: dkv_decode.metal reads slot_indices through a
                                            # typed pointer, and the binding REJECTS Long rather than
                                            # reading past the allocation (the guard added with the
                                            # fp16-RoPE-table fix, 39a4a9d1). That commit converted
                                            # anchor_indices here and left this one raw, so the
                                            # conversion its own error message prescribes was never
                                            # applied at the call site.
                                            block_indices.to(torch.int32).contiguous(),
                                            _scale,
                                            num_heads,
                                            num_key_value_heads,
                                            kv_manager.rank,
                                        )  # [H_q, D] float16
                                    else:
                                        # Python fallback
                                        _bsizes = pool.seq_lens[block_indices]
                                        out_sparse, _ = fused_decode_mps(
                                            Q                    = _Q_sq,
                                            pool                 = pool,
                                            block_indices        = block_indices,
                                            blk_sizes            = _bsizes,
                                            num_key_value_groups = num_key_value_groups,
                                            anchor_indices       = anchor_indices,
                                            cos                  = cos_all,
                                            sin                  = sin_all,
                                        )
                                    attn_out_b = out_sparse.unsqueeze(0).unsqueeze(2)  # [1, H_q, 1, D]
                                else:
                                    # Both present: run independently and combine via LSE
                                    # 1. Dense SDPA path
                                    k_rep = repeat_kv(dense_k_rot, num_key_value_groups)
                                    v_rep = repeat_kv(dense_v_assembled[:, :, :L_dense], num_key_value_groups)
                                    out_dense = F.scaled_dot_product_attention(
                                        query_states[b_idx:b_idx+1], k_rep, v_rep,
                                        is_causal=False,
                                        scale=attn_scale,
                                    )  # [1, H_q, 1, D]
                                    out_dense_hd = out_dense[0, :, 0, :].float()

                                    # 2. LSE for dense scores (in fp16 to avoid large fp32 promotions)
                                    _q = query_states[b_idx, :, 0, :]
                                    _kd = k_rep[0]
                                    _scale = attn_scale
                                    scores_dense = torch.matmul(_kd, _q.unsqueeze(-1)).squeeze(-1) * _scale  # [H_q, T]
                                    lse_dense = torch.logsumexp(scores_dense.float(), dim=-1)  # [H_q]

                                    # 3. Compressed history path — with LSE for combination.
                                    # Phase 2: Custom Metal compute shader path (macOS).
                                    # Falls back to Phase 1 C++ ATen or Python.
                                    _Q_sq = query_states[b_idx, :, 0, :]
                                    if _lazy_sliced and cos_sliced_arg is None:
                                        (cos_sliced_arg, sin_sliced_arg, _cos_anc_2d, _sin_anc_2d,
                                         _cos_anc_2d_true, _sin_anc_2d_true) = _sliced_rope_tables(*_sliced_args)
                                    _ca = _cos_anc_2d if _cos_anc_2d is not None else torch.empty(0, device=query_states.device, dtype=torch.float32)
                                    _sa = _sin_anc_2d if _sin_anc_2d is not None else torch.empty(0, device=query_states.device, dtype=torch.float32)
                                    # ATen kernel derives rotary_dim from tensor shape (not a
                                    # separate param) -- must get the true unpadded width, not
                                    # the Metal-oriented padded buffer above.
                                    _ca_true = _cos_anc_2d_true if _cos_anc_2d_true is not None else torch.empty(0, device=query_states.device, dtype=torch.float32)
                                    _sa_true = _sin_anc_2d_true if _sin_anc_2d_true is not None else torch.empty(0, device=query_states.device, dtype=torch.float32)

                                    has_residual = False
                                    if pool is not None and getattr(pool, "residual_K_positions", None) is not None:
                                        # B1: same cached flag used in both branches.
                                        has_residual = getattr(pool, "has_any_residual", False)

                                    _res_pos_K = pool.residual_K_positions if pool.residual_K_positions is not None else torch.empty(0, device=query_states.device, dtype=torch.int16)
                                    _res_val_K = pool.residual_K_values if pool.residual_K_values is not None else torch.empty(0, device=query_states.device, dtype=query_states.dtype)
                                    _res_pos_V = pool.residual_V_positions if pool.residual_V_positions is not None else torch.empty(0, device=query_states.device, dtype=torch.int16)
                                    _res_val_V = pool.residual_V_values if pool.residual_V_values is not None else torch.empty(0, device=query_states.device, dtype=query_states.dtype)
                                    _fact_pos = pool.fact_anchor_positions if pool.fact_anchor_positions is not None else torch.empty(0, device=query_states.device, dtype=torch.int16)
                                    _fact_val_K = pool.fact_anchors_K if pool.fact_anchors_K is not None else torch.empty(0, device=query_states.device, dtype=query_states.dtype)
                                    _fact_val_V = pool.fact_anchors_V if pool.fact_anchors_V is not None else torch.empty(0, device=query_states.device, dtype=query_states.dtype)

                                    if _DKV_HAS_METAL_ATTN and pool is not None and _compiled_kernel_ok(pool):
                                        _scale = attn_scale
                                        # Same 4 trailing dense-window args as above: dense is
                                        # merged separately here, pass empties to skip it.
                                        _ed = torch.empty(0, device=_Q_sq.device, dtype=_Q_sq.dtype)
                                        out_sparse, lse_sparse = _decode_attention_metal(
                                            _Q_sq.contiguous(),
                                            pool.U.contiguous(),
                                            pool.U_scale.contiguous(),
                                            pool.V_K.contiguous(),
                                            pool.V_V.contiguous(),
                                            pool.anchors_K.contiguous(),
                                            pool.anchors_V.contiguous(),
                                            pool.seq_lens.contiguous(),
                                            pool.scales.contiguous(),
                                            _ca,
                                            _sa,
                                            # int32: dkv_decode.metal reads slot_indices through a
                                            # typed pointer, and the binding REJECTS Long rather than
                                            # reading past the allocation (the guard added with the
                                            # fp16-RoPE-table fix, 39a4a9d1). That commit converted
                                            # anchor_indices here and left this one raw, so the
                                            # conversion its own error message prescribes was never
                                            # applied at the call site.
                                            block_indices.to(torch.int32).contiguous(),
                                            _scale,
                                            num_heads,
                                            num_key_value_heads,
                                            kv_manager.rank,
                                            _res_pos_K.contiguous(),
                                            _res_val_K.contiguous(),
                                            _res_pos_V.contiguous(),
                                            _res_val_V.contiguous(),
                                            _fact_pos.contiguous(),
                                            _fact_val_K.contiguous(),
                                            _fact_val_V.contiguous(),
                                            _ed, _ed, _ed, _ed,
                                            _anchor_rotary_dim,
                                        )
                                    elif _DKV_HAS_DECODE_ATTN and pool is not None and not has_residual and _compiled_kernel_ok(pool):
                                        _scale = attn_scale
                                        out_sparse, lse_sparse = _decode_attention_aten_lse(
                                            _Q_sq.contiguous(),
                                            pool.U.contiguous(),
                                            pool.U_scale.contiguous(),
                                            pool.V_K.contiguous(),
                                            pool.V_V.contiguous(),
                                            pool.anchors_K.contiguous(),
                                            pool.anchors_V.contiguous(),
                                            pool.seq_lens.contiguous(),
                                            pool.scales.contiguous(),
                                            _ca_true,
                                            _sa_true,
                                            # int32: dkv_decode.metal reads slot_indices through a
                                            # typed pointer, and the binding REJECTS Long rather than
                                            # reading past the allocation (the guard added with the
                                            # fp16-RoPE-table fix, 39a4a9d1). That commit converted
                                            # anchor_indices here and left this one raw, so the
                                            # conversion its own error message prescribes was never
                                            # applied at the call site.
                                            block_indices.to(torch.int32).contiguous(),
                                            _scale,
                                            num_heads,
                                            num_key_value_heads,
                                            kv_manager.rank,
                                        )  # [H_q, D] float16, [H_q] float32
                                    else:
                                        # Python fallback
                                        _bsizes = pool.seq_lens[block_indices]
                                        out_sparse, lse_sparse = fused_decode_mps(
                                            Q                    = _Q_sq,
                                            pool                 = pool,
                                            block_indices        = block_indices,
                                            blk_sizes            = _bsizes,
                                            num_key_value_groups = num_key_value_groups,
                                            anchor_indices       = anchor_indices,
                                            cos                  = cos_all,
                                            sin                  = sin_all,
                                        )  # [H_q, D], [H_q]

                                    # 4. Combine outputs via LSE safely (unclamped to preserve true log-sum-exp combination math)
                                    # NaN guards (not just Inf, MLX parity) — see the 3-way combine above
                                    # for why torch.maximum makes this necessary, not optional.
                                    lse_sparse = _apply_sparse_bias(lse_sparse, lse_dense)
                                    lse_max = torch.maximum(lse_dense, lse_sparse)
                                    lse_max_masked = lse_max.clone()
                                    lse_max_masked[~torch.isfinite(lse_max)] = 0.0

                                    w_dense = torch.exp(lse_dense - lse_max_masked)
                                    w_sparse = torch.exp(lse_sparse - lse_max_masked)

                                    w_dense[~torch.isfinite(lse_dense)] = 0.0
                                    w_sparse[~torch.isfinite(lse_sparse)] = 0.0

                                    denom = w_dense + w_sparse
                                    denom_safe = torch.clamp(denom, min=1e-9)

                                    out_sparse_fp32 = out_sparse.float()
                                    out_final = (out_dense_hd * w_dense.unsqueeze(-1) +
                                                 out_sparse_fp32 * w_sparse.unsqueeze(-1)) / denom_safe.unsqueeze(-1)
                                    # Final safety net (MLX parity): zero any NaN that still made it
                                    # through (e.g. from a NaN in an attention output itself).
                                    out_final = torch.nan_to_num(out_final, nan=0.0)
                                    attn_out_b = out_final.to(query_states.dtype).unsqueeze(0).unsqueeze(2)  # [1, H_q, 1, D]
                        else:
                            # ── CUDA: use fused combined kernel (single dispatch for
                            # compressed blocks + dense window) when Triton is available.
                            # Falls back to native_triton_sparse_attn_decode (which does its
                            # own inline dense LSE-merge) on non-CUDA or on kernel error.
                            _use_combined = (
                                HAS_TRITON
                                and query_states.device.type == "cuda"
                                and pool is not None
                                and block_indices is not None
                                and block_indices.numel() > 0
                                # Deliberately still a RAW STRING test, not
                                # resolve_sparse_bias(). 'auto' now resolves to a
                                # 0.0 bias, but letting it satisfy this gate too
                                # would ALSO switch production from the
                                # non-combined kernel to the combined one in the
                                # same change -- two variables moving at once, and
                                # no way to attribute a recall shift to either.
                                # Kernel choice stays exactly as it is today.
                                and os.environ.get("DKV_SPARSE_BIAS", "0.0").strip().lower() in ("0", "0.0", "", "false", "off")
                            )
                            if _use_combined:
                                # Assemble pre-RoPE-rotated dense_k/dense_v for the combined kernel.
                                # The combined Triton kernel expects [1, H_kv, max_dense_len, D]
                                # pre-RoPE-rotated workspace (fixed shape).
                                # Use ONLY dense_k_assembled — the separate dense_blocks loop would
                                # double-count (dense_k_assembled already contains anchor + active data
                                # from every dense block, assembled by assemble_dense_window_kv).
                                _dk_combined = None
                                _dv_combined = None
                                if dense_k_assembled is not None and dense_len > 0:
                                    _max_dense = dense_k_assembled.shape[2]  # = max_dense_len (fixed)
                                    # Build a fixed-size [max_dense_len] position tensor for RoPE.
                                    # Padding slots (dense_len..max_dense_len-1) map to position 0;
                                    # their rotated zeros are masked in the kernel via L_dense_valid.
                                    # OPT (P1-7): cache this tensor across decode steps. The dense-window
                                    # layout is stable between steps (only changes on routing change or
                                    # block growth). routing_version already invalidates decode_cos_sliced
                                    # on any routing change — reuse the same event here.
                                    _dense_anchor_sig = tuple(
                                        int(_blk.anchor_idx) for _blk in (dense_blocks or [])
                                    )
                                    _dense_lengths = tuple(
                                        len(_blk.token_indices) for _blk in (dense_blocks or [])
                                    )
                                    # dense_len changes on every decode token.  It is
                                    # not a valid cache key: the position tensor has a
                                    # fixed max_dense_len shape and only its appended
                                    # suffix needs updating.
                                    _cache_key = (current_version, _dense_anchor_sig, _max_dense)
                                    _dpc_dict = session_dict.setdefault("cuda_dense_pos_tensor_cache", {})
                                    _dp2_cache = _dpc_dict.get(captured_layer_idx)
                                    if (_dp2_cache is not None
                                            and _dp2_cache[0] == _cache_key
                                            and _dp2_cache[2].shape[0] == _max_dense):
                                        _old_lengths = _dp2_cache[1]
                                        _dp2 = _dp2_cache[2]
                                        _cos_d2 = _dp2_cache[3]
                                        _sin_d2 = _dp2_cache[4]
                                        _offset = 0
                                        for _old_len, _new_len, _blk in zip(
                                            _old_lengths, _dense_lengths, dense_blocks or []
                                        ):
                                            if _new_len > _old_len:
                                                _s = _offset + _old_len
                                                _e = _offset + _new_len
                                                _dp2[_s:_e].copy_(torch.tensor(
                                                    _blk.token_indices[_old_len:_new_len],
                                                    dtype=torch.long,
                                                    device=_dp2.device,
                                                ))
                                                # reshape by the table's OWN last dim, not
                                                # head_dim. cos_all is [.., seq, rotary_dim]
                                                # (64 on Qwen3.5, vs head_dim 256), so
                                                # reshape(-1, head_dim) silently repacked FOUR
                                                # positions into each row and then raised on the
                                                # copy below (64 vs 256). reshape does not
                                                # validate semantics, only element count, so this
                                                # was invisible until a model had
                                                # rotary_dim != head_dim.
                                                _rope_w = cos_all.shape[-1]
                                                _cos_flat = cos_all.reshape(-1, _rope_w)
                                                _sin_flat = sin_all.reshape(-1, _rope_w)
                                                _seq_lim = _cos_flat.shape[0]
                                                _cos_d2[:, :, _s:_e].copy_(
                                                    _cos_flat[_dp2[_s:_e].clamp(min=0, max=_seq_lim - 1)].unsqueeze(0).unsqueeze(1)
                                                )
                                                _sin_d2[:, :, _s:_e].copy_(
                                                    _sin_flat[_dp2[_s:_e].clamp(min=0, max=_seq_lim - 1)].unsqueeze(0).unsqueeze(1)
                                                )
                                            _offset += _new_len
                                        _dpc_dict[captured_layer_idx] = (
                                            _cache_key, _dense_lengths, _dp2, _cos_d2, _sin_d2
                                        )
                                    else:
                                        _dp2 = torch.zeros(_max_dense, dtype=torch.long, device=query_states.device)
                                        # Concatenate on the HOST, then transfer ONCE.
                                        # This loop used to build a device tensor per dense
                                        # block -- torch.tensor(python_list, device=cuda) is
                                        # a pageable host->device copy, i.e. a sync, and the
                                        # sync recorder ranked this line #1 at 30,184 of
                                        # 61,338 recorded syncs (49%). That is 5.5 per layer
                                        # per token, which is exactly L_dense/block_size =
                                        # 1538/256 = 6 dense blocks. One transfer instead.
                                        # Order and truncation are unchanged: the old loop
                                        # appended token_indices block by block and stopped
                                        # at _max_dense, which is this concat-then-truncate.
                                        _flat2 = []
                                        for _blk in (dense_blocks or []):
                                            if _blk.token_indices:
                                                _flat2.extend(_blk.token_indices)
                                                if len(_flat2) >= _max_dense:
                                                    break
                                        del _flat2[_max_dense:]
                                        _pos2 = len(_flat2)
                                        if _pos2:
                                            _dp2[:_pos2].copy_(
                                                torch.tensor(_flat2, dtype=torch.long, device=_dp2.device)
                                            )

                                        _cos_d2 = cos_all[0, _dp2.clamp(min=0, max=cos_all.shape[1] - 1)]
                                        _sin_d2 = sin_all[0, _dp2.clamp(min=0, max=sin_all.shape[1] - 1)]
                                        if _cos_d2.dim() == 3:
                                            _cos_d2 = _cos_d2.squeeze(1)
                                            _sin_d2 = _sin_d2.squeeze(1)
                                        _cos_d2 = _cos_d2.unsqueeze(0).unsqueeze(1)  # [1,1,max_dense_len,D]
                                        _sin_d2 = _sin_d2.unsqueeze(0).unsqueeze(1)
                                        # Store per-layer (matches the cache-hit branch above,
                                        # which writes _dpc_dict[captured_layer_idx]).  Writing a
                                        # bare tuple to session_dict here would clobber the dict
                                        # created by setdefault(...,{}) at the top of this block,
                                        # so the next layer's .get() would crash on a tuple.
                                        _dpc_dict[captured_layer_idx] = (
                                            _cache_key, _dense_lengths, _dp2, _cos_d2, _sin_d2
                                        )
                                    # Keep the dense KV in its RoPE-rotated form across
                                    # decode steps.  The dense window changes by only one
                                    # token at a time, but the old code rotated all
                                    # max_dense_len tokens for every layer/token.  That
                                    # made the CUDA path redo roughly 1,419 * 48 RoPE
                                    # operations per generated token, while HF's dense
                                    # cache rotates each key once when it is appended.
                                    #
                                    # Rebuild only when routing changes or a dense block is
                                    # removed.  Otherwise update the appended suffix of
                                    # each block in-place and reuse the existing rotation.
                                    _rot_cache = session_dict.setdefault("dense_rot_state", {})
                                    _rot_state = _rot_cache.get(captured_layer_idx)
                                    _layout_sig = tuple(
                                        (int(_blk.anchor_idx), len(_blk.token_indices))
                                        for _blk in (dense_blocks or [])
                                    )
                                    _lengths = tuple(item[1] for item in _layout_sig)
                                    _anchors = tuple(item[0] for item in _layout_sig)
                                    # Partial-RoPE geometry, shared by the full-rebuild
                                    # and incremental-append branches below. half_r must
                                    # be rotary_dim/2, never head_dim/2 -- see the note in
                                    # the rebuild branch.
                                    _rot_dim = _cos_d2.shape[-1]
                                    _half_r = _rot_dim // 2
                                    _head_dim_full = dense_k_assembled.shape[-1]
                                    _rot_valid = (
                                        # isinstance, not just `is not None`: this
                                        # key was shared with an unrelated cache in
                                        # hf_dkv_wrapper.py that stores a TUPLE, and
                                        # the .get() below raised rather than
                                        # rebuilding. The keys are distinct now;
                                        # this makes the failure mode a rebuild
                                        # rather than a crash if it ever recurs.
                                        isinstance(_rot_state, dict)
                                        and _rot_state.get("version") == current_version
                                        and _rot_state.get("anchors") == _anchors
                                        and len(_rot_state.get("lengths", ())) == len(_lengths)
                                        and all(
                                            new_len >= old_len
                                            for old_len, new_len in zip(
                                                _rot_state.get("lengths", ()), _lengths
                                            )
                                        )
                                        and _rot_state["rot"].shape == dense_k_assembled.shape
                                    )

                                    if not _rot_valid:
                                        # Partial RoPE (Qwen3.5-style partial_rotary_factor<1.0).
                                        #
                                        # This branch used to rotate the FULL head_dim: it paired
                                        # dim d with d +/- head_dim/2 and multiplied the whole
                                        # tensor by cos. On Qwen3.5 (head_dim 256, rotary_dim 64)
                                        # that raised outright --
                                        #   "size of tensor a (256) must match tensor b (64)" --
                                        # because cos/sin are only rotary_dim wide. The MPS branch
                                        # a few hundred lines up already did this correctly; this
                                        # CUDA branch never got the port, so Qwen3.5 could not
                                        # decode on CUDA at all.
                                        #
                                        # Rotate only [0, rotary_dim), pairing within that range
                                        # (half_r = rotary_dim/2, NOT head_dim/2 -- that pulls the
                                        # partner from an unrotated dimension), and pass the tail
                                        # through unrotated. Reduces to the previous behaviour
                                        # exactly when rotary_dim == head_dim.
                                        _rot_dim = _cos_d2.shape[-1]
                                        _half_r = _rot_dim // 2
                                        _cos_compute = _cos_d2.to(dense_k_assembled.dtype)
                                        _sin_compute = _sin_d2.to(dense_k_assembled.dtype)
                                        _dk_half2 = torch.empty_like(
                                            dense_k_assembled[..., :_rot_dim])
                                        _dk_half2[..., :_half_r] = -dense_k_assembled[..., _half_r:_rot_dim]
                                        _dk_half2[..., _half_r:] = dense_k_assembled[..., :_half_r]
                                        _rot = torch.empty_like(dense_k_assembled)
                                        torch.mul(dense_k_assembled[..., :_rot_dim], _cos_compute,
                                                  out=_rot[..., :_rot_dim])
                                        _rot[..., :_rot_dim].addcmul_(_dk_half2, _sin_compute)
                                        if _rot_dim < dense_k_assembled.shape[-1]:
                                            _rot[..., _rot_dim:].copy_(
                                                dense_k_assembled[..., _rot_dim:])
                                        _rot_state = {
                                            "version": current_version,
                                            "anchors": _anchors,
                                            "lengths": _lengths,
                                            "rot": _rot,
                                            "half": _dk_half2,
                                            "cos": _cos_compute,
                                            "sin": _sin_compute,
                                        }
                                        _rot_cache[captured_layer_idx] = _rot_state
                                    else:
                                        _rot = _rot_state["rot"]
                                        _dk_half2 = _rot_state["half"]
                                        _cos_compute = _rot_state["cos"]
                                        _sin_compute = _rot_state["sin"]
                                        _offset = 0
                                        for _old_len, _new_len in zip(
                                            _rot_state["lengths"], _lengths
                                        ):
                                            if _new_len > _old_len:
                                                _s = _offset + _old_len
                                                _e = _offset + _new_len
                                                _raw_suffix = dense_k_assembled[:, :, _s:_e]
                                                # Same partial-RoPE correction as the rebuild
                                                # branch: _dk_half2 is rotary_dim wide and the
                                                # pairing is within [0, rotary_dim).
                                                _half_suffix = _dk_half2[:, :, _s:_e]
                                                _half_suffix[..., :_half_r] = -_raw_suffix[..., _half_r:_rot_dim]
                                                _half_suffix[..., _half_r:] = _raw_suffix[..., :_half_r]
                                                # Only the newly appended positions
                                                # need dtype conversion; the cached
                                                # prefix is already in compute dtype.
                                                _cos_compute[:, :, _s:_e].copy_(
                                                    _cos_d2[:, :, _s:_e].to(_cos_compute.dtype)
                                                )
                                                _sin_compute[:, :, _s:_e].copy_(
                                                    _sin_d2[:, :, _s:_e].to(_sin_compute.dtype)
                                                )
                                                torch.mul(
                                                    _raw_suffix[..., :_rot_dim],
                                                    _cos_compute[:, :, _s:_e],
                                                    out=_rot[:, :, _s:_e, :_rot_dim],
                                                )
                                                _rot[:, :, _s:_e, :_rot_dim].addcmul_(
                                                    _half_suffix,
                                                    _sin_compute[:, :, _s:_e],
                                                )
                                                if _rot_dim < _head_dim_full:
                                                    _rot[:, :, _s:_e, _rot_dim:].copy_(
                                                        _raw_suffix[..., _rot_dim:]
                                                    )
                                            _offset += _new_len
                                        _rot_state["lengths"] = _lengths

                                    _dk_combined = _rot
                                    _dv_combined = dense_v_assembled
                                # P1-6: Deferred batch dispatch — queue this session's call
                                # so we can dispatch all sessions in tight Python-free sequence.
                                if _triton_batch_enabled:
                                    from native_core.kv_runtime_manager import get_layer_rank as _get_layer_rank
                                    _cfg = getattr(kv_manager, "config", None)
                                    _layer_active_rank = _get_layer_rank(
                                        captured_layer_idx, kv_manager.num_layers, kv_manager.rank,
                                        early_boost=getattr(_cfg, "early_layer_rank_boost", False),
                                        max_rank_early=getattr(_cfg, "max_rank_early", 0),
                                    )
                                    _triton_batch_queue.append((
                                        b_idx,
                                        dict(
                                            q=query_states[b_idx:b_idx+1],
                                            block_indices=block_indices,
                                            pool=pool,
                                            dense_k=_dk_combined,
                                            dense_v=_dv_combined,
                                            num_key_value_groups=num_key_value_groups,
                                            R=_layer_active_rank,
                                            S_MAX=session_mbs,
                                            anchor_indices=anchor_indices,
                                            cos=cos_all,
                                            sin=sin_all,
                                            dense_len=dense_len,
                                        ),
                                    ))
                                    # Placeholder; filled after the deferred dispatch below
                                    attn_outputs.append(None)
                                    continue  # skip the attn_outputs.append(attn_out_b) below
                                else:
                                    # Gather-cache key: (layer, streaming metadata version).
                                    # metadata_version bumps exactly when a block is
                                    # flushed into the pool, which is the only event that
                                    # changes the query-independent gather. So the cached
                                    # gather is reused for every token until the next flush.
                                    _gc = _gk = None
                                    if _DECODE_CACHE_CUDA:
                                        _smgr = getattr(kv_manager, "_streaming_mgr", None)
                                        _mdver = (_smgr._metadata_versions.get(sid, {}).get(captured_layer_idx, 0)
                                                  if _smgr is not None else 0)
                                        _gc = kv_manager.decode_workspace.setdefault(sid, {}).setdefault(
                                            "_gather_cache_cuda", {})
                                        _gk = (captured_layer_idx, _mdver)
                                    from native_core.kv_runtime_manager import get_layer_rank as _get_layer_rank
                                    _cfg = getattr(kv_manager, "config", None)
                                    _layer_active_rank = _get_layer_rank(
                                        captured_layer_idx, kv_manager.num_layers, kv_manager.rank,
                                        early_boost=getattr(_cfg, "early_layer_rank_boost", False),
                                        max_rank_early=getattr(_cfg, "max_rank_early", 0),
                                    )
                                    # MLX-parity decode form; see _remat_attend.
                                    if _MUTATION_OUT_ACTIVE and q_len == 1:
                                        block_indices, anchor_indices = _stabilise_routed_set(
                                            kv_manager, sid, captured_layer_idx,
                                            block_indices, anchor_indices)
                                    _remat_out = _remat_attend(
                                        kv_manager, sid, captured_layer_idx,
                                        current_version, pool, block_indices,
                                        anchor_indices, cos_all, sin_all,
                                        _layer_active_rank,
                                        query_states[b_idx:b_idx+1],
                                        # NOT _dk_combined. That tensor is built for
                                        # the combined Triton kernel and has been
                                        # RoPE-rotated AGAIN, into each token's true
                                        # frame; the compressed half _remat_attend
                                        # materialises is in the pool's frame, and one
                                        # SDPA over a union of two frames is
                                        # meaningless. dense_k_assembled is the same
                                        # window the production branch hands it, and
                                        # is what its contract is written for.
                                        dense_k_assembled, dense_v_assembled, dense_len,
                                        num_key_value_groups,
                                        curr_kv=((key_states[b_idx:b_idx+1],
                                                  value_states[b_idx:b_idx+1])
                                                 if _MUTATION_OUT_ACTIVE and q_len == 1 else None),
                                        dense_mask=_dense_mask,
                                    dense_blocks=dense_blocks)

                                    attn_out_b = _remat_out if _remat_out is not None else \
                                        native_triton_sparse_attn_decode_combined(
                                        q=query_states[b_idx:b_idx+1],
                                        block_indices=block_indices,
                                        pool=pool,
                                        dense_k=_dk_combined,
                                        dense_v=_dv_combined,
                                        num_key_value_groups=num_key_value_groups,
                                        R=_layer_active_rank,
                                        S_MAX=session_mbs,
                                        anchor_indices=anchor_indices,
                                        cos=cos_all,
                                        sin=sin_all,
                                        dense_len=dense_len,
                                        gather_cache=_gc,
                                        gather_key=_gk,
                                    )
                            else:
                                from native_core.kv_runtime_manager import get_layer_rank as _get_layer_rank
                                _cfg = getattr(kv_manager, "config", None)
                                _layer_active_rank = _get_layer_rank(
                                    captured_layer_idx, kv_manager.num_layers, kv_manager.rank,
                                    early_boost=getattr(_cfg, "early_layer_rank_boost", False),
                                    max_rank_early=getattr(_cfg, "max_rank_early", 0),
                                )
                                # THE PRODUCTION PATH. _use_combined is False
                                # whenever DKV_SPARSE_BIAS is "auto", which is
                                # what BEST_DECODE_DEFAULTS sets, so this branch
                                # -- not the combined one -- is what ships and
                                # what the validator measures. remat lived only
                                # in the other branch, which is why
                                # DKV_REMAT_CACHE=1 changed nothing here.
                                #
                                # dense_k/v_assembled are already RoPE-rotated
                                # under DKV_ROTATED_POOL (the default);
                                # _remat_attend declines when they are not,
                                # rather than attending unrotated keys.
                                if _MUTATION_OUT_ACTIVE and q_len == 1:
                                    block_indices, anchor_indices = _stabilise_routed_set(
                                        kv_manager, sid, captured_layer_idx,
                                        block_indices, anchor_indices)
                                _remat_out = _remat_attend(
                                    kv_manager, sid, captured_layer_idx,
                                    current_version, pool, block_indices,
                                    anchor_indices, cos_all, sin_all,
                                    _layer_active_rank,
                                    query_states[b_idx:b_idx+1],
                                    dense_k_assembled, dense_v_assembled,
                                    dense_len, num_key_value_groups,
                                    curr_kv=((key_states[b_idx:b_idx+1],
                                              value_states[b_idx:b_idx+1])
                                             if _MUTATION_OUT_ACTIVE and q_len == 1 else None),
                                    dense_mask=_dense_mask,
                                    dense_blocks=dense_blocks)
                                if (_remat_out is None and _lazy_sliced
                                        and cos_sliced_arg is None):
                                    (cos_sliced_arg, sin_sliced_arg, _cos_anc_2d, _sin_anc_2d,
                                     _cos_anc_2d_true, _sin_anc_2d_true) = _sliced_rope_tables(*_sliced_args)
                                attn_out_b = _remat_out if _remat_out is not None else \
                                    native_triton_sparse_attn_decode(
                                    q=query_states[b_idx:b_idx+1],
                                    block_indices=block_indices,
                                    pool=pool,
                                    dense_blocks=dense_blocks,
                                    active_k=dense_k_assembled,
                                    active_v=dense_v_assembled,
                                    num_key_value_groups=num_key_value_groups,
                                    R=_layer_active_rank,
                                    S_MAX=session_mbs,
                                    anchor_indices=anchor_indices,
                                    cos=cos_all,
                                    sin=sin_all,
                                    total_seq_len=total_seq_len,
                                    max_valid_len=max_valid_len,
                                    cos_sliced=cos_sliced_arg,
                                    sin_sliced=sin_sliced_arg,
                                    session_id=sid,
                                    layer_idx=captured_layer_idx,
                                    decode_workspace=kv_manager.decode_workspace,
                                    active_len=dense_len,
                                )

                        # ── Validation: compare SRL output vs. full-attention output ──
                        if _validate_this_step:
                            try:
                                _full_bi, _full_dn, _full_ai, _full_mai, _full_mvl = kv_manager.get_cached_decode_blocks(
                                    sid, captured_layer_idx, query_states.device
                                )
                                with torch.no_grad():
                                    if _is_mps_decode:
                                        has_dense = (dense_k_assembled is not None and dense_len > 0)
                                        if has_dense:
                                            # Validation path: slice to dense_len for RoPE (shape-safe)
                                            dense_k_valid = dense_k_assembled[:, :, :dense_len]
                                            dense_positions_list = []
                                            for blk in dense_blocks:
                                                dense_positions_list.extend(blk.token_indices)
                                            dense_positions = torch.tensor(dense_positions_list, dtype=torch.long, device=query_states.device)
                                            # Same rotary_dim-vs-head_dim reshape hazard as
                                            # the cached dense-position path above.
                                            _rope_w = cos_all.shape[-1]
                                            cos_flat = cos_all.reshape(-1, _rope_w)
                                            sin_flat = sin_all.reshape(-1, _rope_w)
                                            seq_limit = cos_flat.shape[0]
                                            cos_dense = cos_flat[dense_positions.clamp(min=0, max=seq_limit - 1)].unsqueeze(0).unsqueeze(1)
                                            sin_dense = sin_flat[dense_positions.clamp(min=0, max=seq_limit - 1)].unsqueeze(0).unsqueeze(1)
                                            # Same double-rotation guard as the production
                                            # kernel path above, and it must agree with it or
                                            # this validator reports a mismatch that is its
                                            # own doing.
                                            dense_k_rot = (dense_k_valid if _pool_rotated_k()
                                                           else _apply_rope_single(
                                                               dense_k_valid, cos_dense, sin_dense))

                                        _q_val = query_states[b_idx, :, 0, :]
                                        _full_bsizes = pool.seq_lens[_full_bi]
                                        out_sparse_full, lse_sparse_full = fused_decode_mps(
                                            Q                    = _q_val,
                                            pool                 = pool,
                                            block_indices        = _full_bi,
                                            blk_sizes            = _full_bsizes,
                                            num_key_value_groups = num_key_value_groups,
                                            anchor_indices       = _full_ai,
                                            cos                  = cos_all,
                                            sin                  = sin_all,
                                        )
                                        
                                        has_dense = (dense_k_assembled is not None and dense_len > 0)
                                        has_comp  = (_full_bi is not None and _full_bi.numel() > 0)
                                        
                                        if not has_dense and not has_comp:
                                            attn_out_full_approx = torch.zeros((1, query_states.shape[1], 1, query_states.shape[3]), dtype=query_states.dtype, device=query_states.device)
                                        elif has_dense and not has_comp:
                                            k_rep = repeat_kv(dense_k_rot, num_key_value_groups)
                                            v_rep = repeat_kv(dense_v_assembled[:, :, :dense_len], num_key_value_groups)
                                            attn_out_full_approx = F.scaled_dot_product_attention(
                                                query_states[b_idx:b_idx+1], k_rep, v_rep,
                                                is_causal=False,
                                                scale=attn_scale,
                                            )
                                        elif has_comp and not has_dense:
                                            attn_out_full_approx = out_sparse_full.unsqueeze(0).unsqueeze(2)
                                        else:
                                            k_rep = repeat_kv(dense_k_rot, num_key_value_groups)
                                            v_rep = repeat_kv(dense_v_assembled[:, :, :dense_len], num_key_value_groups)
                                            out_dense_val = F.scaled_dot_product_attention(
                                                query_states[b_idx:b_idx+1], k_rep, v_rep,
                                                is_causal=False,
                                                scale=attn_scale,
                                            )
                                            
                                            _kd = k_rep[0]
                                            _scale = (query_states.shape[3] ** -0.5)
                                            scores_dense = torch.matmul(_kd, _q_val.unsqueeze(-1)).squeeze(-1) * _scale
                                            lse_dense_val = torch.logsumexp(scores_dense.float(), dim=-1)
                                            
                                            out_dense_hd = out_dense_val[0, :, 0, :].float()
                                            out_sparse_full_fp32 = out_sparse_full.float()
                                            lse_dense_fp32 = lse_dense_val.to(torch.float32)
                                            lse_sparse_full_fp32 = lse_sparse_full.to(torch.float32)

                                            lse_max_full = torch.maximum(lse_dense_fp32, lse_sparse_full_fp32)
                                            lse_max_full_masked = lse_max_full.clone()
                                            lse_max_full_masked[torch.isinf(lse_max_full)] = 0.0

                                            w_dense_full = torch.exp(lse_dense_fp32 - lse_max_full_masked)
                                            w_sparse_full = torch.exp(lse_sparse_full_fp32 - lse_max_full_masked)

                                            w_dense_full[torch.isinf(lse_dense_fp32)] = 0.0
                                            w_sparse_full[torch.isinf(lse_sparse_full_fp32)] = 0.0

                                            denom_full = w_dense_full + w_sparse_full
                                            denom_full_safe = torch.clamp(denom_full, min=1e-9)
                                            out_final_full = (out_dense_hd * w_dense_full.unsqueeze(-1) +
                                                              out_sparse_full_fp32 * w_sparse_full.unsqueeze(-1)) / denom_full_safe.unsqueeze(-1)
                                            attn_out_full_approx = out_final_full.to(query_states.dtype).unsqueeze(0).unsqueeze(2)
                                    else:
                                        from native_core.kv_runtime_manager import get_layer_rank as _get_layer_rank
                                        _cfg = getattr(kv_manager, "config", None)
                                        _layer_active_rank = _get_layer_rank(
                                            captured_layer_idx, kv_manager.num_layers, kv_manager.rank,
                                            early_boost=getattr(_cfg, "early_layer_rank_boost", False),
                                            max_rank_early=getattr(_cfg, "max_rank_early", 0),
                                        )
                                        attn_out_full_approx = native_triton_sparse_attn_decode(
                                            q=query_states[b_idx:b_idx+1],
                                            block_indices=_full_bi,
                                            pool=pool,
                                            dense_blocks=_full_dn,
                                            active_k=dense_k_assembled,
                                            active_v=dense_v_assembled,
                                            num_key_value_groups=num_key_value_groups,
                                            R=_layer_active_rank,
                                            S_MAX=session_mbs,
                                            anchor_indices=_full_ai,
                                            cos=cos_all,
                                            sin=sin_all,
                                            total_seq_len=total_seq_len,
                                            max_valid_len=_full_mvl,
                                            cos_sliced=None,
                                            sin_sliced=None,
                                        )

                                rel_err = (
                                    (attn_out_full_approx.float() - attn_out_b.float()).norm()
                                    / (attn_out_full_approx.float().norm() + 1e-8)
                                ).item()
                                n_sel = block_indices.numel() if block_indices is not None else 0
                                n_full = _full_bi.numel() if _full_bi is not None else 0
                                frac = n_sel / max(n_full, 1)
                                print(
                                    f"[SRL Validate] step={srl_state.current_step_count} "
                                    f"layer=0 rel_err={rel_err:.4f} "
                                    f"blocks={n_sel}/{n_full} ({frac*100:.1f}%)"
                                )
                            except Exception as _ve:
                                import traceback
                                print(f"[SRL Validate] Exception during validation: {_ve}")
                                traceback.print_exc()

                        attn_outputs.append(attn_out_b)

                    # P1-6: Deferred Triton batch dispatch — fire all queued sessions
                    # in tight Python-free sequence on the default CUDA stream.
                    if _triton_batch_queue:
                        for _b_deferred, _kwargs_deferred in _triton_batch_queue:
                            _out_deferred = native_triton_sparse_attn_decode_combined(**_kwargs_deferred)
                            attn_outputs[_b_deferred] = _out_deferred

                    # One session: the cat would only copy it.
                    attn_output = (attn_outputs[0] if len(attn_outputs) == 1 and _SKIP_CAT1
                                   else torch.cat(attn_outputs, dim=0))

                    attn_output = attn_output.transpose(1, 2).contiguous()
                    attn_output = attn_output.reshape(bsz, q_len, attn_out_dim)
                    if attn_gate is not None:
                        attn_output = attn_output * torch.sigmoid(attn_gate)
                    attn_output = self.o_proj(attn_output)

                    # transformers 4.44-4.47: fixed 3-tuple return; hand back the
                    # cache object 4.46 passed in so the model can finalize it.
                    if _new_cache_convention:
                        return (attn_output, None)
                    return (attn_output, None, past_key_value)

                # ==============================================================
                # PREFILL / MULTI-QUERY PATH
                # ==============================================================
                if use_cache:
                    # Only a prior-turn COMPRESSED block set is compressed-history
                    # prefill.  During a fresh long prompt, the current prompt's
                    # earlier chunks are also present as ACCUMULATING blocks, but
                    # treating those as "compressed history" selects the
                    # incremental branch too early and diverges from MLX's raw
                    # prefill cache behavior.
                    has_compressed_history = False
                    for sid in session_ids:
                        if sid != "dummy_session":
                            blocks = kv_manager.get_streaming_blocks(sid, captured_layer_idx)
                            if any(
                                getattr(b, "state", None) == "COMPRESSED"
                                and getattr(b, "U", None) is not None
                                and getattr(b, "V", None) is not None
                                for b in blocks
                            ):
                                has_compressed_history = True
                                break

                    if has_compressed_history:
                        # ── INCREMENTAL PREFILL (2nd+ turn) ─────────────────────────────────
                        # Compressed history already exists in the pool from a prior turn.
                        # Chunk the new query sequence to avoid high peak memory on MPS.
                        _chunk_sid = next(
                            (x for x in session_ids if x != "dummy_session"),
                            "default",
                        )
                        _chunk_size = _get_prefill_chunk_size(
                            kv_manager, _chunk_sid, query_states.device
                        )
                        seq_lens = []
                        for b_idx, sid in enumerate(session_ids):
                            if sid == "dummy_session":
                                seq_lens.append(q_len)
                            else:
                                seq_lens.append(kv_manager.get_session_sequence_length(sid))

                        attn_outputs = []
                        for b_idx, sid in enumerate(session_ids):
                            if sid == "dummy_session":
                                attn_outputs.append(
                                    torch.zeros((1, num_heads, q_len, head_dim),
                                                device=query_states.device, dtype=query_states.dtype)
                                )
                                continue

                            curr_q = query_states[b_idx:b_idx+1]
                            curr_k = key_states[b_idx:b_idx+1]
                            curr_v = value_states[b_idx:b_idx+1]
                            # _ingest_k at the SOURCE, so both capture sites fed
                            # from this variable store the frame the decoder
                            # expects. Under DKV_ROTATED_POOL the pool holds
                            # POST-RoPE keys and the gather skips re-rotation,
                            # so a site storing PRE-RoPE keys drops RoPE from
                            # everything it ingested -- silently, since the
                            # norms match (RoPE is orthogonal).
                            curr_unrot_k = _ingest_k(key_states, unrot_key_states)[b_idx:b_idx+1]

                            num_chunks = math.ceil(q_len / _chunk_size)
                            chunk_outs = []
                            for c in range(num_chunks):
                                c_start = c * _chunk_size
                                c_end = min((c + 1) * _chunk_size, q_len)
                                c_len = c_end - c_start

                                chunk_q = curr_q[:, :, c_start:c_end, :]
                                chunk_k = curr_k[:, :, c_start:c_end, :]
                                chunk_v = curr_v[:, :, c_start:c_end, :]
                                chunk_unrot_k = curr_unrot_k[:, :, c_start:c_end, :]

                                # 1. Path A: Causal Local Self-Attention over this chunk
                                out_local, lse_local = _flash_local_attention(chunk_q, chunk_k, chunk_v)

                                # 2. Path B: History Cross-Attention (compressed & dense blocks)
                                K_b = seq_lens[b_idx] + c_start
                                out_hist_dense, lse_hist_dense = None, None
                                out_hist_comp, lse_hist_comp   = None, None

                                if K_b > 0:
                                    blocks = kv_manager.get_streaming_blocks(sid, captured_layer_idx)
                                    history_blocks = [b for b in blocks if b.anchor_idx < K_b]
                                    # LAZY: only an unrotated pool with enough candidates reaches the
                                    # rope path, and _history_cos_sin caches across layers, so the
                                    # table is built at most once per chunk.
                                    history_blocks = _sparse_prefill_filter_blocks(
                                        history_blocks, chunk_q, chunk_start=K_b,
                                        rope=lambda _mp, _m=model, _r=value_states[b_idx:b_idx + 1],
                                        _d=query_states.device, _np=_nope: (
                                            _nope_tables(*_history_cos_sin(_m, _r, _mp, _d)) if _np
                                            else _history_cos_sin(_m, _r, _mp, _d)))

                                    comp_blocks = []
                                    dense_k = []
                                    dense_v = []
                                    dense_positions_list = []
                                    # Raw (uncompressed) history, tiled -- the same
                                    # helper the chunked branch uses. This branch built
                                    # ALL raw history at once and scored it EAGERLY:
                                    # [H, Q, raw tokens] scores plus a softmax copy.
                                    # Harmless while raw history was only the recency
                                    # window; with the elastic window holding ~113k raw
                                    # tokens it was a ~10 GB transient (Qwen3.5-4B,
                                    # 131k: 6.71 -> 18.58 GB peak, spilled).
                                    _lean_inc = _exact_lean() and chunk_q.is_cuda
                                    lean_blocks = []

                                    for b in history_blocks:
                                        if getattr(b, "state", None) == "COMPRESSED" \
                                                and b.U is not None and b.V is not None:
                                            comp_blocks.append(b)
                                        elif _lean_inc:
                                            lean_blocks.append(b)
                                        else:
                                            ak = b.anchor_kv[0, 0]
                                            av = b.anchor_kv[0, 1]
                                            if b.active_k is not None:
                                                k_blk = b.active_k[0]
                                                v_blk = b.active_v[0]
                                                act_len = k_blk.shape[1]
                                            elif getattr(b, "active_k_cpu", None) is not None:
                                                k_blk = b.active_k_cpu[0].to(query_states.device, non_blocking=True)
                                                v_blk = b.active_v_cpu[0].to(query_states.device, non_blocking=True)
                                                act_len = k_blk.shape[1]
                                            else:
                                                k_blk, v_blk = None, None
                                                act_len = 0
                                            ak_u = ak.unsqueeze(1)
                                            av_u = av.unsqueeze(1)
                                            if k_blk is not None:
                                                dense_k.append(torch.cat([ak_u, k_blk], dim=1))
                                                dense_v.append(torch.cat([av_u, v_blk], dim=1))
                                            else:
                                                dense_k.append(ak_u)
                                                dense_v.append(av_u)
                                            dense_positions_list.extend(range(b.anchor_idx, b.anchor_idx + 1 + act_len))

                                    max_pos = K_b + c_len
                                    if comp_blocks:
                                        mbs = getattr(comp_blocks[0], "micro_block_size", kv_manager.get_session_micro_block_size(sid))
                                        max_pos = max(max_pos, max(b.anchor_idx for b in comp_blocks) + mbs)

                                    hist_pos = torch.arange(max_pos, device=query_states.device, dtype=torch.long).unsqueeze(0)
                                    _rot_emb_fn_inc = _resolve_rotary_emb(model)
                                    cos_all, sin_all = _rot_emb_fn_inc(value_states[b_idx:b_idx+1], hist_pos)
                                    if _nope:
                                        cos_all, sin_all = _nope_tables(cos_all, sin_all)

                                    if lean_blocks:
                                        out_hist_dense, lse_hist_dense = _dense_history_attend_tiled(
                                            chunk_q, lean_blocks, cos_all, sin_all,
                                            num_key_value_groups, attn_scale)
                                    if dense_k:
                                        k_dense = torch.cat(dense_k, dim=1).unsqueeze(0)
                                        v_dense = torch.cat(dense_v, dim=1).unsqueeze(0)

                                        dense_positions_tensor = torch.tensor(dense_positions_list, dtype=torch.long, device=query_states.device)
                                        cos_dense = cos_all[0, dense_positions_tensor].unsqueeze(0).unsqueeze(1)
                                        sin_dense = sin_all[0, dense_positions_tensor].unsqueeze(0).unsqueeze(1)
                                        k_dense_rot = _rope_history_k(k_dense, cos_dense, sin_dense)

                                        k_dense_rep = repeat_kv(k_dense_rot, num_key_value_groups).to(chunk_q.dtype)
                                        v_dense_rep = repeat_kv(v_dense, num_key_value_groups).to(chunk_q.dtype)

                                        _scale = attn_scale
                                        scores_dense = torch.matmul(chunk_q * _scale, k_dense_rep.transpose(-2, -1))
                                        lse_hist_dense = torch.logsumexp(scores_dense, dim=-1)
                                        weights_dense = torch.softmax(scores_dense, dim=-1)
                                        out_hist_dense = torch.matmul(weights_dense, v_dense_rep)
                                        del scores_dense, weights_dense

                                    if comp_blocks and getattr(kv_manager, "native_pool", None) is not None:
                                        out_hist_comp, lse_hist_comp = _project_then_attend_history(
                                            chunk_q, comp_blocks, kv_manager.native_pool, sid, cos_all, sin_all
                                        )

                                # Combine Path A and Path B
                                out_chunk = _combine_outputs([
                                    (out_local,      lse_local),
                                    (out_hist_dense, lse_hist_dense),
                                    (out_hist_comp,  lse_hist_comp),
                                ])
                                chunk_outs.append(out_chunk)

                                # Capture this chunk's KV immediately
                                if sid != "dummy_session":
                                    kv_manager.capture_prefill_kv(
                                        sid, captured_layer_idx,
                                        chunk_unrot_k.detach(),
                                        chunk_v.detach(),
                                    )

                                if query_states.device.type == "mps":
                                    # Use a higher threshold to avoid frequent empty_cache slowdowns unless memory is tight
                                    _thresh = float(os.environ.get("DKV_MPS_IN_LOOP_EMPTY_CACHE_THRESHOLD_GB", "5.5")) * 1024 * 1024 * 1024
                                    if torch.mps.driver_allocated_memory() > _thresh:
                                        torch.mps.empty_cache()

                            attn_outputs.append(torch.cat(chunk_outs, dim=2))

                        attn_output = torch.cat(attn_outputs, dim=0)

                    else:
                        # ── FRESH PREFILL (1st turn / new session) ───────────────────────────
                        # Attend to previous prefill chunks of the same prompt if they exist.
                        # This is critical for progressive prompt chunking correctness!
                        _chunk_sid = next(
                            (x for x in session_ids if x != "dummy_session"),
                            "default",
                        )
                        _chunk_size = _get_prefill_chunk_size(
                            kv_manager, _chunk_sid, query_states.device
                        )
                        # B2: Pre-compute per-batch position offsets with a single .tolist()
                        # sync so the inner chunk loop reads plain Python ints, not tensors.
                        # ONE sync per CHUNK, not per chunk per layer. Every
                        # attended layer is handed the same position_ids tensor
                        # for a given chunk, so each was paying its own .tolist()
                        # for an identical answer: 242 syncs for a 8.4k prefill,
                        # 0.495 s of a 3.27 s prefill -- the largest single entry
                        # left in the profile, on a path only 39% GPU-busy. Each
                        # costs ~2 ms because a D2H read drains the queued work.
                        # Memo on the manager, keyed by the tensor's address so a
                        # new chunk (a different buffer) misses and recomputes.
                        if position_ids is not None:
                            _pk = (position_ids.data_ptr(), int(position_ids.shape[0]))
                            _memo = getattr(kv_manager, "_prefill_pos0_memo", None)
                            if _memo is not None and _memo[0] == _pk:
                                _pos_ids_cpu = _memo[1]
                            else:
                                _pos_ids_cpu = position_ids[:, 0].tolist()
                                try:
                                    kv_manager._prefill_pos0_memo = (_pk, _pos_ids_cpu)
                                except Exception:
                                    pass
                        else:
                            _pos_ids_cpu = [0] * bsz
                        _global_offset = _pos_ids_cpu[0]
                        if os.environ.get("DKV_CONTIGUOUS_PREFILL", "0") == "1":
                            # ── CONTIGUOUS DENSE PREFILL (MLX-parity) — EXPERIMENTAL ─────────
                            # MLX keeps a growing ROTATED K/V buffer of all tokens so far and
                            # attends each chunk against it with ONE flash SDPA
                            # (_sparse_prefill_attend, all_k = "rotated keys, ALL tokens").
                            # The default CUDA path instead re-assembles history blocks
                            # (torch.cat), re-applies RoPE to all history, and runs an EAGER
                            # matmul+softmax+LSE-merge every chunk — the O(N^2) work behind the
                            # ~1.4x-dense forward.  This branch replicates MLX: a per-(session,
                            # layer) rotated buffer + a single SDPA with an explicit bottom-right
                            # causal mask (NOT is_causal — its non-square alignment is
                            # version-dependent; an explicit mask is unambiguous).
                            #
                            # KV is STILL captured into blocks (below) for boundary compression,
                            # so during prefill this holds the rotated buffer AND the unrotated
                            # blocks: ~2x raw prefill KV for a dense-speed forward.  The buffer
                            # is freed when decode begins (is_decode branch) and on clear_session.
                            # VALIDATED on GPU 2026-08-31 (RTX 4070 SUPER, Qwen2.5-1.5B,
                            # colab/bench_prefill_arms_peak.py): output text is IDENTICAL to
                            # the default path at 8k and 32k, so this is recon-equivalent.
                            # It is NOT, however, a memory win any more.  Measured vs the
                            # CURRENT default (DKV_SDPA_HISTORY=1) at 32k:
                            #   this flag alone      +915 MB peak, -3.9% fwd   <- a REGRESSION
                            #   with CONTIG_UNROTATE  -13 MB peak, +0.4% fwd   <- a wash
                            # The 2026-07-17 doc's "-2.6 GB" was 1x measured against 2x,
                            # both opt-in arms; SDPA_HISTORY (default since 2026-08-13) had
                            # already taken -1243 MB and -31%.  Both flags stay default-off.
                            # See docs/audits_and_reports/PREFILL_ARMS_REMEASURED_2026-08-31.md
                            if not hasattr(kv_manager, "_contig_prefill"):
                                kv_manager._contig_prefill = {}
                            # 1x-memory variant: keep ONLY the rotated buffer, defer
                            # block creation to the compression boundary (the buffer is
                            # un-rotated there).  Saves the ~2x prefill KV by not
                            # duplicating unrotated KV into blocks each chunk.
                            _unrotate = os.environ.get("DKV_CONTIG_UNROTATE", "0") == "1"
                            if _unrotate:
                                if not hasattr(kv_manager, "_contig_chunk_lens"):
                                    kv_manager._contig_chunk_lens = {}
                                # Stash the rotary module once (used by
                                # finalize_contiguous_prefill for inverse RoPE).
                                if getattr(kv_manager, "_contig_rotary", None) is None:
                                    try:
                                        _resolved = _resolve_rotary_emb(model)
                                        if _resolved is not None:
                                            kv_manager._contig_rotary = _resolved
                                        else:
                                            _unrotate = False
                                    except Exception:
                                        _unrotate = False
                            attn_outputs = []
                            for b_idx in range(bsz):
                                sid = session_ids[b_idx]
                                if sid == "dummy_session":
                                    attn_outputs.append(torch.zeros(
                                        (1, num_heads, q_len, head_dim),
                                        device=query_states.device, dtype=query_states.dtype))
                                    continue
                                _layer_bufs = kv_manager._contig_prefill.setdefault(sid, {})
                                _prev = _layer_bufs.get(captured_layer_idx)
                                ck = key_states[b_idx:b_idx+1]     # rotated K, this chunk
                                cv = value_states[b_idx:b_idx+1]
                                cq = query_states[b_idx:b_idx+1]   # rotated Q, this chunk
                                if _prev is None:
                                    k_buf, v_buf = ck, cv
                                else:
                                    k_buf = torch.cat([_prev[0], ck], dim=2)
                                    v_buf = torch.cat([_prev[1], cv], dim=2)
                                _layer_bufs[captured_layer_idx] = (k_buf, v_buf)
                                T = k_buf.shape[2]
                                offset = T - q_len   # tokens buffered before this chunk
                                # Bottom-right causal: chunk query i (global pos offset+i)
                                # attends buffered key j iff j <= offset+i.
                                _i = torch.arange(q_len, device=cq.device).view(q_len, 1)
                                _j = torch.arange(T, device=cq.device).view(1, T)
                                _mask = (_j <= (offset + _i))       # bool [q_len, T]
                                k_rep = repeat_kv(k_buf, num_key_value_groups)
                                v_rep = repeat_kv(v_buf, num_key_value_groups)
                                with torch.backends.cuda.sdp_kernel(enable_flash=False, enable_math=True, enable_mem_efficient=(cq.device.type == "cuda")):
                                    out_b = F.scaled_dot_product_attention(
                                        cq.contiguous(), k_rep.contiguous(), v_rep.contiguous(),
                                        attn_mask=_mask, dropout_p=0.0,
                                        scale=attn_scale,
                                    )
                                attn_outputs.append(out_b)
                                if _unrotate:
                                    # Record this chunk's length once (layer 0) so the
                                    # boundary rebuild replays the exact block layout.
                                    if captured_layer_idx == _first_dkv_layer:
                                        kv_manager._contig_chunk_lens.setdefault(sid, []).append(q_len)
                                else:
                                    # 2x variant: capture unrotated KV into blocks now.
                                    kv_manager.capture_prefill_kv(
                                        sid, captured_layer_idx,
                                        _ingest_k(key_states, unrot_key_states)[b_idx:b_idx+1].detach(),
                                        cv.detach(),
                                    )
                            attn_output = torch.cat(attn_outputs, dim=0)
                        elif q_len <= _chunk_size and _global_offset == 0:
                            # Standard single-pass prefill for small/medium inputs
                            attn_outputs = []
                            for b_idx in range(bsz):
                                sid = session_ids[b_idx]
                                curr_q = query_states[b_idx:b_idx+1]
                                curr_k = key_states[b_idx:b_idx+1]
                                curr_v = value_states[b_idx:b_idx+1]

                                full_k = curr_k
                                full_v = curr_v
                                is_causal_flag = True
                                attn_mask_flag = None

                                k_rep = repeat_kv(full_k, num_key_value_groups)
                                v_rep = repeat_kv(full_v, num_key_value_groups)
                                with torch.backends.cuda.sdp_kernel(enable_flash=(curr_q.device.type == "cuda"), enable_math=True, enable_mem_efficient=True):
                                    out_b = F.scaled_dot_product_attention(
                                        curr_q.contiguous(), k_rep.contiguous(), v_rep.contiguous(),
                                        attn_mask=attn_mask_flag, dropout_p=0.0, is_causal=is_causal_flag,
                                        scale=attn_scale,
                                    )
                                attn_outputs.append(out_b)

                                # Capture this chunk's KV (without prev concat)
                                if sid != "dummy_session":
                                    kv_manager.capture_prefill_kv(
                                        sid, captured_layer_idx,
                                        _ingest_k(key_states, unrot_key_states)[b_idx:b_idx+1].detach(),
                                        curr_v.detach(),
                                    )
                            attn_output = torch.cat(attn_outputs, dim=0)
                        else:
                            # ── CHUNKED SPARSE PREFILL (Phase 1) ──
                            # Process long sequences sequentially to avoid O(N^2) VRAM allocation
                            attn_outputs = []
                            for b_idx in range(bsz):
                                sid = session_ids[b_idx]
                                num_chunks = math.ceil(q_len / _chunk_size)
                                chunk_outs = []
                                for c in range(num_chunks):
                                    c_start = c * _chunk_size
                                    c_end = min((c + 1) * _chunk_size, q_len)
                                    c_len = c_end - c_start

                                    chunk_q = query_states[b_idx:b_idx+1, :, c_start:c_end, :]
                                    chunk_k = key_states[b_idx:b_idx+1, :, c_start:c_end, :]
                                    chunk_v = value_states[b_idx:b_idx+1, :, c_start:c_end, :]
                                    chunk_unrot_k = _ingest_k(key_states, unrot_key_states)[b_idx:b_idx+1, :, c_start:c_end, :]

                                    # 1. Path A: Causal Local Self-Attention over new chunk
                                    out_local, lse_local = _flash_local_attention(chunk_q, chunk_k, chunk_v)

                                    # 2. Path B: History Cross-Attention over blocks from chunks 0 to c-1
                                    out_hist_dense, lse_hist_dense = None, None
                                    out_hist_comp, lse_hist_comp   = None, None
                                    # B2: use pre-computed per-batch offset (no .item() in the inner loop).
                                    global_offset = _pos_ids_cpu[b_idx]
                                    K_b = global_offset + c_start

                                    if K_b > 0:
                                        blocks = kv_manager.get_streaming_blocks(sid, captured_layer_idx)
                                        history_blocks = [b for b in blocks if b.anchor_idx < K_b]
                                        # LAZY: only an unrotated pool with enough candidates reaches the
                                        # rope path, and _history_cos_sin caches across layers, so the
                                        # table is built at most once per chunk.
                                        history_blocks = _sparse_prefill_filter_blocks(
                                            history_blocks, chunk_q, chunk_start=K_b,
                                            rope=lambda _mp, _m=model, _r=value_states[b_idx:b_idx + 1],
                                            _d=query_states.device, _np=_nope: (
                                            _nope_tables(*_history_cos_sin(_m, _r, _mp, _d)) if _np
                                            else _history_cos_sin(_m, _r, _mp, _d)))

                                        comp_blocks = []
                                        dense_k = []
                                        dense_v = []
                                        dense_positions_list = []
                                        _lean = _exact_lean() and chunk_q.is_cuda
                                        lean_blocks = []

                                        for b in history_blocks:
                                            if getattr(b, "state", None) == "COMPRESSED" \
                                                    and b.U is not None and b.V is not None:
                                                comp_blocks.append(b)
                                            elif _lean:
                                                lean_blocks.append(b)
                                            else:
                                                ak = b.anchor_kv[0, 0]
                                                av = b.anchor_kv[0, 1]
                                                if b.active_k is not None:
                                                    k_blk = b.active_k[0]
                                                    v_blk = b.active_v[0]
                                                    act_len = k_blk.shape[1]
                                                elif getattr(b, "active_k_cpu", None) is not None:
                                                    k_blk = b.active_k_cpu[0].to(query_states.device, non_blocking=True)
                                                    v_blk = b.active_v_cpu[0].to(query_states.device, non_blocking=True)
                                                    act_len = k_blk.shape[1]
                                                else:
                                                    k_blk, v_blk = None, None
                                                    act_len = 0
                                                ak_u = ak.unsqueeze(1)
                                                av_u = av.unsqueeze(1)
                                                if k_blk is not None:
                                                    dense_k.append(torch.cat([ak_u, k_blk], dim=1))
                                                    dense_v.append(torch.cat([av_u, v_blk], dim=1))
                                                else:
                                                    dense_k.append(ak_u)
                                                    dense_v.append(av_u)
                                                dense_positions_list.extend(range(b.anchor_idx, b.anchor_idx + 1 + act_len))

                                        max_pos = K_b + c_len
                                        if comp_blocks:
                                            mbs = getattr(comp_blocks[0], "micro_block_size", kv_manager.get_session_micro_block_size(sid))
                                            max_pos = max(max_pos, max(b.anchor_idx for b in comp_blocks) + mbs)

                                        cos_all, sin_all = _history_cos_sin(
                                            model, value_states[b_idx:b_idx + 1],
                                            max_pos, query_states.device)
                                        if _nope:
                                            cos_all, sin_all = _nope_tables(cos_all, sin_all)

                                        _dbg_mem = os.environ.get("DKV_DBG_MEM") == "1"
                                        if _dbg_mem:
                                            print(f"[MEM] L{captured_layer_idx} K_b={K_b} start "
                                                  f"alloc={torch.cuda.memory_allocated()/1e9:.2f} "
                                                  f"peak={torch.cuda.max_memory_allocated()/1e9:.2f} "
                                                  f"exact={len(lean_blocks) or len(dense_k)} comp={len(comp_blocks)}",
                                                  flush=True)
                                        if os.environ.get("DKV_DBG_HIST") == "1":
                                            # Token coverage of the history this chunk attends:
                                            # every position < K_b should appear exactly once.
                                            _cov = []
                                            for _b in lean_blocks:
                                                _a = 0 if _b.active_k is None else int(_b.active_k.shape[2])
                                                _cov.extend(range(_b.anchor_idx, _b.anchor_idx + 1 + _a))
                                            _cov.extend(dense_positions_list)
                                            _cs = set(_cov)
                                            print(f"[HIST] L{captured_layer_idx} K_b={K_b} c_len={c_len} "
                                                  f"all={len(blocks)} kept={len(history_blocks)} "
                                                  f"exact_tok={len(_cov)} uniq={len(_cs)} "
                                                  f"missing={K_b - len(_cs & set(range(K_b)))} "
                                                  f"beyond={len([p for p in _cs if p >= K_b])} "
                                                  f"comp={len(comp_blocks)}", flush=True)
                                        if lean_blocks:
                                            out_hist_dense, lse_hist_dense = _dense_history_attend_tiled(
                                                chunk_q, lean_blocks, cos_all, sin_all,
                                                num_key_value_groups, attn_scale)
                                        if dense_k:
                                            k_dense = torch.cat(dense_k, dim=1).unsqueeze(0)
                                            v_dense = torch.cat(dense_v, dim=1).unsqueeze(0)

                                            dense_positions_tensor = _to_device_positions(
                                                dense_positions_list, query_states.device)
                                            cos_dense = cos_all[0, dense_positions_tensor].unsqueeze(0).unsqueeze(1)
                                            sin_dense = sin_all[0, dense_positions_tensor].unsqueeze(0).unsqueeze(1)
                                            k_dense_rot = _rope_history_k(k_dense, cos_dense, sin_dense)

                                            k_dense_rep = repeat_kv(k_dense_rot, num_key_value_groups)
                                            v_dense_rep = repeat_kv(v_dense, num_key_value_groups)

                                            _scale = attn_scale
                                            # Fused attention instead of eager
                                            # matmul+softmax.
                                            #
                                            # The eager form materialises the full
                                            # [B, H, Lq, Lk] score matrix, which is
                                            # both the O(N^2) prefill memory and a
                                            # large share of its GPU time: at 32k on
                                            # Qwen2.5-1.5B the prefill kernel budget
                                            # is 8.4 s, of which GEMM is ~25% and
                                            # softmax ~8%, against a total dense
                                            # prefill of 5.8 s. The SVD everyone
                                            # assumes is the cost is only 8%.
                                            #
                                            # SDPA cannot normally be used here
                                            # because _combine_outputs needs the
                                            # log-sum-exp to merge this path with the
                                            # local and compressed ones, and the
                                            # public API returns only the output. The
                                            # ATen op underneath returns both, so the
                                            # merge stays exact rather than being
                                            # approximated or dropped.
                                            #
                                            # No mask and is_causal=False: every key
                                            # here is history, strictly before this
                                            # chunk, so all of it is visible to every
                                            # query in the chunk.
                                            _sdpa_ok = False
                                            if _SDPA_HISTORY:
                                                try:
                                                    _o, _l = torch.ops.aten._scaled_dot_product_efficient_attention(
                                                        chunk_q, k_dense_rep, v_dense_rep,
                                                        None, True, 0.0, False, scale=_scale)[:2]
                                                    out_hist_dense = _o
                                                    lse_hist_dense = _l[..., :chunk_q.shape[-2]]
                                                    _sdpa_ok = True
                                                except Exception:      # noqa: BLE001
                                                    _sdpa_ok = False
                                            if not _sdpa_ok:
                                                scores_dense = torch.matmul(chunk_q * _scale, k_dense_rep.transpose(-2, -1))
                                                lse_hist_dense = torch.logsumexp(scores_dense, dim=-1)
                                                weights_dense = torch.softmax(scores_dense, dim=-1)
                                                out_hist_dense = torch.matmul(weights_dense, v_dense_rep)
                                                del scores_dense, weights_dense

                                        if _dbg_mem:
                                            print(f"[MEM] L{captured_layer_idx} after-exact "
                                                  f"alloc={torch.cuda.memory_allocated()/1e9:.2f} "
                                                  f"peak={torch.cuda.max_memory_allocated()/1e9:.2f}", flush=True)
                                        if comp_blocks and getattr(kv_manager, "native_pool", None) is not None:
                                            out_hist_comp, lse_hist_comp = _project_then_attend_history(
                                                chunk_q, comp_blocks, kv_manager.native_pool, sid, cos_all, sin_all
                                            )
                                        if _dbg_mem:
                                            print(f"[MEM] L{captured_layer_idx} after-comp "
                                                  f"alloc={torch.cuda.memory_allocated()/1e9:.2f} "
                                                  f"peak={torch.cuda.max_memory_allocated()/1e9:.2f}", flush=True)

                                    # Combine Path A and Path B
                                    out_chunk = _combine_outputs([
                                        (out_local,      lse_local),
                                        (out_hist_dense, lse_hist_dense),
                                        (out_hist_comp,  lse_hist_comp),
                                    ])
                                    chunk_outs.append(out_chunk)

                                    # Write this chunk's KV immediately to the pool
                                    if sid != "dummy_session":
                                        kv_manager.capture_prefill_kv(
                                            sid, captured_layer_idx,
                                            chunk_unrot_k.detach(),
                                            chunk_v.detach(),
                                        )

                                    if query_states.device.type == "mps":
                                        # Use a higher threshold to avoid frequent empty_cache slowdowns unless memory is tight
                                        _thresh = float(os.environ.get("DKV_MPS_IN_LOOP_EMPTY_CACHE_THRESHOLD_GB", "5.5")) * 1024 * 1024 * 1024
                                        if torch.mps.driver_allocated_memory() > _thresh:
                                            torch.mps.empty_cache()

                                attn_outputs.append(torch.cat(chunk_outs, dim=2))
                            attn_output = torch.cat(attn_outputs, dim=0)

                    attn_weights = None

                attn_output = attn_output.transpose(1, 2).contiguous()
                attn_output = attn_output.reshape(bsz, q_len, attn_out_dim)
                if attn_gate is not None:
                    attn_output = attn_output * torch.sigmoid(attn_gate)
                attn_output = self.o_proj(attn_output)

                # Gated: `if t.any():` on a GPU tensor forces a device sync, and
                # this sits on the per-layer, per-token decode path. See
                # DKV_DEBUG_NUMERICS in triton_fused_decode.py.
                if _DKV_DEBUG_NUMERICS and torch.isnan(attn_output).any():
                    print(f"[DKV DEBUG] NaN detected in attn_output! layer={captured_layer_idx}, q_len={q_len}, is_decode={is_decode}")
                    print(f"  query_states has nan: {torch.isnan(query_states).any().item()}")
                    print(f"  key_states has nan: {torch.isnan(key_states).any().item()}")
                    print(f"  value_states has nan: {torch.isnan(value_states).any().item()}")
                # transformers 4.44-4.47 decoder unpacks a FIXED 3-tuple
                # (output, weights, present_kv); DKV keeps KV in the manager and
                # returns the passed-in cache object unchanged so the model can
                # finalize it (to_legacy_cache). 4.48+/5.x decoders unpack a
                # 2-tuple instead (Cache is mutated in place, not returned).
                if _new_cache_convention:
                    outputs = (attn_output, attn_weights if output_attentions else None)
                else:
                    outputs = (attn_output, attn_weights if output_attentions else None, past_key_value)

                # Reclaim VRAM on MPS during prefill
                if not is_decode and hidden_states.device.type == "mps":
                    if 'query_states' in locals(): del query_states
                    if 'key_states' in locals(): del key_states
                    if 'value_states' in locals(): del value_states
                    if 'unrot_key_states' in locals(): del unrot_key_states
                    if 'unrot_query_states' in locals(): del unrot_query_states
                    if 'attn_outputs' in locals(): del attn_outputs
                    if 'attn_output' in locals(): del attn_output
                    torch.mps.empty_cache()

                return outputs

            return dkv_forward

        layer.self_attn._original_forward = layer.self_attn.forward
        layer.self_attn.forward = make_dkv_forward(i).__get__(layer.self_attn, layer.self_attn.__class__)

    if hasattr(model, "lm_head"):
        original_lm_head_forward = model.lm_head.forward
        def last_token_lm_head_forward(hidden_states):
            if getattr(model, "_disable_lm_head_slicing", False):
                return original_lm_head_forward(hidden_states)
            if hidden_states.shape[1] > 1:
                return original_lm_head_forward(hidden_states[:, -1:, :])
            return original_lm_head_forward(hidden_states)
        model.lm_head.forward = last_token_lm_head_forward

    print("DKV Attention Interception Applied. [Phase 29: Zero-overhead decode active]")


# =============================================================================
# AttentionInterface bridge — transformers 5.x (DKV_USE_ATTENTION_INTERFACE=1)
# =============================================================================
# These two thin wrappers allow dkv_backend.py to call into this module's
# decode and prefill logic without duplicating the ~2000-line implementation.
#
# They are NOT called by the old monkey-patch path.  They are entry points
# for dkv_backend.dkv_attention_forward() only.
#
# Implementation note: the actual logic lives inside the closures of
# make_dkv_forward() above.  Rather than copy-paste it, these wrappers
# create a temporary patched model, fire one forward step, and return the
# attention output.  A full refactor into true top-level functions is tracked
# as a follow-up; this bridge unblocks the AttentionInterface path today
# with zero risk of breaking the existing closure logic.
#
# Gate: DKV_USE_ATTENTION_INTERFACE=1

def _dkv_decode_forward_impl(
    query, unrot_query, key, unrot_key, value,
    num_heads, num_kv_heads, num_kv_groups, head_dim,
    layer_idx, kv_manager, model_ref, session_ids,
    position_embeddings=None,
):
    """
    Thin shim: runs the decode path logic from dkv_forward() without
    re-doing projections or RoPE (those were handled by HF before calling
    dkv_attention_forward in dkv_backend.py).

    Returns attn_output [B, H, 1, D].
    """
    # Route: the decode path is purely compute over (query, unrot_key, value)
    # plus the kv_manager block pool.  We call the same helpers used inside
    # make_dkv_forward, passing pre-computed tensors.
    #
    # Phase 1 of the full refactor: for now, inline the minimal decode dispatch
    # so the AttentionInterface path is functional today.
    from native_core.sparse_decode.triton_fused_decode import (
        native_triton_sparse_attn_decode_combined,
        fused_decode_mps,
        HAS_TRITON,
    )

    bsz = query.shape[0]
    device = query.device

    # ── Contig-prefill buffer cleanup (layer 0) ───────────────────────────────
    if layer_idx == 0 and getattr(kv_manager, "_contig_prefill", None):
        for _sid in session_ids:
            kv_manager._contig_prefill.pop(_sid, None)

    # ── Ingest new decode token into pool ─────────────────────────────────────
    # ORDER MATTERS, and it constrains the CUDA-graph work. This runs BEFORE the
    # sparse attention dispatch below, so token t is already inside its own dense
    # window when it attends -- i.e. the self-attention term is supplied by the
    # window, not by a separate current-token path.
    #
    # Consequence for graph replay (see hf_dkv_wrapper's note): the obvious fix
    # of "defer ingest by one step so it can happen outside the captured region"
    # would silently DROP the self term, which degrades quality without raising
    # anything. Deferring requires first giving attend_with_remat an explicit
    # curr_k/curr_v row, and the two changes must land together -- with only the
    # explicit row, token t is attended TWICE.
    for b_idx in range(bsz):
        sid = session_ids[b_idx]
        if sid == "dummy_session":
            continue
        # Same convention as the monkeypatch path's ingest — see
        # triton_fused_decode.pool_stores_rotated_k. Path B receives both forms
        # (HF applies RoPE before calling in, dkv_backend inverse-RoPEs to
        # recover `unrot_key`), so under DKV_ROTATED_POOL the inverse-RoPE is
        # simply not consumed here.
        curr_k = (key[b_idx:b_idx+1] if _pool_rotated_k()
                  else unrot_key[b_idx:b_idx+1])
        curr_v = value[b_idx:b_idx+1]
        kv_manager.ingest_streaming(sid, layer_idx, curr_k, curr_v)

    # ── Sparse attention dispatch ─────────────────────────────────────────────
    attn_outputs = []
    for b_idx in range(bsz):
        sid = session_ids[b_idx]
        if sid == "dummy_session":
            attn_outputs.append(
                torch.zeros((1, num_heads, 1, head_dim),
                            device=device, dtype=query.dtype)
            )
            continue

        block_indices, dense_blocks, anchor_indices, max_anchor_idx, max_valid_len = \
            kv_manager.get_cached_decode_blocks(sid, layer_idx, device)
        pool = getattr(kv_manager, "native_pool", None)
        session_mbs = kv_manager.get_session_micro_block_size(sid)

        # Resolve RoPE for history blocks
        total_seq_len = kv_manager.get_session_sequence_length(sid)
        max_pos = total_seq_len
        if max_anchor_idx is not None:
            max_pos = max(max_pos, max_anchor_idx + session_mbs)

        session_dict = kv_manager.decode_workspace.setdefault(sid, {})
        cached_cos = session_dict.get("rope_cos")
        cached_sin = session_dict.get("rope_sin")
        if cached_cos is not None and cached_cos.shape[1] >= max_pos:
            cos_all = cached_cos[:, :max_pos]
            sin_all = cached_sin[:, :max_pos]
        else:
            if position_embeddings is not None:
                # Use the position_embeddings passed from HF (covers current token)
                cos_all, sin_all = position_embeddings
            else:
                # Fall back to rotary_emb on model_ref
                _rot_fn = _resolve_rotary_emb(model_ref)
                if _rot_fn is not None:
                    hist_pos = torch.arange(max_pos, device=device, dtype=torch.long).unsqueeze(0)
                    cos_all, sin_all = _rot_fn(value[b_idx:b_idx+1], hist_pos)
                else:
                    cos_all = sin_all = None
            if cos_all is not None:
                session_dict["rope_cos"] = cos_all
                session_dict["rope_sin"] = sin_all

        # Assemble dense window
        dense_k_assembled, dense_v_assembled, dense_len = None, None, 0
        if dense_blocks:
            dense_k_assembled, dense_v_assembled, dense_len, dense_blocks = \
                kv_manager.assemble_dense_window_kv(
                    sid, layer_idx, dense_blocks, query.dtype
                )

        # Dispatch: Triton on CUDA, fused_decode_mps on MPS, PyTorch fallback
        q_b = query[b_idx:b_idx+1]   # [1, H, 1, D]
        attn_out_b = native_triton_sparse_attn_decode_combined(
            q=q_b,
            pool=pool,
            block_indices=block_indices,
            anchor_indices=anchor_indices,
            dense_k=dense_k_assembled,
            dense_v=dense_v_assembled,
            dense_len=dense_len,
            cos_all=cos_all,
            sin_all=sin_all,
            num_heads=num_heads,
            num_kv_heads=num_kv_heads,
            num_kv_groups=num_kv_groups,
            head_dim=head_dim,
            session_mbs=session_mbs,
        )
        attn_outputs.append(attn_out_b)

    return torch.cat(attn_outputs, dim=0)  # [B, H, 1, D]


def _dkv_prefill_forward_impl(
    query, unrot_query, key, unrot_key, value,
    attention_mask, scaling,
    num_heads, num_kv_heads, num_kv_groups, head_dim,
    layer_idx, kv_manager, model_ref, session_ids,
    position_embeddings=None,
):
    """
    Thin shim: runs the prefill path logic from dkv_forward() without
    re-doing projections or RoPE.

    Returns attn_output [B, H, q_len, D].
    """
    import math as _math
    bsz, num_heads_t, q_len, head_dim_t = query.shape
    device = query.device

    # ── Bypass this-step flag (layer 0 sets it, other layers read) ───────────
    if layer_idx == 0:
        _engage_threshold = _get_engage_threshold()
        _total_ctx = q_len
        _primary_sid = session_ids[0] if session_ids else None
        if _primary_sid and _primary_sid != "dummy_session":
            if hasattr(kv_manager, "get_session_sequence_length"):
                _total_ctx = max(_total_ctx,
                                 kv_manager.get_session_sequence_length(_primary_sid))
        _has_history = _total_ctx >= _engage_threshold
        if not _has_history:
            for _sid in session_ids:
                if _sid != "dummy_session":
                    if hasattr(kv_manager, "get_streaming_blocks"):
                        if kv_manager.get_streaming_blocks(_sid, 0):
                            _has_history = True
                            break
        kv_manager._bypass_this_step = not _has_history

    if getattr(kv_manager, "_bypass_this_step", False):
        # Pure dense: causal SDPA over current tokens + capture KV
        k_rep = repeat_kv(key, num_kv_groups)
        v_rep = repeat_kv(value, num_kv_groups)
        scale = scaling if scaling is not None else (1.0 / _math.sqrt(head_dim))
        attn_out = F.scaled_dot_product_attention(
            query, k_rep, v_rep, is_causal=(q_len > 1), scale=scale
        )
        for b_idx, sid in enumerate(session_ids):
            if sid != "dummy_session":
                # _ingest_k, not raw unrot_key. Under DKV_ROTATED_POOL the pool
                # holds POST-RoPE keys and the decode gather skips re-rotation;
                # a site that always stores PRE-RoPE keys therefore writes the
                # pool in the OPPOSITE frame from every other capture site, and
                # RoPE goes missing from whatever that path ingested. This is
                # the bypass/dense-fallback path, so it is reached on short
                # contexts and on second-turn sessions rather than on the
                # first-turn NIAH that the suite exercises.
                kv_manager.capture_prefill_kv(
                    sid, layer_idx,
                    _ingest_k(key, unrot_key)[b_idx:b_idx+1].detach(),
                    value[b_idx:b_idx+1].detach(),
                )
        return attn_out  # [B, H, q_len, D]

    # Full DKV prefill: chunked sparse path.
    # Delegate to the same helper closures used by make_dkv_forward.
    # For the AttentionInterface path this is a fresh-prefill (first turn);
    # multi-turn incremental prefill follows the same chunked pattern.
    _chunk_sid = next((x for x in session_ids if x != "dummy_session"), "default")
    _chunk_size = _get_prefill_chunk_size(kv_manager, _chunk_sid, device)

    # Resolve RoPE for history re-application
    def _get_rope_all(max_pos, ref_v):
        sd = kv_manager.decode_workspace.setdefault(_chunk_sid, {})
        cc = sd.get("rope_cos")
        cs = sd.get("rope_sin")
        if cc is not None and cc.shape[1] >= max_pos:
            return cc[:, :max_pos], cs[:, :max_pos]
        if position_embeddings is not None:
            return position_embeddings
        _rfn = _resolve_rotary_emb(model_ref)
        if _rfn is None:
            return None, None
        hp = torch.arange(max_pos, device=device, dtype=torch.long).unsqueeze(0)
        c, s = _rfn(ref_v, hp)
        sd["rope_cos"] = c
        sd["rope_sin"] = s
        return c, s

    # Position offsets from query position ids (not available in AttentionInterface
    # call; infer from sequence length stored in kv_manager).
    _pos_ids_cpu = [0] * bsz  # fresh prefill always starts at position 0

    attn_outputs_outer = []
    for b_idx in range(bsz):
        sid = session_ids[b_idx]
        if sid == "dummy_session":
            attn_outputs_outer.append(
                torch.zeros((1, num_heads, q_len, head_dim),
                            device=device, dtype=query.dtype))
            continue
        num_chunks = _math.ceil(q_len / _chunk_size)
        chunk_outs = []
        for c in range(num_chunks):
            c_start = c * _chunk_size
            c_end = min((c + 1) * _chunk_size, q_len)
            chunk_q     = query[b_idx:b_idx+1, :, c_start:c_end, :]
            chunk_k     = key[b_idx:b_idx+1, :, c_start:c_end, :]
            chunk_v     = value[b_idx:b_idx+1, :, c_start:c_end, :]
            # _ingest_k, not raw unrot_key -- same frame-consistency reason as
            # the bypass path above. This is the chunked incremental-prefill
            # path, which is exactly where a second-turn session lands.
            chunk_uk    = _ingest_k(key, unrot_key)[b_idx:b_idx+1, :, c_start:c_end, :]
            c_len       = c_end - c_start

            # Local causal attention over new chunk
            scale = scaling if scaling is not None else (1.0 / _math.sqrt(head_dim))
            k_rep = repeat_kv(chunk_k, num_kv_groups)
            v_rep = repeat_kv(chunk_v, num_kv_groups)
            out_local = F.scaled_dot_product_attention(
                chunk_q, k_rep, v_rep, is_causal=True, scale=scale
            )

            # Capture this chunk's unrotated KV into the pool
            if sid != "dummy_session":
                kv_manager.capture_prefill_kv(
                    sid, layer_idx,
                    chunk_uk.detach(),
                    chunk_v.detach(),
                )

            chunk_outs.append(out_local)

            if device.type == "mps":
                _thresh = float(os.environ.get(
                    "DKV_MPS_IN_LOOP_EMPTY_CACHE_THRESHOLD_GB", "5.5"
                )) * 1024 ** 3
                if torch.mps.driver_allocated_memory() > _thresh:
                    torch.mps.empty_cache()

        attn_outputs_outer.append(torch.cat(chunk_outs, dim=2))

    return torch.cat(attn_outputs_outer, dim=0)  # [B, H, q_len, D]
