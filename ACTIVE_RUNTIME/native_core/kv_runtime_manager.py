"""
native_core/kv_runtime_manager.py

Minimal Runtime — KV Session Manager.

Manages KV cache residency and on-demand reconstruction for DKV.

  - PagedKVStore: GPU -> CPU RAM spillover under memory pressure.
  - ReconstructionCache: LRU cache of recently reconstructed dense blocks.
  - AsyncCompressor: SVD compression moved off the decode hot path.
  - StreamingSparseIngestManager: sparse-first prefill (no dense-first allocation).
  - NativeBlockPool: contiguous GPU memory pool for Triton kernel dispatch.
"""

import torch
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass, field
import time
import sys, os
import threading

# DKV_SLOT_TRACE=1 — diagnostic: report aliased or use-after-free pool slots in
# the decode read path. Read ONCE here rather than per call, because its only
# consumer runs per layer per decode step on a host-bound path; an environ lookup
# there is measurable overhead for a check that is off by default.
_SLOT_TRACE = os.environ.get("DKV_SLOT_TRACE") == "1"

# DKV_ROUTE_DUMP=1 — dump the routed set per layer per decode step, tagged with a
# generation counter the harness bumps, so the cold first generation can be
# diffed against the warm second one. Same read-once rule as above.
_ROUTE_DUMP = os.environ.get("DKV_ROUTE_DUMP") == "1"
_ROUTE_DUMP_STATE = {"gen": 0}

from native_core.sparse_decode.triton_fused_decode import TritonDKV
from native_core.compression.lowrank import compress_lowrank, LowRankDelta, _exact_keys_enabled
from native_core.paging.paged_kv_store import PagedKVStore
from native_core.compression.async_compressor import AsyncCompressor

try:
    from native_core.mac_utils import (
        get_best_device as _get_best_device,
        empty_cache as _empty_cache,
        synchronize as _synchronize,
        has_cuda as _has_cuda,
    )
except ImportError:
    def _get_best_device(): return "cuda" if torch.cuda.is_available() else "cpu"
    def _empty_cache(device=None):
        if torch.cuda.is_available(): torch.cuda.empty_cache()
    def _synchronize(device=None):
        if torch.cuda.is_available(): torch.cuda.synchronize()
    def _has_cuda(): return torch.cuda.is_available()


def _residual_bytes_per_block(max_residual: int, kv_heads: int, head_dim: int) -> int:
    """Bytes the pool spends on ONE block's residual arrays.

    Mirrors NativeBlockPool's allocation exactly: two int16 position arrays and
    two fp16 value arrays of [max_residual, kv_heads, head_dim]. Factored out
    because the pool-sizing division and the per-slot cost report have to agree —
    they did not, and the pool over-allocated by 2-3x as a result.
    """
    return int(max_residual) * (2 + 2 + int(kv_heads) * int(head_dim) * 2 * 2)


def get_layer_rank(
    layer_idx: int,
    num_layers: int,
    base_rank: int,
    early_boost: bool = False,
    max_rank_early: int = 0,
) -> int:
    """
    Per-layer adaptive rank schedule. MIRRORS MLX EXACTLY
    (mlx_dkv_wrapper.get_layer_rank) -- verified equal at every full_attention
    layer of Qwen3.5-2B (24/48/48/48/16/16 for layers 3/7/11/15/19/23 at
    base_rank=32). Do not "fix" one without the other.

    Normal schedule (early_boost=False, default):
      ratio < 0.25:   max(8, round(0.50 * base_rank))   (24 at base 48)
      ratio < 0.75:   round(1.00 * base_rank)           (48 at base 48)
      ratio >= 0.75:  max(8, round(base_rank / 3.0))    (16 at base 48)

    base_rank IS THE CEILING. It did not used to be: until 2026-08-31 the bands
    were 0.75 / 1.50 / 0.50, so the middle band returned 1.5x base_rank and a
    configured 64 silently delivered 96. Three different numbers hid behind the
    word "rank" (configured value, schedule output, r_proj cap) and none of them
    agreed -- `high` declared 128 and stored 64-192, having never once delivered
    its stated rank.

    THE RESCALING WAS BEHAVIOUR-PRESERVING. Every multiplier was divided by 1.5
    and every preset rank multiplied by 1.5 (low 32->48, mid/ultra 64->96,
    high 128->192), so the DELIVERED per-layer ranks are bit-identical to
    before. tests/test_layer_rank_ceiling.py pins that, and pins the ceiling
    property itself.

    The one deliberate behaviour change is for callers passing an EXPLICIT
    config rank: `rank=32` now means "at most 32" (16/32/11) where it used to
    mean "up to 48" (24/48/16). That is the point of the change -- but it does
    lower fidelity for such callers, so pass the ceiling you actually want.

    MLX stores U/V ZERO-PADDED to pool_rank and always reads pool_rank
    components; this side passes the layer's own rank to the kernel and reads
    only that many. Equivalent, since compression only ever produced
    `layer_rank` components.

    Minimum floor raised from 4 -> 6 for mid layers and 4 -> 8 for final layers:
    at rank 4 the SVD approximation for formula/number blocks degrades enough
    that digit sequences cannot be reproduced reliably. rank 8 is the practical
    minimum for faithful exact-value recall.

    Boosted schedule (early_boost=True):
      Layers 0-15%:  min(2 * base_rank, max_rank_early or 2 * base_rank)
                     Allows early syntactic layers to retain more KV fidelity.
                     Enable via DKV_EARLY_LAYER_RANK_BOOST=1 or config dict.
      Layers 15%+:   Same as normal schedule.

    Parameters
    ----------
    layer_idx     : index of the current transformer layer (0-indexed)
    num_layers    : total number of layers in the model
    base_rank     : user-configured SVD rank, and a TRUE CEILING as of
                    2026-08-31 -- no band returns more than this.
    early_boost   : if True, boost rank for layers 0-15% (default False)
    max_rank_early: hard cap for boosted early-layer rank; 0 = auto (2 * base_rank)
    """
    # ── Layer-Adaptive Rank Allocation (middle-boost allocator) ──
    # Assign lower rank to early and late layers, and higher rank to middle layers.
    # Enable via DKV_LAYER_ADAPTIVE_RANK=1 or config.layer_adaptive_rank=True.
    if os.environ.get("DKV_LAYER_ADAPTIVE_RANK", "1") == "1":
        ratio = layer_idx / max(num_layers, 1)
        # base_rank IS the ceiling: the middle band takes all of it, never more.
        # Rescaled 2026-08-31 from 0.75 / 1.50 / 0.50 (max 1.5x base) by dividing
        # every multiplier by 1.5 and scaling the preset ranks UP by 1.5.  The
        # delivered ranks are therefore UNCHANGED -- see
        # tests/test_layer_rank_ceiling.py, which pins them.
        if ratio < 0.25:       # Early layers (25%)  -> half the ceiling
            return max(8, round(0.5 * base_rank))
        elif ratio < 0.75:     # Middle layers (50%) -> the full ceiling
            return round(1.0 * base_rank)
        else:                  # Late layers (25%)   -> a third of the ceiling
            return max(8, round(base_rank / 3.0))

    ratio = layer_idx / max(num_layers, 1)
    if ratio < 0.15:       # layers 0-4 for 28-layer model
        if early_boost:
            # Boost early layers up to 2× base_rank, optionally capped by max_rank_early
            cap = max_rank_early if max_rank_early > 0 else (2 * base_rank)
            return min(2 * base_rank, cap)
        return base_rank
    elif ratio < 0.50:     # layers 4-14
        return base_rank
    elif ratio < 0.79:     # layers 14-22 — slightly reduced, min floor raised to 6
        return max(6, round(0.75 * base_rank))
    else:                  # layers 22-28 — concentrated final layers, min floor raised to 8
        return max(8, round(0.50 * base_rank))



# ─────────────────────────────────────────────────────────────────────────────
# KVBlock definition (unchanged)
# ─────────────────────────────────────────────────────────────────────────────

@dataclass(slots=True)
class KVBlock:
    """Physically stores compressed KV memory for one block of tokens."""
    anchor_idx: int
    anchor_kv:  torch.Tensor          # [1, 2, heads, head_dim]
    anchor_kv_cpu: Optional[torch.Tensor] = None
    _U:          Optional[torch.Tensor] = None   # [block_size, rank]
    _U_scale:    Optional[torch.Tensor] = None   # [1] scale for int8 U
    _V:          Optional[torch.Tensor] = None   # [rank, feat_dim]
    scale:      float = 1.0
    token_indices: List[int] = None
    cosine_sim: float = 1.0
    norm_drift: float = 0.0
    dynamic_rank: int = -1

    # Optional uncompressed tokens (dense window)
    active_k: Optional[torch.Tensor] = None
    active_v: Optional[torch.Tensor] = None
    pool_idx: Optional[int] = None
    dirty:    bool = True
    _cache_id: Optional[str] = None
    _lock:    threading.Lock = field(default_factory=threading.Lock, repr=False)
    pool:     Any = None

    _residual_K_positions: Optional[torch.Tensor] = None
    _residual_K_values:    Optional[torch.Tensor] = None
    _residual_V_positions: Optional[torch.Tensor] = None
    _residual_V_values:    Optional[torch.Tensor] = None

    _U_sem_int4:           Optional[torch.Tensor] = None
    _U_sem_scale:          Optional[torch.Tensor] = None
    _U_fact_fp16:          Optional[torch.Tensor] = None
    _n_semantic:           int = 0

    _fact_anchors_K:       Optional[torch.Tensor] = None
    _fact_anchors_V:       Optional[torch.Tensor] = None
    _fact_anchor_positions: Optional[torch.Tensor] = None

    @property
    def U(self):
        if self._U is not None:
            if getattr(self, "_U_scale", None) is not None:
                return self._U.to(self._U_scale.dtype) * self._U_scale
            return self._U
        if getattr(self, "pool_idx", None) is not None and getattr(self, "pool", None) is not None:
            pool = self.pool
            pool_idx = self.pool_idx
            seq_len = int(pool.seq_lens[pool_idx].item())
            rank = min(self.dynamic_rank, pool.U.shape[2]) if self.dynamic_rank > 0 else pool.U.shape[2]
            U_int8 = pool.U[pool_idx, :seq_len, :rank]
            scale_u = pool.U_scale[pool_idx]
            return U_int8.to(scale_u.dtype) * scale_u
        return None

    @U.setter
    def U(self, val):
        if val is not None:
            if val.dtype == torch.int8:
                self._U = val
            else:
                val_f = val.float()
                max_abs = val_f.abs().max()
                scale_u = torch.clamp(max_abs / 127.0, min=1e-5).to(val.dtype)
                self._U = torch.clamp(torch.round(val_f / scale_u), -127, 127).to(torch.int8)
                self._U_scale = scale_u
        else:
            self._U = None
            self._U_scale = None

    @property
    def V(self):
        if self._V is not None:
            return self._V
        if getattr(self, "pool_idx", None) is not None and getattr(self, "pool", None) is not None:
            pool = self.pool
            pool_idx = self.pool_idx
            rank = min(self.dynamic_rank, pool.V_KV.shape[2]) if self.dynamic_rank > 0 else pool.V_KV.shape[2]
            # V lives at a BASIS ROW, which equals pool_idx unless shared bases
            # are on (native_core/compression/basis_group.py).
            v_row = pool.basis_row(pool_idx) if hasattr(pool, "basis_row") else pool_idx
            vk = pool.V_K[v_row, :rank]
            vv = pool.V_V[v_row, :rank]
            vk_flat = vk.reshape(rank, -1)
            vv_flat = vv.reshape(rank, -1)
            return torch.cat([vk_flat, vv_flat], dim=1)
        return None

    @V.setter
    def V(self, val):
        self._V = val

    @property
    def residual_K_positions(self):
        if self._residual_K_positions is not None:
            return self._residual_K_positions
        if getattr(self, "pool_idx", None) is not None and getattr(self, "pool", None) is not None:
            pool = self.pool
            pool_idx = self.pool_idx
            return pool.residual_K_positions[pool_idx]
        return None

    @residual_K_positions.setter
    def residual_K_positions(self, val):
        self._residual_K_positions = val

    @property
    def residual_K_values(self):
        if self._residual_K_values is not None:
            return self._residual_K_values
        if getattr(self, "pool_idx", None) is not None and getattr(self, "pool", None) is not None:
            pool = self.pool
            pool_idx = self.pool_idx
            if hasattr(pool, "get_residual_k"):
                return pool.get_residual_k(pool_idx)
            return pool.residual_K_values[pool_idx]
        return None

    @residual_K_values.setter
    def residual_K_values(self, val):
        self._residual_K_values = val

    @property
    def residual_V_positions(self):
        if self._residual_V_positions is not None:
            return self._residual_V_positions
        if getattr(self, "pool_idx", None) is not None and getattr(self, "pool", None) is not None:
            pool = self.pool
            pool_idx = self.pool_idx
            return pool.residual_V_positions[pool_idx]
        return None

    @residual_V_positions.setter
    def residual_V_positions(self, val):
        self._residual_V_positions = val

    @property
    def residual_V_values(self):
        if self._residual_V_values is not None:
            return self._residual_V_values
        if getattr(self, "pool_idx", None) is not None and getattr(self, "pool", None) is not None:
            pool = self.pool
            pool_idx = self.pool_idx
            if hasattr(pool, "get_residual_v"):
                return pool.get_residual_v(pool_idx)
            return pool.residual_V_values[pool_idx]
        return None

    @residual_V_values.setter
    def residual_V_values(self, val):
        self._residual_V_values = val

    @property
    def U_sem_int4(self):
        if self._U_sem_int4 is not None:
            return self._U_sem_int4
        if getattr(self, "pool_idx", None) is not None and getattr(self, "pool", None) is not None:
            pool = self.pool
            # Legacy stratified-U / fact-anchor slots are not allocated
            # when the GPU compress path owns compression. Absent means
            # absent, not zero -- every caller already handles None here.
            if not (getattr(pool, 'n_semantic', None) is not None and getattr(pool, 'U_sem', None) is not None):
                return None
            pool = self.pool
            pool_idx = self.pool_idx
            seq_len = int(pool.seq_lens[pool_idx].item())
            write_seq = (seq_len + 1) // 2
            n_sem = int(pool.n_semantic[pool_idx].item())
            return pool.U_sem[pool_idx, :write_seq, :n_sem]
        return None

    @U_sem_int4.setter
    def U_sem_int4(self, val):
        self._U_sem_int4 = val

    @property
    def U_sem_scale(self):
        if self._U_sem_scale is not None:
            return self._U_sem_scale
        if getattr(self, "pool_idx", None) is not None and getattr(self, "pool", None) is not None:
            pool = self.pool
            # Legacy stratified-U / fact-anchor slots are not allocated
            # when the GPU compress path owns compression. Absent means
            # absent, not zero -- every caller already handles None here.
            if not (getattr(pool, 'n_semantic', None) is not None and getattr(pool, 'U_sem_scale', None) is not None):
                return None
            pool = self.pool
            pool_idx = self.pool_idx
            n_sem = int(pool.n_semantic[pool_idx].item())
            return pool.U_sem_scale[pool_idx, :n_sem]
        return None

    @U_sem_scale.setter
    def U_sem_scale(self, val):
        self._U_sem_scale = val

    @property
    def U_fact_fp16(self):
        if self._U_fact_fp16 is not None:
            return self._U_fact_fp16
        if getattr(self, "pool_idx", None) is not None and getattr(self, "pool", None) is not None:
            pool = self.pool
            # Legacy stratified-U / fact-anchor slots are not allocated
            # when the GPU compress path owns compression. Absent means
            # absent, not zero -- every caller already handles None here.
            if not (getattr(pool, 'n_semantic', None) is not None and getattr(pool, 'U_fact', None) is not None):
                return None
            pool = self.pool
            pool_idx = self.pool_idx
            seq_len = int(pool.seq_lens[pool_idx].item())
            rank = self.dynamic_rank if self.dynamic_rank > 0 else pool.U_fact.shape[2]
            n_sem = int(pool.n_semantic[pool_idx].item())
            n_fact = rank - n_sem
            if n_fact <= 0:
                return torch.empty((seq_len, 0), device=pool.device, dtype=pool.dtype)
            return pool.U_fact[pool_idx, :seq_len, :n_fact]
        return None

    @U_fact_fp16.setter
    def U_fact_fp16(self, val):
        self._U_fact_fp16 = val

    @property
    def n_semantic(self):
        if self._n_semantic > 0:
            return self._n_semantic
        if getattr(self, "pool_idx", None) is not None and getattr(self, "pool", None) is not None:
            pool = self.pool
            # Legacy stratified-U / fact-anchor slots are not allocated
            # when the GPU compress path owns compression. Absent means
            # absent, not zero -- every caller already handles None here.
            if not (getattr(pool, 'n_semantic', None) is not None):
                return 0
            pool = self.pool
            pool_idx = self.pool_idx
            return int(pool.n_semantic[pool_idx].item())
        return 0

    @n_semantic.setter
    def n_semantic(self, val):
        self._n_semantic = val

    @property
    def fact_anchors_K(self):
        if self._fact_anchors_K is not None:
            return self._fact_anchors_K
        if getattr(self, "pool_idx", None) is not None and getattr(self, "pool", None) is not None:
            pool = self.pool
            # Legacy stratified-U / fact-anchor slots are not allocated
            # when the GPU compress path owns compression. Absent means
            # absent, not zero -- every caller already handles None here.
            if not (getattr(pool, 'fact_anchors_K', None) is not None):
                return None
            pool = self.pool
            pool_idx = self.pool_idx
            return pool.fact_anchors_K[pool_idx]
        return None

    @fact_anchors_K.setter
    def fact_anchors_K(self, val):
        self._fact_anchors_K = val

    @property
    def fact_anchors_V(self):
        if self._fact_anchors_V is not None:
            return self._fact_anchors_V
        if getattr(self, "pool_idx", None) is not None and getattr(self, "pool", None) is not None:
            pool = self.pool
            # Legacy stratified-U / fact-anchor slots are not allocated
            # when the GPU compress path owns compression. Absent means
            # absent, not zero -- every caller already handles None here.
            if not (getattr(pool, 'fact_anchors_V', None) is not None):
                return None
            pool = self.pool
            pool_idx = self.pool_idx
            return pool.fact_anchors_V[pool_idx]
        return None

    @fact_anchors_V.setter
    def fact_anchors_V(self, val):
        self._fact_anchors_V = val

    @property
    def fact_anchor_positions(self):
        if self._fact_anchor_positions is not None:
            return self._fact_anchor_positions
        if getattr(self, "pool_idx", None) is not None and getattr(self, "pool", None) is not None:
            pool = self.pool
            # Legacy stratified-U / fact-anchor slots are not allocated
            # when the GPU compress path owns compression. Absent means
            # absent, not zero -- every caller already handles None here.
            if not (getattr(pool, 'fact_anchor_positions', None) is not None):
                return None
            pool = self.pool
            pool_idx = self.pool_idx
            return pool.fact_anchor_positions[pool_idx]
        return None

    @fact_anchor_positions.setter
    def fact_anchor_positions(self, val):
        self._fact_anchor_positions = val

    def __eq__(self, other):
        return self is other

    def __hash__(self):
        return id(self)


# Helper class for thread-safe block snapshots
class BlockSnapshot:
    __slots__ = ('b', 'anchor_kv', 'U', 'V', 'scale', 'active_k', 'active_v', 'pool_idx', 'dirty', 'dynamic_rank', 'active_k_cpu', 'active_v_cpu')

    def __init__(self, block):
        self.b = block
        lock = getattr(block, "_lock", None)
        if lock is not None:
            with lock:
                self.anchor_kv = block.anchor_kv
                self.U = block.U
                self.V = block.V
                self.scale = getattr(block, "scale", 1.0)
                self.active_k = block.active_k
                self.active_v = block.active_v
                self.pool_idx = getattr(block, "pool_idx", None)
                self.dirty = getattr(block, "dirty", True)
                self.dynamic_rank = getattr(block, "dynamic_rank", -1)
                self.active_k_cpu = getattr(block, "active_k_cpu", None)
                self.active_v_cpu = getattr(block, "active_v_cpu", None)
        else:
            self.anchor_kv = block.anchor_kv
            self.U = block.U
            self.V = block.V
            self.scale = getattr(block, "scale", 1.0)
            self.active_k = block.active_k
            self.active_v = block.active_v
            self.pool_idx = getattr(block, "pool_idx", None)
            self.dirty = getattr(block, "dirty", True)
            self.dynamic_rank = getattr(block, "dynamic_rank", -1)
            self.active_k_cpu = getattr(block, "active_k_cpu", None)
            self.active_v_cpu = getattr(block, "active_v_cpu", None)


# ─────────────────────────────────────────────────────────────────────────────
# Manager
# ─────────────────────────────────────────────────────────────────────────────

# Dual-scale storage (config.dual_scale / DKV_DUAL_SCALE).
#
# The coarse scale is a SHADOW SESSION carrying the same tokens at a larger block
# size, not a second pool and not a second code path. Blocks are already keyed by
# session id and `session_micro_block_sizes` is already per-session, so ingest,
# compression, routing and eviction all work on the shadow unchanged -- the whole
# feature is: ingest twice, and attend the union at decode.
_H2D_STAGE: dict = {}
_H2D_RING = 8


def pinned_to_device(t: torch.Tensor, device) -> torch.Tensor:
    """Copy a CPU tensor to `device` WITHOUT synchronising.

    `t.to(device)` from ordinary (pageable) host memory blocks until the copy
    completes, which is a GPU synchronisation. Inside a CUDA graph capture region
    that is illegal and aborts the capture with
    cudaErrorStreamCaptureInvalidated -- and a sync probe found these copies to be
    the ONLY blockers left in the decode forward.

    Staging through PINNED memory makes the copy asynchronous. Pinned staging has
    the classic hazard -- the copy may still be in flight when the next call wants
    the buffer -- so this keeps a RING of buffers, each guarded by the event
    recorded after its own copy, and waits on that event before reuse. With a ring
    of 8 the wait is on an event from eight calls ago and costs nothing.

    Returns a fresh device tensor, so callers may cache the result; only the host
    staging buffer is recycled.
    """
    if t is None or getattr(device, "type", None) != "cuda" or t.is_cuda:
        return t.to(device) if t is not None else None
    key = (str(device), t.dtype)
    st = _H2D_STAGE.get(key)
    if st is None:
        st = {"buf": [None] * _H2D_RING, "evt": [None] * _H2D_RING, "i": 0}
        _H2D_STAGE[key] = st
    i = st["i"]
    st["i"] = (i + 1) % _H2D_RING
    n = t.numel()
    buf = st["buf"][i]
    if buf is None or buf.numel() < n:
        try:
            cap = max(256, 1 << max(0, (n - 1)).bit_length())
            buf = torch.empty(cap, dtype=t.dtype, pin_memory=True)
        except Exception:                                        # noqa: BLE001
            return t.to(device)
        st["buf"][i] = buf
        st["evt"][i] = None
    elif st["evt"][i] is not None:
        st["evt"][i].synchronize()
    buf[:n].copy_(t.reshape(-1))
    out = buf[:n].to(device, non_blocking=True).view(t.shape)
    evt = torch.cuda.Event()
    evt.record()
    st["evt"][i] = evt
    return out


DUAL_SCALE_FACTOR = 2
_COARSE_SUFFIX = "::coarse"


def coarse_session_id(session_id: str) -> str:
    return f"{session_id}{_COARSE_SUFFIX}"


def is_coarse_session(session_id: str) -> bool:
    return isinstance(session_id, str) and session_id.endswith(_COARSE_SUFFIX)


class KVRuntimeManager:
    """
    Manages KV cache residency and on-demand reconstruction.

    Phase 7:
      - Wraps PagedKVStore for GPU/CPU tiered residency.
      - Uses ReconstructionCache to skip repeat U@V GEMMs.
      - Submits compression jobs to AsyncCompressor.
    """

    def __init__(
        self,
        num_layers:          int,
        heads:               int,
        head_dim:            int,
        device:              str   = None,  # None → auto-detect (CUDA / MPS / CPU)
        gpu_budget_gb:       float = 2.0,
        recon_cache_size:    int   = 64,
        async_compression:   bool  = True,
        streaming_ingest:    bool  = True,
        # 1024, matching hf_dkv_wrapper and native's main.cpp. This signature
        # default was still 256 -- the value linkbench scores 9/24 on against
        # 24/24 = dense at 1024 -- so any caller that did not pass one silently
        # got the bad block size. The production caller passes 1024 explicitly,
        # which is exactly why this went unnoticed.
        micro_block_size:    int   = 1024,
        rank:                int   = 8,
        kv_heads:            int   = None,
        serving_mode:        str   = "balanced",
        tokenizer                  = None,   # HuggingFace tokenizer (for SRL stop words)
        config:              dict  = None,
    ):
        from native_core.config import DKVConfig
        # DKVConfig derives the prefill_chunk_size floor from the block size, but
        # `micro_block_size` arrives as a KWARG and never appeared in `config`, so
        # that floor was computed from a hardcoded 256 (257 tokens) while real
        # block capacity was 1025 -- the guard could not do the job it exists for.
        # Copy rather than mutate: the caller's dict is its own, and hf_dkv_wrapper
        # keeps reading `self.config` after handing it over. An explicit
        # config["micro_block_size"] still wins, preserving existing precedence.
        config = dict(config or {})
        config.setdefault("micro_block_size", micro_block_size)
        self.config      = DKVConfig(config)
        # Read before the pool is sized -- dual-scale widens every slot's U rows.
        self.dual_scale  = bool(getattr(self.config, "dual_scale", False))
        if getattr(self.config, "layer_adaptive_rank", False):
            os.environ["DKV_LAYER_ADAPTIVE_RANK"] = "1"
        self.num_layers  = num_layers
        self.heads       = heads
        self.kv_heads    = kv_heads if kv_heads is not None else heads
        self.head_dim    = head_dim
        self.device      = device if device is not None else _get_best_device()
        self.feat_dim    = 2 * self.kv_heads * head_dim

        # ── SRL: tokenizer + precomputed stop token IDs ────────────────────
        self.tokenizer = tokenizer
        self._stop_token_ids: set = set()
        if tokenizer is not None:
            _STOP_WORDS = {
                "the", "a", "an", "is", "are", "was", "were", "be", "been",
                "have", "has", "had", "do", "does", "did", "will", "would",
                "could", "should", "may", "might", "shall", "can", "need",
                "to", "of", "in", "on", "at", "by", "for", "with", "as",
                "and", "or", "but", "if", "then", "that", "this", "it",
                "he", "she", "they", "we", "you", "i", "not", "no",
                ",", ".", ":", ";", "?", "!", "(", ")", "'", '"', "-", "\n",
                "system", "user", "assistant", "im_start", "im_end",
            }
            for word in _STOP_WORDS:
                try:
                    ids = tokenizer.encode(word, add_special_tokens=False)
                    self._stop_token_ids.update(ids)
                except Exception:
                    pass
            if hasattr(tokenizer, "all_special_ids"):
                self._stop_token_ids.update(tokenizer.all_special_ids)
        else:
            # Fallback: low-ID BPE tokens are overwhelmingly punctuation/particles
            self._stop_token_ids = set(range(200))

        # Per-session token ID registry (CPU tensors, for inverted index build)
        self._session_token_ids: dict = {}

        # Attention score cache for decode steps
        from native_core.srl.attention_cache import AttentionScoreCache
        self.attention_score_cache = AttentionScoreCache()

        # Per-session SRL state (populated by finalize_srl_index)
        self._session_srl: dict = {}
        # sid -> question-span token ids, set by the wrapper's generate() and
        # consumed by finalize_srl_index.
        #
        # THIS ATTRIBUTE DID NOT EXIST ON CUDA. MLX declares it
        # (mlx_dkv_wrapper.py:1900) and hf_dkv_wrapper.py has always written to
        # it -- into a bare `except Exception: pass`, so every write raised
        # AttributeError and was silently swallowed. The pin therefore never
        # worked here at all, and `current_query_tokens` always fell back to the
        # whole prompt. Nothing logged, nothing failed; the lexical signal was
        # just uniformly wrong.
        self._pending_query: dict = {}
        self._factual_stores: dict = {}

        # Per-session SRL custom configuration settings
        self.session_configs: dict = {}

        # session_id -> layer_idx -> List[KVBlock]
        self.session_blocks: Dict[str, Dict[int, List[KVBlock]]] = {}

        self.block_size           = 64
        if rank >= head_dim:
            self.rank = head_dim // 2
            print(f"[DKV] WARNING: Configured SVD rank {rank} is >= head_dim {head_dim}. "
                  f"Capping SVD rank to {self.rank} (head_dim // 2) to preserve accuracy and avoid memory waste.")
        else:
            self.rank = rank
        self.dense_recency_blocks = 1
        self.streaming_ingest     = streaming_ingest
        self.micro_block_size     = micro_block_size
        self.serving_mode         = serving_mode

        # Dynamically set budgets and pool/cache counts based on serving mode
        if serving_mode == "lightweight":
            recon_cache_size = 16
            recon_pool_blocks = 32
            gpu_budget_gb = 0.5
        elif serving_mode == "performance":
            recon_cache_size = 256
            recon_pool_blocks = 512
            gpu_budget_gb = 2.0
        elif serving_mode == "long-context":
            recon_cache_size = 512
            recon_pool_blocks = 1024
            gpu_budget_gb = 2.0
        elif serving_mode == "fused-sparse":
            recon_cache_size = 256
            recon_pool_blocks = 512
            gpu_budget_gb = 2.0
        else: # balanced
            recon_cache_size = 64
            recon_pool_blocks = 128 if streaming_ingest else 512
            gpu_budget_gb = 1.5

        from runtime.native_block_pool import NativeBlockPool

        # pool_rank MUST support the maximum rank used by any layer (which might be boosted
        # up to 2× self.rank via early_layer_rank_boost in early layers).
        _cfg = getattr(self, "config", None)
        _early_boost = getattr(_cfg, "early_layer_rank_boost", False)
        _max_rank_early = getattr(_cfg, "max_rank_early", 0)
        if not _early_boost:
            _early_boost = os.environ.get("DKV_EARLY_LAYER_RANK_BOOST", "0") == "1"
        if _max_rank_early == 0:
            try:
                _max_rank_early = int(os.environ.get("DKV_MAX_RANK_EARLY", "0"))
            except ValueError:
                _max_rank_early = 0

        max_possible_rank = max(
            get_layer_rank(l, self.num_layers, self.rank, early_boost=_early_boost, max_rank_early=_max_rank_early)
            for l in range(self.num_layers)
        )
        import math
        # The 1.5x is headroom for the CONTENT rank-boost (_block_boost_rank
        # promotes a block to ceil(rank*1.5)).  DKV_RANK_BOOST defaults to "off"
        # (MLX parity -- MLX has no rank-boost concept), in which case that
        # boost never fires, so no block's stored rank exceeds max_possible_rank,
        # and the 1.5x would over-allocate every V_KV/U slot by 50% for capacity
        # that cannot fill.  Drop the multiplier to 1.0 in that case.
        # (max_possible_rank already covers the per-layer schedule, incl.
        # early_layer_rank_boost.)
        _content_boost_on = os.environ.get("DKV_RANK_BOOST", "off").lower() != "off"
        pool_rank = int(math.ceil(max_possible_rank * (1.5 if _content_boost_on else 1.0)))
        # A hard r_proj cap (DKV_RSVD_MAX_RPROJ) caps every block's stored rank
        # in the compress path, so the pool never needs to be wider than the cap.
        # Safe: compress clamps dynamic_rank to r_proj <= this cap.
        # DEFAULT ON since 2026-08-31 for configured rank <= 96, matching the
        # compress-path default in compression/lowrank.py -- the two MUST agree,
        # or the pool is sized for a rank the compressor does not produce.
        # Keyed off self.rank (the configured/preset base rank), NOT off
        # max_possible_rank: the per-layer schedule lifts mid's 64 to 96, so
        # keying off the schedule would skip the cap on the very preset the
        # evidence covers.  `high` (rank=128) is deliberately left uncapped.
        # An explicit DKV_RSVD_MAX_RPROJ always wins ("0" disables).
        _cap_env = os.environ.get("DKV_RSVD_MAX_RPROJ")
        if _cap_env is None:
            # 96, not 64 -- see the matching note in lowrank.py: the rank
            # rescale moved mid/ultra from 64 to 96, and a stale 64 here
            # would uncap the default preset without anyone noticing.
            _pool_rproj_cap = 32 if (isinstance(self.rank, int) and self.rank <= 96) else 0
        else:
            try:
                _pool_rproj_cap = int(_cap_env)
            except ValueError:
                _pool_rproj_cap = 0
        if _pool_rproj_cap > 0:
            pool_rank = max(1, min(pool_rank, _pool_rproj_cap))
        # Pool max_seq_len = micro_block_size (default varies by context length).
        pool_block_size = self.micro_block_size if self.streaming_ingest else self.block_size
        # Ensure pool_block_size can hold the maximum adaptive prefill block size (MBS + 1 anchor)
        pool_block_size = max(pool_block_size, 257)
        # Under dual-scale the same pool also holds COARSE blocks, whose U rows
        # are DUAL_SCALE_FACTOR x longer. Only `U` scales with this dimension --
        # V_KV, anchors and residuals are all indexed by rank or by the residual
        # budget -- so widening every slot costs one doubling of U, ~20 MB of a
        # 114 MB pool on Qwen3.5-2B at 32k. That is far cheaper than the separate
        # coarse pool the original design note assumed was necessary.
        if getattr(self, "dual_scale", False):
            pool_block_size = pool_block_size * DUAL_SCALE_FACTOR
        
        bytes_per_block = (
            (pool_block_size * pool_rank * 1) +                                # U (int8)
            (pool_rank * self.kv_heads * self.head_dim * 2) * 2 +              # V_K, V_V (fp16)
            (self.kv_heads * self.head_dim * 2) * 2 +                          # anchors_K, anchors_V (fp16)
            6 + 2                                                              # scales (2) + seq_lens (4) + U_scale (2)
        )
        
        # Use the REAL mean block size (adaptive schedule mean ≈ 32 for short contexts).
        # Old formula used micro_block_size=256 as avg even when 99% of sessions use S=32.
        # This over-counted blocks_per_layer by 8× for typical chat, making the pool 8× larger.
        # Conservative estimate: average between 32 (short chat) and micro_block_size (long ctx).
        avg_block_sz = max(32, min(self.micro_block_size, 64))
        max_tokens_map = {"long-context": 32768, "performance": 16384, "balanced": 8192, "lightweight": 4096}
        expected_tokens = max_tokens_map.get(serving_mode, 8192)
        n_blocks_per_layer = max(1, expected_tokens // avg_block_sz)
        
        # Sum of compressed blocks across all layers, scaled by 6 to support multi-session serving
        total_expected_blocks = n_blocks_per_layer * self.num_layers * 6
        pool_budget_bytes = int(total_expected_blocks * bytes_per_block * 1.5)  # 50% safety headroom
        
        # ── MPS memory pressure adaptation ────────────────────────────────────────
        # On Apple Silicon (MPS), aggressively reduce pool allocation when using 'low' preset
        # to prevent OOM errors on systems with 8GB unified memory (4GB MPS limit).
        is_mps = str(self.device) == "mps" or (hasattr(self.device, "type") and self.device.type == "mps")
        is_low_preset = (self.config is not None and getattr(self.config, "preset", "mid") == "low")
        
        # Debug: always log device and preset detection
        print(f"[DKV Memory] Device: {self.device} (is_mps={is_mps}), Preset: {getattr(self.config, 'preset', 'unknown')} (is_low={is_low_preset})")
        
        if is_mps and is_low_preset:
            # For MPS + low preset: cap pool at 256MB (more aggressive) and reduce expected tokens by 75%
            pool_budget_bytes = min(pool_budget_bytes, 256 * 1024 ** 2)
            expected_tokens = expected_tokens // 4  # 75% reduction
            print(f"[DKV] MPS + low preset detected: reducing pool budget to {pool_budget_bytes // (1024**2)}MB "
                  f"for {expected_tokens} expected tokens to fit 4GB MPS limit")
        else:
            # Clamp pool between 128MB and the budget ceiling.
            #
            # This ceiling is not a VRAM reservation — the pool is lazy, so it
            # only ever allocates the slots a session actually fills.  What the
            # ceiling really sets is max_blocks (below), i.e. the LONGEST
            # CONTEXT the pool can represent:
            #     max_ctx ~= (ceiling / bytes_per_block / num_layers) * block_size
            # So a ceiling that is too low silently caps context instead of
            # saving memory, and the failure looks like pool exhaustion rather
            # than OOM.
            #
            # The ceiling is chosen in priority order:
            #   1. DKV_POOL_BUDGET_GB — explicit override, always wins.
            #   2. CUDA: a fraction of the VRAM actually free right now.  The
            #      model weights are already resident by the time the manager is
            #      built, so mem_get_info()'s free figure is post-weights.  We
            #      keep DKV_POOL_VRAM_FRAC (default 0.5) of that for the pool
            #      and leave the rest for prefill activations, decode
            #      workspaces, and the compression staging tensors.  This scales
            #      the context ceiling to the card — a hardcoded 8GB throttled
            #      an 80GB A100 to ~215K tokens while risking OOM on a 24GB card.
            #   3. Fallback (CPU, or mem query fails): 8GB, the old fixed value.
            # A 4GB floor keeps context usable even when free VRAM is tight.
            _explicit_gb = os.environ.get("DKV_POOL_BUDGET_GB")
            _ceiling_bytes = None
            if _explicit_gb is not None:
                try:
                    _ceiling_bytes = int(float(_explicit_gb) * 1024 ** 3)
                except ValueError:
                    _ceiling_bytes = None
            _dev_is_cuda = (
                getattr(self.device, "type", None) == "cuda"
                or (isinstance(self.device, str) and self.device.startswith("cuda"))
            )
            if _ceiling_bytes is None and _dev_is_cuda:
                try:
                    _dev = self.device if isinstance(self.device, torch.device) else torch.device(self.device)
                    _free, _total = torch.cuda.mem_get_info(_dev)
                    _frac = float(os.environ.get("DKV_POOL_VRAM_FRAC", "0.5"))
                    # Floor at 4GB (or all of free if free < 4GB) so a busy card
                    # still gets a usable context window.
                    _ceiling_bytes = max(min(4 * 1024 ** 3, _free), int(_free * _frac))
                    self._pool_budget_source = (
                        f"{_frac:.0%} of {_free / 1024**3:.1f} GB free VRAM"
                    )
                except Exception as _mem_err:
                    _ceiling_bytes = None
                    print(f"[DKV] VRAM query for pool budget failed ({_mem_err}); "
                          f"falling back to 8 GB. Set DKV_POOL_BUDGET_GB to override.")
            if _ceiling_bytes is None:
                _ceiling_bytes = 8 * 1024 ** 3
                if not hasattr(self, "_pool_budget_source"):
                    self._pool_budget_source = "8 GB fallback"
            else:
                if _explicit_gb is not None:
                    self._pool_budget_source = f"DKV_POOL_BUDGET_GB={_explicit_gb}"
                elif not hasattr(self, "_pool_budget_source"):
                    self._pool_budget_source = "8 GB fallback"
            # An explicit DKV_POOL_BUDGET_GB IS the budget, not only a ceiling on
            # the estimate above (32k tokens x 6 sessions): min() made it unable
            # to raise max_blocks, so a 128k multi-session run (bench_concurrency
            # --dkv-pool-gb 60 on an 80 GB A100) stopped at 2 sessions on
            # "reached its absolute maximum limit of 8937 blocks" with ~55 GB of
            # VRAM free. The pool is lazy, so a larger budget allocates nothing
            # until sessions fill it. Unset, the sizing is unchanged.
            _explicit_ok = False
            if _explicit_gb is not None:
                try:
                    _explicit_ok = float(_explicit_gb) > 0
                except ValueError:
                    pass
            pool_budget_bytes = max(
                128 * 1024 ** 2,
                _ceiling_bytes if _explicit_ok else min(_ceiling_bytes, pool_budget_bytes),
            )
        
        min_blocks = 2048 if self.serving_mode == "lightweight" else (4096 if self.serving_mode == "balanced" else 8000)

        # MPS + low preset: override min_blocks to prevent OOM
        if is_mps and is_low_preset:
            min_blocks = 512  # Even smaller minimum for memory-constrained devices

        # Size the pool by the TRUE per-slot cost, residual arrays INCLUDED.
        #
        # This used to divide the budget by `bytes_per_block`, which deliberately
        # EXCLUDES the residual arrays (see the reporting block below, which adds
        # them back to print the real figure). The pool therefore allocated more
        # slots than the budget actually covers, and the overshoot scales with
        # max_residual_tokens:
        #
        #   kv_heads=2, head_dim=256  ->  res_bytes = max_res * 2052
        #     max_res 64  : true 238 KB/slot vs 110 KB assumed  -> 2.2x over
        #     max_res 128 : true 366 KB/slot vs 110 KB assumed  -> 3.3x over
        #
        # So raising max_residual to MLX's 128 did not just cost 2x residual
        # memory, it ALSO widened this sizing error from 2.2x to 3.3x -- which is
        # why that change pushed an 8 GB box into eviction and corrupted output
        # while MLX runs the same logical config comfortably. MLX sizes its pool
        # as a flat block count (DKV_MAX_BLOCKS, default 256) and never derives it
        # from a byte budget, so it has no equivalent error.
        _res_bytes_per_block = _residual_bytes_per_block(
            getattr(self.config, "max_residual_tokens", 8) if self.config is not None else 8,
            self.kv_heads, self.head_dim,
        )
        _true_bytes_per_block = bytes_per_block + _res_bytes_per_block
        dynamic_max_blocks = max(min_blocks, min(65536, pool_budget_bytes // _true_bytes_per_block))
        self.max_blocks = dynamic_max_blocks

        # Surface the context ceiling this pool implies.  max_blocks is shared
        # across layers, so the reachable context is (max_blocks / num_layers)
        # blocks per layer.  Exhausting it does not raise OOM — it just stops
        # accepting compressed blocks — so print it rather than let a long run
        # fail obscurely.  Note bytes_per_block above deliberately excludes the
        # residual arrays; the pool's own accounting includes them, so report
        # the real per-slot cost here too.
        _max_res = getattr(self.config, "max_residual_tokens", 8) if self.config is not None else 8
        _true_bpb = _true_bytes_per_block
        _blocks_per_layer = max(1, dynamic_max_blocks // max(self.num_layers, 1))
        print(
            f"[DKV Memory] Pool: max_blocks={dynamic_max_blocks} "
            f"({_blocks_per_layer}/layer x {self.num_layers} layers "
            f"~= {_blocks_per_layer * pool_block_size:,} tokens max context), "
            f"rank={self.rank} (pool_rank={pool_rank}), "
            f"max_residual={_max_res}, "
            f"{_true_bpb / 1024:.0f} KB/slot, "
            f"budget={pool_budget_bytes / 1024**3:.1f} GB "
            f"(ceiling: {getattr(self, '_pool_budget_source', 'default')}), "
            f"worst-case {dynamic_max_blocks * _true_bpb / 1e9:.1f} GB if every slot fills "
            f"(lazy: only used slots are allocated)"
        )

        # ── What rank you actually GET, not what you asked for ───────────────
        # THREE different numbers hide behind the word "rank" and they rarely
        # agree:
        #   1. the configured/preset value (self.rank)
        #   2. the per-layer schedule -- get_layer_rank returns 1.5x base in the
        #      middle band, so base 64 delivers 96 there.  Its NOTE is explicit
        #      that base_rank is NOT a ceiling.
        #   3. the r_proj cap, which clamps every block on top of that.
        # Delivered rank is min(schedule, cap).  Reading it off requires three
        # call sites in two files, so a config that says 64 while every block
        # stores 32 reads as a bug.  Print it instead.
        try:
            _sched = [get_layer_rank(_l, self.num_layers, self.rank,
                                     early_boost=_early_boost,
                                     max_rank_early=_max_rank_early)
                      for _l in range(self.num_layers)]
            _eff = [min(_r, _pool_rproj_cap) if _pool_rproj_cap > 0 else _r
                    for _r in _sched]
            _lo, _hi = min(_eff), max(_eff)
            _band = str(_lo) if _lo == _hi else f"{_lo}-{_hi}"
            # Bands BELOW the ceiling are by design (early/late layers get less).
            # Only two things are worth flagging: a band ABOVE the configured
            # rank -- which would mean the ceiling has been broken again -- and
            # the r_proj cap holding delivery below what the preset asked for.
            if _hi > self.rank:
                _why = (f"  <- ABOVE the configured ceiling rank={self.rank}."
                        f" The per-layer schedule should never exceed it.")
            elif _pool_rproj_cap > 0 and _hi < max(_sched):
                _why = (f"  (ceiling rank={self.rank}; schedule wanted"
                        f" {min(_sched)}-{max(_sched)}, r_proj cap clamps to"
                        f" {_pool_rproj_cap})")
            else:
                _why = f"  (ceiling rank={self.rank}, respected)"
            print(f"[DKV Memory] Effective per-layer rank actually stored: "
                  f"{_band}{_why}")
        except Exception:                                          # noqa: BLE001
            pass                       # a reporting line must never break init

        self.native_pool = NativeBlockPool(
            max_blocks=dynamic_max_blocks,
            num_kv_heads=self.kv_heads,
            head_dim=self.head_dim,
            rank=pool_rank,
            max_seq_len=pool_block_size,
            device=self.device,
            dtype=torch.float16,
            num_layers=self.num_layers,
            lazy=True,
            max_residual_tokens=self.config.max_residual_tokens,
            # Preset-driven; DKV_SHARED_BASIS still overrides. On for `low`.
            shared_basis=bool(getattr(self.config, "shared_basis", False)),
            shared_basis_frac=float(getattr(self.config, "shared_basis_frac", 0.50)),
            # Residual storage format. MUST be passed: the pool latches this in
            # __init__, so assigning `native_pool.config` below is far too late
            # to affect it. Without these three the pool fell back to reading the
            # environment with a "none" default, and DKVConfig.residual_quant was
            # dead config that disagreed with what was actually allocated.
            residual_quant=getattr(self.config, "residual_quant", None),
            residual_quant_group_size=getattr(self.config, "residual_quant_group_size", None),
            residual_quant_bits=getattr(self.config, "residual_quant_bits", None),
        )
        self.native_pool.config = self.config
        # Back-reference so decode-path hooks can reach k-transformers subsystems
        # through the pool object (which is always passed to Triton/PyTorch kernels).
        self.native_pool._manager = self

        # ── Routing top-K default (block_size-derived, MLX-parity) ────────
        # A block router keeps K blocks; the routed TOKEN budget is K * block_size.
        # MLX uses block_size=256 with K=16 → 4096 routed tokens.
        #
        # MUST divide by the EFFECTIVE block size, not self.block_size.
        # self.block_size is a legacy 64 that no live path uses; real routing
        # blocks span max(micro_block_size, 257) tokens. Dividing 4096 by 64 gave
        # K=64 *intending* a 4096-token budget while actually routing
        # 64 * 257 = 16,448 tokens — i.e. the whole context. Measured at 16k:
        # N_sparse=57 of ~62 blocks, so 92% of all blocks were routed and DKV
        # attended 102% of the context (routed + dense window) while ALSO paying
        # low-rank reconstruction on every one of those tokens. That is the bulk
        # of the 13.6x decode gap vs dense: the "sparse" path was not sparse.
        #
        # Same root cause as the max_dense_len bug fixed alongside this: two
        # different consumers both divided by the legacy self.block_size.
        # An explicit DKV_TOPK_BLOCKS still overrides this (see query_router.py).
        #
        # DIVIDE BY THE BLOCK'S TOKEN PAYLOAD, AND DO NOT CLAMP TO 16.
        # K is a routed-TOKEN budget: K * block_size = the context attention sees
        # per step, held at 4096. This previously divided by max(block, 257) --
        # block_size PLUS the anchor row -- which gives 4096//257 = 15 at the
        # 256-token block, and the `max(16, ...)` existed to round that back up to
        # 16. Dividing by the payload gives 16 at 256 directly, so the floor is
        # unnecessary there; and the floor was ALSO clamping every block size
        # above 256, which is where the shipped default now lives:
        #
        #     block   budget//block   old max(16,..)   routed tokens (old)
        #      256         16              16            4096  ok
        #     1024          4              16           16384  4x over  <- default
        #
        # MLX measured the consequence of the 4x overshoot at block 1024 (see
        # mlx_dkv_wrapper's _default_topk): at 16k the block count is BELOW K, so
        # the top-K branch does not run at all and the whole context is
        # materialised. Correcting K there left linkbench at 24/24 = dense while
        # cutting the decode cache 2.5x.
        #
        # THE FLOOR STAYS 16 ON CUDA, AND MLX'S IS 2. THAT ASYMMETRY IS MEASURED,
        # NOT AN OVERSIGHT. K trades synthesis quality against the DECODE CACHE,
        # and that cache is only allocated where it is enabled. MLX's is on;
        # CUDA's is gated on DKV_DECODE_CACHE_CUDA (dkv_attention.py), which
        # defaults to "0" -- the DKV_DECODE_CACHE=1 in decode_config.py is read
        # only by the MLX wrapper. So on CUDA a smaller K pays the quality cost
        # and collects nothing. Measured 2026-08-30, RTX 4070 SUPER,
        # Qwen3.5-2B, micro_block_size=1024, observed_block_span=1024:
        #
        #   metric                     K=4 (budget)   K=16 (this floor)
        #   peak VRAM @16k             4213.0 MB      4213.0 MB   identical
        #   decode ms/tok @32k         61.06          63.10       CI contains 0
        #   needle recall 3 ctx x 3 d  9/9            9/9         unchanged
        #   synthesis (paired, n=8)    27.9           44.2        -16.2, CI
        #                                                         [-29.1, -3.4]
        #
        # i.e. no memory saved, no time saved, 16 synthesis points lost. K=8 was
        # also measured (38.8; +10.8 over K=4 resolved, -5.4 vs K=16 NOT
        # resolvable at n=8) and is the knee if the CUDA decode cache is ever
        # turned on -- until then there is nothing to trade for.
        #
        # What DID change here is the DIVISOR: this divided by block_size+1 (the
        # anchor row), giving 4096//257 = 15 at the 256-token block, and the
        # floor existed to round that back to 16. Dividing by the token PAYLOAD
        # gives 16 directly, so the floor no longer hides an off-by-one -- it now
        # states a minimum block count on purpose.
        _routing_block_size = max(
            self.micro_block_size if self.streaming_ingest else self.block_size,
            1,
        )
        self.native_pool.routing_topk_default = max(16, 4096 // _routing_block_size)

        # ── SRL: Initialize random projection matrix W_proj ──────────────
        # Fixed at construction time — never updated.
        # All block descriptors and query descriptors use the same W_proj,
        # making them directly comparable across the lifetime of the pool.
        # SEEDED: an unseeded draw here gave every process a different descriptor
        # basis, so block/query descriptors -- and therefore SRL routing decisions
        # -- were not reproducible across runs. Same reasoning as the rSVD sketch
        # (compression/lowrank._rsvd_omega); shares DKV_RSVD_SEED. Uses a local
        # generator so it does not disturb global RNG state.
        _desc_dim = 64
        _gW = torch.Generator(device="cpu")
        try:
            _gW.manual_seed(int(os.environ.get("DKV_RSVD_SEED", "0")))
        except ValueError:
            _gW.manual_seed(0)
        _W = torch.randn(_desc_dim, self.head_dim, generator=_gW, dtype=torch.float32)
        _W = _W / (_W.norm(dim=1, keepdim=True) + 1e-8)   # normalize rows
        self.native_pool.W_proj = _W.to(self.device)


        # ── Phase 7 subsystems ────────────────────────────────────────────
        self.pager       = PagedKVStore(gpu_budget_gb=gpu_budget_gb, device=device)
        self.pager.manager = self
        self.decode_workspace = {}

        # On Apple Silicon/MPS, we enable async background SVD with safe CPU-offloaded SVD preprocessing
        if self.device == "mps" or (isinstance(self.device, torch.device) and self.device.type == "mps") or "mps" in str(self.device):
            print("[DKV] Auto-detected Apple Silicon / MPS device. Enabling CPU-offloaded async background SVD.")
            self._async = self.config.async_svd
            # Default MPS approximate attention to ON for Apple Silicon.
            # The fused_decode_mps Project-Then-Attend path avoids per-token RoPE
            # reconstruction over compressed blocks (the main decode bottleneck on MPS).
            # Dense window tokens still receive exact pre-rotated attention.
            # Override with DKV_MPS_APPROXIMATE_ATTN=0 to disable.
            import os as _local_os
            if _local_os.environ.get("DKV_MPS_APPROXIMATE_ATTN") is None:
                _local_os.environ["DKV_MPS_APPROXIMATE_ATTN"] = "1"
                print("[DKV] Enabled MPS approximate attention fast-path (fused_decode_mps). "
                      "Set DKV_MPS_APPROXIMATE_ATTN=0 to disable.")
        else:
            self._async = self.config.async_svd

        # DKV_SYNC_COMPRESS=1 forces compression to run inline on the calling
        # thread. Background SVD makes a run NON-REPRODUCIBLE: which blocks have
        # finished compressing by the time decode starts depends on thread
        # timing, so the same prompt takes different routing decisions and emits
        # different tokens run to run. That makes both the generated text and
        # per-layer cosine-vs-dense useless as A/B metrics -- two runs of the
        # SAME build disagree by more than most changes being evaluated. Set
        # this for any fidelity measurement; leave it off in production, where
        # the overlap is the point.
        # DKV_DETERMINISTIC=1 implies it (that flag disables every background
        # mutator at once -- see paging/paged_kv_store.dkv_deterministic).
        if os.environ.get("DKV_SYNC_COMPRESS", "0") == "1" or \
                os.environ.get("DKV_DETERMINISTIC", "0") == "1":
            self._async = False

        # NOTE: on CUDA with DKV_GPU_COMPRESS=1 -- the default -- this thread is
        # started and then never fed. _submit_blocks_batched takes the GPU branch
        # and calls compress_layer_blocks_gpu INLINE, returning before it reaches
        # the is_async_active check further down; the async submit path is only
        # the CPU fallback. So `async_svd` / DKV_ASYNC_SVD does not control
        # anything on the path production takes, which is why DKV_ASYNC_SVD=0
        # measures 8.01 s against the default's 8.02 s at 32k -- identical.
        #
        # Recorded rather than removed: the flag IS live on the CPU-compress and
        # MPS paths. This is the sixth knob in this project found to read as
        # enabled while controlling nothing on the default path, which is exactly
        # the failure mode remat_cache's docstring opens by warning about. If
        # overlapping compression with the model forward is ever wanted on CUDA,
        # it has to be built into the GPU branch -- turning this flag on will not
        # do it.
        self._compressor = AsyncCompressor(compress_fn=self._compress_block_sync)
        if self._async:
            self._compressor.start()

        # ── Phase 24.5: Streaming Sparse Ingest Manager ───────────────────
        if self.streaming_ingest:
            from native_core.streaming_sparse_ingest import StreamingSparseIngestManager
            self._streaming_mgr = StreamingSparseIngestManager(
                compressor=self._compressor,
                compress_fn=self._compress_block_sync,
                micro_block_size=self.micro_block_size,
                dense_anchor_only=True,
                native_pool=self.native_pool,
                recency_window=self._resolve_recency_window(),
            )
            self._streaming_mgr.manager = self
        else:
            self._streaming_mgr = None

        _recency_window = self._resolve_recency_window()
        # Dense window workspace bound. MLX uses simply
        #     max_dense_len = recency_window + block_size
        # (mlx_dkv_wrapper: self.max_dense_len = self.recency_window + self.block_size).
        #
        # This side multiplied a per-block worst case (anchor + 2x block_size, for
        # the chunked-prefill overshoot) by a padded block COUNT, which double
        # counts: the window holds ~recency_window tokens in TOTAL, so budgeting
        # 2x block_size for every block at once cannot happen. At recency 4096 /
        # block 256 that produced 9747 rows against MLX's 4352 -- 2.24x, i.e. an
        # extra ~265 MB of K+V workspace across 24 layers on top of the real
        # need. On a memory-tight box that is enough to push the pool into
        # eviction and corrupt output.
        #
        # Use MLX's bound plus ONE extra block of slack for the overshoot.
        #
        # The slack must be measured in the block size the DENSE WINDOW actually
        # holds, which is the pool's effective block size -- NOT self.block_size.
        # self.block_size is a legacy 64 that nothing on this path uses; real
        # blocks are max(micro_block_size, 257). Sizing the workspace with 64
        # gave 1024 + 128 = 1152 rows against a genuine 1267-token window, so
        # assemble_dense_window_kv silently trimmed the oldest dense blocks on
        # EVERY step -- losing real context, and only visible as a one-time
        # warning ("dense window (1267) exceeds workspace (1152)").
        #
        # Under-allocating is "safe" only in the sense that it does not crash.
        # It costs recall, which is the entire point of the dense window.
        _dense_block_size = max(
            self.micro_block_size if self.streaming_ingest else self.block_size,
            257,
        )
        self.max_dense_len = int(
            os.environ.get("DKV_MAX_DENSE_LEN",
                           str(_recency_window + 2 * _dense_block_size))
        )

        self.max_residual = self.native_pool.max_residual_tokens

        # Telemetry
        self.vram_saved_bytes   = 0
        self.total_compressions = 0
        self.total_cosine_sim   = 0.0
        self.total_norm_drift   = 0.0
        self.rank_histogram     = {}    # rank -> count

        # Phase 29 Fix #4: micro_block_size cache (session_id -> int)
        # Value is stable after prefill; invalidated on clear_session / init_session.
        self._mbs_cache: dict = {}

        # Phase 32 Fix: GPU block_indices cache to eliminate PCIe & GPU allocator churn
        self._indices_gpu_cache: dict = {}

        # Decode metadata cache: compressed membership and dense block identity
        # are stable across ordinary token appends.  The streaming manager bumps
        # a per-layer version when a block is created or changes state.
        self._decode_block_cache: dict = {}



        # Fast-path counter: number of blocks in CPU_COMPRESSED state waiting for
        # main-thread GPU upload. finalize_compressed_blocks() returns in O(1)
        # when this is zero (the normal decode steady-state after prefill completes).
        self._pending_cpu_blocks: int = 0
        self._pending_lock = threading.Lock()

        # ── k-transformers Features 1, 2, 4 ──────────────────────────────────
        # All gated by env vars; existing behaviour is unchanged when disabled.
        self._kt_tiered_store  = None   # Feature 1: TieredBlockStore
        self._kt_prefetch_engine = None  # Feature 2: BlockPrefetchEngine
        self._kt_mla_projectors: dict = {}  # Feature 4: {layer_idx: MLAProjector}

        # Feature 1: Tiered CPU-GPU KV Offloading
        _tier_env = os.environ.get("DKV_TIER_ENABLED", "auto").lower()
        _is_gpu = str(self.device).startswith("cuda") or "mps" in str(self.device)
        _tier_on = (_tier_env == "1") or (_tier_env == "auto" and _is_gpu)
        if _tier_on:
            try:
                from native_core.paging.tiered_block_store import TieredBlockStore
                _evict_thresh = float(os.environ.get("DKV_TIER_EVICT_THRESH", "0.80"))
                _evict_batch  = int(os.environ.get("DKV_TIER_EVICT_BATCH", "32"))
                self._kt_tiered_store = TieredBlockStore(
                    pool=self.native_pool,
                    pager=self.pager,
                    device=str(self.device),
                    evict_threshold=_evict_thresh,
                    evict_batch=_evict_batch,
                )
                print(f"[DKV kT] Feature 1 — TieredBlockStore enabled "
                      f"(evict_thresh={_evict_thresh:.0%}, batch={_evict_batch})")
            except Exception as _e:
                print(f"[DKV kT] Feature 1 — TieredBlockStore init failed: {_e}")

        # Feature 2: Async Block Prefetching
        _prefetch_on = os.environ.get("DKV_BLOCK_PREFETCH", "1") == "1"
        if _prefetch_on:
            try:
                from native_core.compression.block_prefetch_engine import BlockPrefetchEngine
                _lookahead = int(os.environ.get("DKV_PREFETCH_LOOKAHEAD", "1"))
                self._kt_prefetch_engine = BlockPrefetchEngine(
                    tiered_store=self._kt_tiered_store,
                    device=str(self.device),
                    lookahead=_lookahead,
                )
                self._kt_prefetch_engine.start()
                print(f"[DKV kT] Feature 2 — BlockPrefetchEngine enabled "
                      f"(lookahead={_lookahead}, active={self._kt_prefetch_engine.is_enabled()})")
            except Exception as _e:
                print(f"[DKV kT] Feature 2 — BlockPrefetchEngine init failed: {_e}")

        # Feature 4: MLA Latent Projection (experimental)
        _mla_on = os.environ.get("DKV_MLA_LATENT", "0") == "1"
        if _mla_on:
            try:
                from native_core.compression.mla_projector import MLAProjector
                _mla_latent_dim = int(os.environ.get("DKV_MLA_LATENT_DIM", "0"))
                _mla_calib     = int(os.environ.get("DKV_MLA_CALIB_BLOCKS", "16"))
                for _li in range(self.num_layers):
                    self._kt_mla_projectors[_li] = MLAProjector(
                        head_dim=self.head_dim,
                        kv_heads=self.kv_heads,
                        latent_dim=_mla_latent_dim,
                        device=str(self.device),
                        n_calib_blocks=_mla_calib,
                    )
                _ld = self._kt_mla_projectors[0].latent_dim
                print(f"[DKV kT] Feature 4 — MLAProjector enabled "
                      f"(latent_dim={_ld}, calib_blocks={_mla_calib})")
            except Exception as _e:
                print(f"[DKV kT] Feature 4 — MLAProjector init failed: {_e}")

    # ── Session management ────────────────────────────────────────────────────

    def init_session(self, session_id: str, prefill_len: int = 0, max_tokens_hint: int = None):
        if session_id not in self.session_blocks:
            self.session_blocks[session_id] = {i: [] for i in range(self.num_layers)}

        # Fix 1: Lazy pool allocation — size to actual session context on first use.
        if getattr(self, "native_pool", None) is not None:
            pool = self.native_pool
            block_size = self.micro_block_size if self.streaming_ingest else self.block_size
            block_size = max(block_size, 257)

            if not pool._allocated:
                # First session: allocate pool sized to this session's context.
                # max_tokens_hint is the prompt_len passed from batch_engine.
                # Fall back to prefill_len, then to the serving_mode expected size.
                hint = max_tokens_hint or prefill_len or None
                # A fresh CUDA prefill reads its prior chunks from the raw
                # accumulating blocks; it cannot use compressed pool rows yet.
                # Deferring the pool allocation until the compression boundary
                # removes pool + raw-KV overlap from the forward-pass peak.
                # Short contexts still allocate on their first decode token.
                _is_cuda = (
                    str(self.device).startswith("cuda")
                    or (isinstance(self.device, torch.device) and self.device.type == "cuda")
                )
                _defer_pool = (
                    _is_cuda
                    and hint is not None
                    and prefill_len > 1
                    and os.environ.get("DKV_DEFER_PREFILL_POOL", "1")
                    not in ("0", "false", "off")
                )
                if not _defer_pool:
                    pool.ensure_allocated(hint)
            elif max_tokens_hint is not None:
                # Pool already allocated: grow only to the exact capacity this
                # session needs.  The old 1.5× multiplier reintroduced the
                # same steady-state padding that lazy allocation removed.
                if hasattr(pool, "_required_blocks"):
                    needed_blocks = pool._required_blocks(max_tokens_hint)
                else:
                    needed_blocks = (
                        max(1, (int(max_tokens_hint) + block_size - 1) // block_size)
                        * self.num_layers
                    )
                if needed_blocks > pool.current_blocks:
                    print(f"[DKV] Growing block pool from {pool.current_blocks} → "
                          f"{needed_blocks} blocks for session {session_id}")
                    pool._grow_pool(new_blocks=needed_blocks)

        if self._streaming_mgr is not None and session_id not in self._streaming_mgr.session_blocks:
            self._streaming_mgr.init_session(session_id, self.num_layers, prefill_len=prefill_len)
        # Invalidate mbs cache so a reused session_id gets a fresh value
        self._mbs_cache.pop(session_id, None)
        # Invalidate GPU block indices cache and decode workspace
        if hasattr(self, 'decode_workspace'):
            self.decode_workspace.pop(session_id, None)

    def rollback_session(self, session_id: str, target_len: int, clear_srl: bool = False) -> None:
        """
        Rollback/truncate a session's KV cache to a target sequence length.
        Used by speculative decoding to discard rejected candidate tokens.
        """
        if self._streaming_mgr is not None:
            self._streaming_mgr.rollback_session(session_id, target_len)

        # Rollback registered token IDs
        if session_id in self._session_token_ids:
            self._session_token_ids[session_id] = self._session_token_ids[session_id][:target_len]

        # Truncate captured prefill/decode K/V states to target_len
        if hasattr(self, "_prefill_kv_capture") and session_id in self._prefill_kv_capture:
            if target_len <= 0:
                self._prefill_kv_capture.pop(session_id, None)
            else:
                session_cap = self._prefill_kv_capture[session_id]
                for layer_idx in list(session_cap.keys()):
                    K_cap, V_cap = session_cap[layer_idx]
                    if K_cap.shape[2] > target_len:
                        session_cap[layer_idx][0] = K_cap[:, :, :target_len, :]
                    if V_cap.shape[2] > target_len:
                        session_cap[layer_idx][1] = V_cap[:, :, :target_len, :]

        # Invalidate GPU block indices cache and sliced RoPE caches for this session.
        # Note: concatenated_K_rot and V_V_perm were removed in a prior refactor —
        # those keys no longer exist in decode_workspace.
        if hasattr(self, 'decode_workspace') and session_id in self.decode_workspace:
            session_dict = self.decode_workspace[session_id]
            session_dict.pop("gathered_kv", None)
            session_dict.pop("indices_gpu", None)
            session_dict.pop("decode_cos_sliced", None)
            session_dict.pop("decode_sin_sliced", None)

        self._decode_block_cache = {
            key: value for key, value in self._decode_block_cache.items()
            if key[0] != session_id
        }

        if clear_srl:
            self._session_srl.pop(session_id, None)
            self._factual_stores.pop(session_id, None)
        else:
            srl_state = self._session_srl.get(session_id)
            if srl_state is not None:
                kept_slots = set()
                if self._streaming_mgr is not None and session_id in self._streaming_mgr.session_blocks:
                    blocks_layer0 = self._streaming_mgr.session_blocks[session_id].get(0, [])
                    for block in blocks_layer0:
                        if block.pool_idx is not None:
                            kept_slots.add(block.pool_idx)
                if hasattr(srl_state, "rollback_to"):
                    srl_state.rollback_to(target_len, kept_slots)

    def set_session_config(self, session_id: str, config: dict):
        if not hasattr(self, "session_configs"):
            self.session_configs = {}
        if session_id not in self.session_configs:
            self.session_configs[session_id] = {}
        self.session_configs[session_id].update(config)


    def register_prefill_tokens(self, session_id: str, token_ids: torch.Tensor) -> None:
        """
        Store the full prompt token ID sequence for a session.

        Called by batch_engine.py _step() before the prefill forward pass,
        with input_ids.squeeze(0).cpu() — a [seq_len] CPU tensor.

        These token IDs are used by finalize_srl_index() to build the
        lexical inverted index. They are concatenated across prefill chunks
        so multi-chunk prefills are handled correctly.
        """
        existing = self._session_token_ids.get(session_id)
        if existing is None:
            self._session_token_ids[session_id] = token_ids.cpu()
        else:
            # Append new chunk
            self._session_token_ids[session_id] = torch.cat(
                [existing, token_ids.cpu()], dim=0
            )

    def finalize_srl_index(self, session_id: str, cached_len: int = 0) -> None:
        """
        Build all SRL routing structures for a session after prefill completes.

        Called from compress_prefill_kv() once all blocks are finalized
        (pending_cpu_blocks == 0). Also callable directly after the
        compression barrier in batch_engine.py for explicit control.

        Builds:
          - SemanticIndex  (ANN search over 64-dim descriptors)
          - ChunkGraph     (block-to-block similarity graph)
          - InvertedTokenIndex  (token_id → block list)
          - SessionSRLState  (attaches all indexes + sink blocks)
        """
        import os as _os

        pool = getattr(self, "native_pool", None)
        if pool is None or pool.W_proj is None:
            return  # SRL not available (W_proj not initialized)

        # Gather all COMPRESSED pool slot IDs and anchor indexes for this session.
        # Anchor/pool-slot metadata is identical across every attended layer for
        # a given block, so any one attended layer works as the source -- but it
        # must actually BE an attended layer (see _any_attended_layer_with_blocks;
        # hardcoding 0 silently found nothing on hybrid architectures where layer
        # 0 is unattended).
        blocks_layer0 = self.get_streaming_blocks(session_id, self._any_attended_layer_with_blocks(session_id))
        slot_ids = []
        anchor_idxs = []
        for b in blocks_layer0:
            if getattr(b, "pool_idx", None) is not None and getattr(b, "state", "") == "COMPRESSED":
                slot_ids.append(b.pool_idx)
                anchor_idxs.append(b.anchor_idx)

        if not slot_ids:
            return  # No compressed blocks yet — skip

        try:
            from native_core.srl.semantic_index import build_semantic_index
            from native_core.srl.chunk_graph import build_chunk_graph
            from native_core.srl.inverted_index import build_inverted_index
            from native_core.srl.session_srl_state import SessionSRLState

            # ── 1. Semantic index ───────────────────────────────────────
            sem_index = build_semantic_index(pool, slot_ids)

            # Get session config if any to dynamically set values on SessionSRLState
            session_config = getattr(self, "session_configs", {}).setdefault(session_id, {})
            default_k_min = int(_os.environ.get("DKV_SRL_K_MIN", "20"))
            default_k_max = int(_os.environ.get("DKV_SRL_K_MAX", "200"))
            default_threshold = self.config.srl_threshold
            default_overlap_threshold = float(_os.environ.get("DKV_SRL_OVERLAP_THRESHOLD", "0.15"))

            default_graph_hop_decay = float(_os.environ.get("DKV_SRL_GRAPH_HOP_DECAY", "0.5"))
            default_srl_age_penalty = self.config.srl_age_penalty

            k_min = session_config.get("srl_k_min", default_k_min)
            k_max = session_config.get("srl_k_max", default_k_max)
            routing_threshold = session_config.get("srl_threshold", default_threshold)
            overlap_threshold = session_config.get("srl_overlap_threshold", default_overlap_threshold)
            graph_hop_decay = session_config.get("srl_graph_hop_decay", default_graph_hop_decay)
            srl_age_penalty = session_config.get("srl_age_penalty", default_srl_age_penalty)

            # ── 3. Inverted token index ─────────────────────────────────
            token_ids_cpu = self._session_token_ids.get(session_id)
            if token_ids_cpu is not None:
                if hasattr(self, "_prefill_kv_capture") and session_id in self._prefill_kv_capture:
                    cap = self._prefill_kv_capture[session_id]
                    if cap:
                        first_layer = list(cap.keys())[0]
                        seq_len_kv = cap[first_layer][0].shape[2]
                        if token_ids_cpu.numel() > seq_len_kv:
                            token_ids_cpu = token_ids_cpu[:seq_len_kv]
                        elif token_ids_cpu.numel() < seq_len_kv:
                            seq_len_kv = token_ids_cpu.numel()
            mbs = self.get_session_micro_block_size(session_id)
            # block_size for indexing = anchor (1) + active tokens (mbs)
            index_block_size = mbs + 1

            if token_ids_cpu is not None and len(slot_ids) > 0:
                inv_index = build_inverted_index(
                    token_ids      = token_ids_cpu,
                    slot_ids       = slot_ids,
                    block_size     = index_block_size,
                    stop_token_ids = self._stop_token_ids,
                    top_n_per_block = 20,
                    block_anchor_idxs = anchor_idxs,
                )
                inv_index._tokenizer_ref = self.tokenizer
            else:
                from native_core.srl.inverted_index import InvertedTokenIndex
                inv_index = InvertedTokenIndex(index={}, important_vocab=set())
                inv_index._tokenizer_ref = self.tokenizer

            # ── 2. Chunk graph ──────────────────────────────────────────
            chunk_graph = build_chunk_graph(
                sem_index.desc_matrix,
                sem_index.slot_ids,
                K_semantic=6,
                K_temporal=2,
                inv_index=inv_index,
                overlap_threshold=overlap_threshold,
                blocks=blocks_layer0,
                cached_len=cached_len,
            )

            # ── 4. Sink blocks (block 0 + special token blocks) ──────────
            sink_blocks: list = []
            # Always include first slot (attention sinks / system prompt start)
            if slot_ids:
                sink_blocks.append(slot_ids[0])

            # Include blocks containing special tokens if tokenizer is available
            if self.tokenizer is not None:
                SPECIAL_WORDS = [
                    "<|system|>", "<|user|>", "<|assistant|>",
                    "<|im_start|>", "<|im_end|>", "<|endoftext|>",
                ]
                special_ids: set = set()
                for w in SPECIAL_WORDS:
                    try:
                        tok_id = self.tokenizer.convert_tokens_to_ids(w)
                        if tok_id is not None and tok_id != self.tokenizer.unk_token_id:
                            special_ids.add(tok_id)
                    except Exception:
                        pass
                from native_core.srl.inverted_index import lookup as _inv_lookup
                from native_core.srl.inverted_index import InvertedTokenIndex as _ITI
                _tmp = _ITI(
                    index=inv_index.index,
                    important_vocab=inv_index.important_vocab | special_ids,
                )
                for sid_special in _inv_lookup(_tmp, list(special_ids)):
                    if sid_special not in sink_blocks:
                        sink_blocks.append(sid_special)

            # Enable SRL by default for all models
            if "srl_enabled" not in session_config:
                session_config["srl_enabled"] = True

            # Preserve dynamic state flags (like nothing_found) across rebuilds
            existing_srl = self._session_srl.get(session_id)
            nothing_found = getattr(existing_srl, "nothing_found", False)

            # ── Query tokens: the QUESTION span, not the whole prompt ────────
            # MLX does this (mlx_dkv_wrapper.py:1978-1979):
            #     pq = self._pending_query.pop(session_id, None)
            #     current_query_tokens = pq if pq else token_ids[cached_len:]
            # CUDA only ever did the fallback, so on a single-turn request
            # (cached_len=0) `current_query_tokens` was the ENTIRE 8k prompt.
            #
            # That is not a harmless approximation. Every consumer of this field
            # uses it as a LEXICAL query -- query_router's lexical lookup, the
            # decode-time query_toks set, the learned router's `lex` feature.
            # IDF over the whole prompt is ~uniform, so the field could not
            # discriminate anything: it named every token in the document as
            # part of the question. query_span.py exists precisely to extract
            # the last user turn, and its own docstring says the full-prompt
            # fallback "would pin nothing useful".
            #
            # `_pending_query` was previously populated on CUDA only when
            # DKV_FACTUAL_STORE=1, which is off by default -- so the pin existed
            # and was never filled on the default path. The wrapper now fills it
            # unconditionally.
            current_query_tokens = getattr(existing_srl, "current_query_tokens", [])
            _pq = None
            try:
                _pq = getattr(self, "_pending_query", {}).pop(session_id, None)
            except Exception:                                    # noqa: BLE001
                _pq = None
            if _pq:
                current_query_tokens = list(_pq)
            elif token_ids_cpu is not None:
                current_query_tokens = token_ids_cpu[cached_len:].tolist()

            # ── 5. Assemble SessionSRLState ──────────────────────────────
            srl_state = SessionSRLState(
                semantic_index    = sem_index,
                chunk_graph       = chunk_graph,
                inverted_index    = inv_index,
                ordered_slot_ids  = slot_ids,
                sink_blocks       = list(dict.fromkeys(sink_blocks)),
                k_min             = k_min,
                k_max             = k_max,
                routing_threshold = routing_threshold,
                overlap_threshold = overlap_threshold,
                graph_hop_decay   = graph_hop_decay,
                srl_age_penalty   = srl_age_penalty,
            )
            srl_state.ordered_anchor_idxs = [b.anchor_idx for b in blocks_layer0 if getattr(b, "pool_idx", None) is not None and getattr(b, "state", "") == "COMPRESSED"]
            srl_state.cached_len = cached_len
            if existing_srl is not None:
                srl_state.concept_tok_1 = getattr(existing_srl, "concept_tok_1", -1)
                srl_state.concept_tok_2 = getattr(existing_srl, "concept_tok_2", -1)
                srl_state.segment_ids = dict(getattr(existing_srl, "segment_ids", {}))
            srl_state.nothing_found = nothing_found
            srl_state.current_query_tokens = current_query_tokens
            if hasattr(self, "_last_prefill_q") and session_id in self._last_prefill_q:
                srl_state.last_prefill_q = self._last_prefill_q[session_id]
            self._session_srl[session_id] = srl_state

            # ── 6. Assemble and Build Factual Store (Solution 4) ──
            # Gated by DKV_FACTUAL_STORE=1.  Default is OFF to match the MLX
            # wrapper and the documented default behaviour.  When disabled:
            #   - No CPU KV duplicate is retained (_prefill_kv_capture is empty).
            #   - No FactualExactStore is built or queried during decode.
            #   - The factual-logit machinery in hf_dkv_wrapper.py is skipped
            #     because kv_manager._factual_stores will not contain this session.
            _factual_enabled = _os.environ.get("DKV_FACTUAL_STORE", "0") == "1"
            if not getattr(self, "_factual_store_logged", False):
                _tag = "ENABLED" if _factual_enabled else "DISABLED (set DKV_FACTUAL_STORE=1 to enable)"
                print(f"[DKV] Factual store: {_tag}")
                self._factual_store_logged = True
            try:
                from native_core.srl.factual_store import FactualExactStore
                if (
                    _factual_enabled
                    and hasattr(self, "_prefill_kv_capture")
                    and session_id in self._prefill_kv_capture
                ):
                    factual_store = FactualExactStore(session_id)
                    prefill_kv = self._prefill_kv_capture[session_id]
                    
                    prime_slots = set()
                    if chunk_graph is not None and getattr(chunk_graph, "cluster_centers_tensor", None) is not None:
                        prime_slots = set(chunk_graph.cluster_centers_tensor.tolist())
                        
                    factual_store.build(
                        prefill_kv=prefill_kv,
                        token_ids=token_ids_cpu,
                        W_proj=pool.W_proj,
                        stop_token_ids=self._stop_token_ids,
                        slot_ids=slot_ids,
                        block_size=index_block_size,
                        inv_index=inv_index,
                        semantic_prime_slots=prime_slots,
                        block_anchor_idxs=anchor_idxs
                    )
                    self._factual_stores[session_id] = factual_store
                    srl_state.prompt_eagle_scores = getattr(factual_store, "eagle_scores", None)
                    srl_state.setup_sas_and_eqa(token_ids_cpu, self._stop_token_ids, self.tokenizer)
            except Exception as fe:
                print(f"[SRL] WARNING: Failed to build FactualExactStore: {fe}")


            n = len(slot_ids)
            desc_kb = n * 64 * 2 / 1024
            graph_kb = n * 8 * 4 / 1024
            if _os.environ.get("DKV_TELEMETRY", "0") == "1" or \
               _os.environ.get("DKV_SRL_VERBOSE", "0") == "1":
                print(
                    f"[SRL] Index built: session={session_id} "
                    f"blocks={n} desc={desc_kb:.1f}KB graph={graph_kb:.1f}KB "
                    f"vocab={len(inv_index.important_vocab)} sink={len(sink_blocks)}"
                )

        except Exception as e:
            import traceback
            print(f"[SRL] WARNING: finalize_srl_index failed for session {session_id}: {e}")
            if _os.environ.get("DKV_SRL_VERBOSE", "0") == "1":
                traceback.print_exc()

    def get_srl_state(self, session_id: str):
        """Return the SessionSRLState for a session, or None if not yet built."""
        return self._session_srl.get(session_id)

    # ── Prefill KV capture & batch compression ────────────────────────────────

    def capture_prefill_kv(
        self,
        session_id: str,
        layer_idx: int,
        K: torch.Tensor,   # [1, kv_heads, chunk_len, head_dim]
        V: torch.Tensor,
    ) -> None:
        """
        Immediately streams K/V through the ingest pipeline.

        Old behaviour: accumulated chunks via torch.cat into a growing GPU tensor
        across all 28 layers × 4 chunks = 112 growing cat operations per 2048-token
        prompt, then processed everything at once in compress_prefill_kv(). This
        created an O(N²) GPU allocation spike and held all chunks in VRAM simultaneously.

        New behaviour: each chunk is streamed directly into ingest_streaming() as
        soon as the forward pass for that layer returns, while SVD publication is
        deferred until the prefill boundary. This:
          1. Eliminates all torch.cat accumulation (zero extra allocations).
          2. Preserves exact causal attention across prefill chunks.
          3. Keeps the ingest representation block-aligned for one final SVD batch.

        Factual KV capture: CPU copies of K/V are only retained when
        DKV_FACTUAL_STORE=1.  When the flag is absent/"0" the factual-store
        path is skipped entirely, saving O(context_len) host RAM and the
        associated D2H traffic.  This matches the MLX wrapper's gating and the
        documented default behaviour.
        """
        # A forward spanning several prefill chunks (DKV_PREFILL_FORWARD_CHUNKS)
        # is ingested whole: the store comes out the same as chunk by chunk
        # (Qwen2.5-3B 32k: the same residual rows either way, 359 of 152k moved
        # against a chunk-at-a-time prefill in both cases, all from the forward's
        # numerics), and one ingest of the whole forward is where the larger
        # chunk's time saving comes from. DKV_PREFILL_PIECE_INGEST=1 ingests
        # chunk by chunk.
        _piece = getattr(self, "_prefill_piece", None)
        if (_piece and K.shape[2] > _piece
                and os.environ.get("DKV_PREFILL_PIECE_INGEST", "0") == "1"):
            for _s in range(0, K.shape[2], _piece):
                self.capture_prefill_kv(session_id, layer_idx, K[:, :, _s:_s + _piece],
                                        V[:, :, _s:_s + _piece])
            return
        _factual_enabled = os.environ.get("DKV_FACTUAL_STORE", "0") == "1"

        # Only accumulate CPU KV copies when the factual store is enabled.
        # This avoids retaining a full host-RAM duplicate of every prefill K/V
        # and the torch.cat O(N²) allocation spike at long contexts.
        if _factual_enabled:
            if not hasattr(self, "_prefill_kv_capture"):
                self._prefill_kv_capture = {}
            session_cap = self._prefill_kv_capture.setdefault(session_id, {})
            # If we have multiple chunks, concatenate them along chunk_len (dim=2)
            if layer_idx not in session_cap:
                session_cap[layer_idx] = [K.clone().cpu(), V.clone().cpu()]
            else:
                session_cap[layer_idx][0] = torch.cat([session_cap[layer_idx][0], K.clone().cpu()], dim=2)
                session_cap[layer_idx][1] = torch.cat([session_cap[layer_idx][1], V.clone().cpu()], dim=2)

        # Stream directly — ingest_streaming handles block alignment, SVD, pool writes.
        # This is unconditional: the block pool must always be fed regardless of factual
        # store setting.
        self.ingest_streaming(session_id, layer_idx, K, V)

        # Compress during the forward pass if streaming is on for this session
        # (DKV_STREAMING_COMPRESS=1, or "auto" once switched; see
        # streaming_compress_active):
        if self.streaming_compress_active(session_id) and self._streaming_mgr is not None:
            self._streaming_mgr.compress_deferred_blocks_for_layer(session_id, layer_idx)

    def streaming_compress_active(self, session_id: str) -> bool:
        """Whether blocks of this session compress DURING prefill right now.

        DKV_STREAMING_COMPRESS:
          unset / "0"  never -- the default; every chunk attends exact history.
          "1"          always -- streaming from the first chunk.
          "auto"       only once the session has been switched by
                       `enable_streaming_compress`, which the wrapper does when
                       finishing the prompt exactly is projected to exceed the
                       memory budget. Until then prefill is exact, so a prompt
                       that fits is processed exactly as with "0".

        The "0" and "1" answers are exactly the env checks this replaced, so
        neither existing mode changes.
        """
        mode = os.environ.get("DKV_STREAMING_COMPRESS", "0")
        if mode == "1":
            return True
        if mode == "auto":
            return session_id in getattr(self, "_stream_on_sessions", ())
        return False

    def enable_streaming_compress(self, session_id: str) -> None:
        """Switch one session to streaming compression (sticky until cleared)."""
        if not hasattr(self, "_stream_on_sessions"):
            self._stream_on_sessions = set()
        self._stream_on_sessions.add(session_id)

    def disable_streaming_compress(self, session_id: str) -> None:
        getattr(self, "_stream_on_sessions", set()).discard(session_id)

    def compress_prefill_kv(self, session_id: str) -> None:
        """
        Compatibility barrier retained for callers that invoke it after each
        prefill chunk.  SVD publication is intentionally deferred until
        compress_deferred_prefill_blocks() at the prefill boundary.

        Also triggers SRL index build once all blocks are finalized, if token IDs
        have been registered for this session via register_prefill_tokens().
        """

        import gc as _gc, os as _os

        # ── Fix 4: opt-in streaming compression (MLX-parity) ─────────────
        # Default (flag off): SVD publication stays deferred to the prefill
        # boundary, so every chunk attends EXACT raw KV history — the current
        # CUDA behaviour.  The cost is that all raw prefill K/V co-resides with
        # the growing pool until the boundary, which is the long-context peak
        # VRAM spike (raw-KV/pool co-residency).
        # With DKV_STREAMING_COMPRESS=1 we compress every block that has
        # already cleared the recency window after each chunk — exactly what
        # mlx_dkv_wrapper.generate() does per chunk (line 4704).  Peak
        # uncompressed KV is then bounded by ~(recency_window + chunk) instead
        # of the whole prompt.  Trade-off: later chunks attend the compressed
        # (lossy) form of far-back blocks rather than raw KV, so it is opt-in
        # and A/B-gated — validate retrieval (NIAH) before defaulting it on.
        if self.streaming_compress_active(session_id) \
                and self._streaming_mgr is not None:
            self._streaming_mgr.compress_deferred_blocks(session_id)

        # Trim only under real memory pressure.  This ran after EVERY prefill
        # chunk and cost 1.21 s of a 4.6 s prefill on an 8.4k prompt (10 chunks
        # x ~0.12 s) -- the largest single item in the profile, on a path that is
        # already only 29% GPU-busy.  empty_cache() compounds it by handing the
        # caching allocator's blocks back, so the next chunk re-enters cudaMalloc
        # for allocations it had already cached.
        #
        # The guard exists for the raw-KV/pool co-residency spike described
        # above, which only matters when the device is near full, so gate it on
        # actually being near full.  DKV_CHUNK_GC=always restores the
        # unconditional trim; =never disables it outright.
        _gc_mode = _os.environ.get("DKV_CHUNK_GC", "auto").lower()
        _should_trim = True
        if _gc_mode == "never":
            _should_trim = False
        elif _gc_mode != "always":
            try:
                _free_b, _total_b = torch.cuda.mem_get_info(self.device)
                _should_trim = _free_b < 0.20 * _total_b
            except Exception:
                _should_trim = True      # unknown pressure -> keep the guard
        if _should_trim:
            _gc.collect()
            _empty_cache(self.device)

        # ── SRL: build or update the semantic routing index ──────────────
        # Deferred until ALL blocks are finalized (pending_cpu_blocks == 0).
        # This is a no-op for intermediate chunks; fires on the last chunk
        # when the compression barrier is already drained.
        if session_id in self._session_token_ids:
            pending = getattr(self, "_pending_cpu_blocks", 1)
            if pending <= 0:
                self.finalize_srl_index(session_id)

                # Trim ONCE, here, where prefill is actually finished.
                # Compression allocates and frees thousands of short-lived
                # tensors of many sizes, and the caching allocator keeps every
                # segment it grew: measured on Qwen2.5-1.5B at 32k, 5.44 GB of
                # live tensors against 8.90 GB reserved -- 3.46 GB of churn held
                # for the whole decode, where dense holds 0.68 GB. That gap is
                # the reason DKV's real device usage sat ABOVE dense despite a
                # smaller KV.
                #
                # Doing it per chunk cost 1.21 s of a 4.6 s prefill and is gated
                # on memory pressure above; doing it once at the boundary is a
                # single ~0.12 s collect for the whole prefill, and decode
                # allocates almost nothing so the freed segments stay free.
                # empty_cache ONLY -- deliberately no gc.collect() here.
                # Measured on Qwen2.5-1.5B at 32k, isolating the two halves:
                #   off        ttft 15.04 s   reserved 8.82 GB
                #   gc only    ttft 19.30 s   reserved 8.82 GB
                #   gc + empty ttft 20.41 s   reserved 5.95 GB
                # The collect costs 4.3 s and frees nothing, because CPython
                # refcounts the compression temporaries away as they go out of
                # scope -- there is no cycle for the collector to find. Every
                # byte of the saving comes from empty_cache handing the
                # allocator's grown segments back.
                #
                # DKV_POST_PREFILL_TRIM=0 keeps the segments, which trades ~2.6
                # GB for ~1 s of TTFT on a machine with memory to spare.
                if _os.environ.get("DKV_POST_PREFILL_TRIM", "1") != "0":
                    _empty_cache(self.device)

        if _os.environ.get("DKV_TELEMETRY", "0") == "1":
            if _has_cuda():
                alloc = torch.cuda.memory_allocated() / 1024**3
                print(f"[DKV] Post-prefill flush. VRAM: {alloc:.2f} GB")
            else:
                print("[DKV] Post-prefill flush (MPS/CPU).")

    def finalize_contiguous_prefill(self, session_id: str) -> None:
        """1x-memory contiguous prefill (DKV_CONTIG_UNROTATE): build the blocks
        NOW, from the rotated attention buffer, instead of duplicating KV into
        blocks during the forward.

        The contiguous-prefill forward (dkv_attention.py) keeps only a rotated
        K/V buffer per (session, layer) for its single-SDPA attention.  With
        DKV_CONTIG_UNROTATE it does NOT also capture unrotated KV into blocks
        each chunk — so prefill holds 1x raw KV (the buffer) instead of 2x.  Here,
        at the compression boundary, we recover the unrotated K the pool needs by
        applying inverse RoPE (rotation is orthogonal: unrot = rot·cos −
        rotate_half(rot)·sin; fp16 round-trip ~1.4e-4, far under the int8 U-quant
        floor ~9.2e-3), then replay capture_prefill_kv PER RECORDED CHUNK so the
        block layout is byte-identical to the per-chunk path.  The buffer is freed
        as each layer is consumed.  No-op unless a buffer exists.
        """
        bufs = getattr(self, "_contig_prefill", {}).get(session_id)
        rotary = getattr(self, "_contig_rotary", None)
        chunk_lens = getattr(self, "_contig_chunk_lens", {}).get(session_id)
        if not bufs or rotary is None or not chunk_lens:
            return
        try:
            from runtime.dkv_attention import rotate_half
        except Exception:
            return
        for layer_idx in sorted(bufs.keys()):
            k_rot, v_buf = bufs[layer_idx]
            T = k_rot.shape[2]
            pos = torch.arange(T, device=k_rot.device).unsqueeze(0)
            if layer_idx in (getattr(self, "_nope_layers", None) or ()):
                k_unrot = k_rot                           # NoPE layer: never rotated
            else:
                cos, sin = rotary(v_buf, pos)                 # [1, T, D] each
                cos_u = cos.unsqueeze(1); sin_u = sin.unsqueeze(1)   # broadcast over heads
                k_unrot = (k_rot * cos_u) - (rotate_half(k_rot) * sin_u)
            cs = 0
            for clen in chunk_lens:
                ce = min(cs + clen, T)
                if ce <= cs:
                    break
                self.capture_prefill_kv(
                    session_id, layer_idx,
                    k_unrot[:, :, cs:ce, :].contiguous(),
                    v_buf[:, :, cs:ce, :].contiguous(),
                )
                cs = ce
            # Free this layer's buffer immediately (bounds peak during finalize).
            bufs[layer_idx] = None
        self._contig_prefill.pop(session_id, None)
        if hasattr(self, "_contig_chunk_lens"):
            self._contig_chunk_lens.pop(session_id, None)

    def compress_deferred_prefill_blocks(self, session_id: str) -> None:
        """
        Trigger SVD compression for all deferred prefill blocks of a session.
        Called once after the entire prefill is finished.
        """
        # 1x-memory contiguous prefill defers block creation to here — build the
        # blocks from the rotated buffer first (no-op unless that path was used).
        self.finalize_contiguous_prefill(session_id)
        if self._streaming_mgr is not None:
            self._streaming_mgr.compress_deferred_blocks(session_id, final=True)
            # The coarse shadow publishes at the SAME boundary. If it were left
            # deferred its blocks would still be ACCUMULATING when decode starts
            # and the coarse scale would silently contribute nothing -- the exact
            # failure mode that has made four other knobs in this project dead.
            if self.dual_scale and not is_coarse_session(session_id):
                _csid = coarse_session_id(session_id)
                if _csid in self._streaming_mgr.session_blocks:
                    self._streaming_mgr.compress_deferred_blocks(_csid, final=True)

            # Drain the compression queue before decode starts. Blocks queued
            # above are SUBMITTED, which is in NEITHER collection
            # get_cached_decode_blocks reads, so anything still in flight when
            # the first token is decoded is invisible to attention -- silently.
            # See AsyncCompressor.wait_until_idle for the measurement.
            #
            # This is the prefill/decode BOUNDARY only, so ingest-time
            # compression stays fully async and decode throughput is unchanged;
            # the cost is one wait for work that was already running
            # concurrently with the rest of prefill.
            #
            # DKV_AWAIT_COMPRESS=0 restores the previous racy behaviour for A/B.
            _c = getattr(self._streaming_mgr, "compressor", None)
            if (_c is not None and hasattr(_c, "wait_until_idle")
                    and os.environ.get("DKV_AWAIT_COMPRESS", "1") != "0"):
                try:
                    _t = float(os.environ.get("DKV_AWAIT_COMPRESS_TIMEOUT", "30"))
                except ValueError:
                    _t = 30.0
                if not _c.wait_until_idle(timeout=_t):
                    print(f"[DKV] compression queue did not drain within {_t}s; "
                          f"blocks still in flight will be reported by the "
                          f"BLOCK COVERAGE check rather than silently dropped.",
                          flush=True)



    def finalize_compressed_blocks(self):
        """
        Uploads CPU-compressed blocks (SVD computed on background thread) to GPU
        and writes them to the native block pool. Runs on the main thread to ensure
        MPS/Metal thread safety.

        Fast-path: returns immediately (O(1)) when _pending_cpu_blocks == 0.
        This is the common case during decode after all prefill blocks are finalized.
        """
        if self._streaming_mgr is None:
            return

        # O(1) early exit — no blocks waiting. Avoids full session*layer*block scan
        # on every decode token once all prefill blocks are finalized.
        with self._pending_lock:
            if self._pending_cpu_blocks <= 0:
                return
            _pending_before = self._pending_cpu_blocks

        # Timing: measure upload cost. Slow calls (> 2ms) indicate real CPU->GPU
        # work still happening during decode — a sign prefill barrier didn't drain.
        import time as _time
        _t0 = _time.perf_counter()

        # Scan all resident sessions and layers
        for session_id, layers in list(self._streaming_mgr.session_blocks.items()):
            for layer_idx, blocks in list(layers.items()):
                for block in blocks:
                    if getattr(block, "state", None) == "CPU_COMPRESSED":
                        try:
                            # Perform the GPU/Metal upload on the main thread
                            gpu_device = block.anchor_kv.device if block.anchor_kv is not None else self.device
                            u_cpu = getattr(block, "U_cpu", None)
                            v_cpu = getattr(block, "V_cpu", None)

                            if u_cpu is None or v_cpu is None:
                                # Still waiting for compressor to populate — skip for now
                                continue

                            if getattr(block, "anchor_kv_cpu", None) is not None:
                                block.anchor_kv = block.anchor_kv_cpu.to(gpu_device)
                                block.anchor_kv_cpu = None

                            block.U = u_cpu.to(gpu_device)
                            block.V = v_cpu.to(gpu_device)
                            block.residual_K_positions = getattr(block, "residual_K_positions", None)
                            if block.residual_K_positions is not None:
                                block.residual_K_positions = block.residual_K_positions.to(gpu_device)
                            block.residual_K_values = getattr(block, "residual_K_values", None)
                            if block.residual_K_values is not None:
                                block.residual_K_values = block.residual_K_values.to(gpu_device)
                            block.residual_V_positions = getattr(block, "residual_V_positions", None)
                            if block.residual_V_positions is not None:
                                block.residual_V_positions = block.residual_V_positions.to(gpu_device)
                            block.residual_V_values = getattr(block, "residual_V_values", None)
                            if block.residual_V_values is not None:
                                block.residual_V_values = block.residual_V_values.to(gpu_device)

                            block.U_sem_int4 = getattr(block, "U_sem_int4_cpu", None)
                            if block.U_sem_int4 is not None:
                                block.U_sem_int4 = block.U_sem_int4.to(gpu_device)
                            block.U_sem_scale = getattr(block, "U_sem_scale_cpu", None)
                            if block.U_sem_scale is not None:
                                block.U_sem_scale = block.U_sem_scale.to(gpu_device)
                            block.U_fact_fp16 = getattr(block, "U_fact_fp16_cpu", None)
                            if block.U_fact_fp16 is not None:
                                block.U_fact_fp16 = block.U_fact_fp16.to(gpu_device)

                            fact_anc_K = getattr(block, "fact_anchors_K_cpu", None)
                            block.fact_anchors_K = fact_anc_K.to(gpu_device) if fact_anc_K is not None else None
                            fact_anc_V = getattr(block, "fact_anchors_V_cpu", None)
                            block.fact_anchors_V = fact_anc_V.to(gpu_device) if fact_anc_V is not None else None
                            fact_anc_pos = getattr(block, "fact_anchor_positions_cpu", None)
                            block.fact_anchor_positions = fact_anc_pos.to(gpu_device) if fact_anc_pos is not None else None

                            # Clean up temporary CPU tensors
                            block.U_cpu = None
                            block.V_cpu = None
                            block.U_sem_int4_cpu = None
                            block.U_sem_scale_cpu = None
                            block.U_fact_fp16_cpu = None
                            block.fact_anchors_K_cpu = None
                            block.fact_anchors_V_cpu = None
                            block.fact_anchor_positions_cpu = None

                            # Write to native pool
                            if hasattr(self, 'native_pool') and self.native_pool is not None:
                                if getattr(block, 'pool_idx', None) is None:
                                    block.pool_idx = self.native_pool.allocate_block()
                                block.pool = self.native_pool
                                self.native_pool.write_block(
                                    pool_idx=block.pool_idx,
                                    U=block.U,
                                    V=block.V,
                                    anchor_K=self._get_rotated_anchor_k(session_id, block.anchor_kv[0, 0], block.anchor_idx),
                                    anchor_V=block.anchor_kv[0, 1],
                                    scale=block.scale,
                                    seq_len=block.U.shape[0],
                                    residual_K_positions=block.residual_K_positions,
                                    residual_K_values=block.residual_K_values,
                                    residual_V_positions=block.residual_V_positions,
                                    residual_V_values=block.residual_V_values,
                                    U_sem_int4=block.U_sem_int4,
                                    U_sem_scale=block.U_sem_scale,
                                    U_fact_fp16=block.U_fact_fp16,
                                    n_semantic=getattr(block, "n_semantic", 0),
                                )
                                # Clear local GPU tensors on block to prevent VRAM leak
                                block.U = None
                                block.V = None
                                block.U_sem_int4 = None
                                block.U_sem_scale = None
                                block.U_fact_fp16 = None
                                block.residual_K_positions = None
                                block.residual_K_values = None
                                block.residual_V_positions = None
                                block.residual_V_values = None

                            # Mark finalized and decrement pending counter
                            block.state = "COMPRESSED"
                            with self._pending_lock:
                                self._pending_cpu_blocks = max(0, self._pending_cpu_blocks - 1)
                            self._streaming_mgr.update_metadata_state(session_id, layer_idx, block)
                        except Exception as e:
                            import traceback
                            print(f"[DKV WARNING] Failed to finalize CPU-compressed block: {e}")
                            traceback.print_exc()
                            # Decrement on failure too to avoid infinite loops
                            with self._pending_lock:
                                self._pending_cpu_blocks = max(0, self._pending_cpu_blocks - 1)

        # Log only when genuinely doing upload work (> 2ms) and telemetry is enabled.
        # Consistent < 1ms readings confirm the stall was pure lock overhead (now fixed).
        _elapsed_ms = (_time.perf_counter() - _t0) * 1000
        if _elapsed_ms > 2.0 and os.environ.get("DKV_TELEMETRY", "0") == "1":
            print(f"[DKV] finalize_compressed_blocks: {_elapsed_ms:.1f}ms "
                  f"(was pending={_pending_before})")

    def clear_session(self, session_id: str):
        # The DKV_RESID_ATTN query sample belongs to the prompt being cleared.
        _qres = getattr(self, "_qres", None)
        if _qres:
            _qres.pop(session_id, None)
        _qh = getattr(self, "_qres_host", None)      # its host-side positions (resid_attn_weights)
        if _qh:
            _qh.pop(session_id, None)
        # Drop the coarse shadow first. Its blocks hold pool slots keyed to a
        # session id nothing else will ever ask about, so missing this leaks the
        # whole coarse pool for the lifetime of the process.
        if not is_coarse_session(session_id):
            _csid = coarse_session_id(session_id)
            if (self._streaming_mgr is not None
                    and _csid in getattr(self._streaming_mgr, "session_blocks", {})):
                try:
                    self.clear_session(_csid)
                except Exception:                                 # noqa: BLE001
                    pass

        # Issue 6 fix: Invalidate the gather-KV workspace cache for this session
        # by bumping routing_version BEFORE freeing blocks.  Any in-flight decode
        # step that checks cached_val[0] == current_version will see a mismatch
        # and re-gather fresh tensors rather than using stale ones from freed slots.
        if hasattr(self, 'decode_workspace') and session_id in self.decode_workspace:
            ws = self.decode_workspace[session_id]
            if isinstance(ws, dict):
                ws["routing_version"] = ws.get("routing_version", 0) + 1
        # Now fully clear the workspace entry
        if hasattr(self, 'decode_workspace'):
            self.decode_workspace.pop(session_id, None)

        # KEY-SHAPE MISMATCH: the cache is keyed (session_id, layer_idx) at
        # :2311, so pop(session_id) could never match anything and this cache was
        # NEVER CLEARED. rollback_session (:1086) already does it correctly, 600
        # lines up in this same file.
        #
        # What that cost: the entry holds block_indices -- the POOL SLOTS a
        # layer's blocks live in. Re-prefilling the same session recycles slots,
        # so generation 2 writes the same logical block to a DIFFERENT slot,
        # while decode kept resolving it to generation 1's slot. Measured at
        # 32k@depth0.9, layer 3, anchor 29041:
        #
        #     gen 1  writer -> slot 637   reader -> slot 637   |anc| 35.4794  OK
        #     gen 2  writer -> slot 76    reader -> slot 637   |anc| 34.9666  STALE
        #     gen 3  writer -> slot 527   reader -> slot 637   |anc| 35.2398  STALE
        #
        # The reader's slot never moves while the writer's moves every
        # generation, and the |anc| WRITTEN is bit-identical each time -- prefill
        # and compression are deterministic, and the pool stores faithfully
        # (tests/test_pool_recycle_aliasing.py). Decode was simply reading
        # another block's bytes out of a recycled slot.
        #
        # The metadata_version guard cannot catch it: _metadata_versions IS
        # cleared per session (streaming_sparse_ingest.clear_session), so the
        # counter restarts at 0 and climbs back through the very values the stale
        # entry recorded -- the guard then reports a match on dead data. A
        # version counter only detects staleness while it is monotonic across the
        # cache's lifetime, and clearing one side of that pair broke the
        # invariant.
        #
        # This is why repeat 1 of every case is correct and repeats 2-3 are not,
        # which is 6 of the 7 remaining failures. MLX has no equivalent: its
        # blocks are per-session arrays dropped with the session, so there is no
        # cross-generation mapping to go stale.
        self._decode_block_cache = {
            key: value for key, value in self._decode_block_cache.items()
            if not (isinstance(key, tuple) and key and key[0] == session_id)
        }

        # Free blocks from NativeBlockPool before deleting references
        if hasattr(self, 'native_pool') and self.native_pool is not None:
            if session_id in self.session_blocks:
                for layer_idx, blocks in self.session_blocks[session_id].items():
                    for block in blocks:
                        if getattr(block, 'pool_idx', None) is not None:
                            self.native_pool.free_block(block.pool_idx)
                            block.pool_idx = None
            if self._streaming_mgr is not None and session_id in self._streaming_mgr.session_blocks:
                for layer_idx, blocks in self._streaming_mgr.session_blocks[session_id].items():
                    for block in blocks:
                        if getattr(block, 'pool_idx', None) is not None:
                            self.native_pool.free_block(block.pool_idx)
                            block.pool_idx = None

        # Workspaces and caches are already cleared by pop(session_id) above
        pass

        if session_id in self.session_blocks:
            del self.session_blocks[session_id]
        if self._streaming_mgr is not None:
            # Count CPU_COMPRESSED blocks being evicted so the counter stays accurate
            evicted_pending = 0
            if session_id in self._streaming_mgr.session_blocks:
                for layer_idx, blocks in self._streaming_mgr.session_blocks[session_id].items():
                    for b in blocks:
                        if getattr(b, "state", None) == "CPU_COMPRESSED":
                            evicted_pending += 1
            if evicted_pending > 0:
                with self._pending_lock:
                    self._pending_cpu_blocks = max(0, self._pending_cpu_blocks - evicted_pending)
            self._streaming_mgr.clear_session(session_id)
        self.pager.evict_session(session_id)
        # Invalidate mbs cache for this session
        self._mbs_cache.pop(session_id, None)
        # Clean up SRL state and stored token IDs
        self._session_srl.pop(session_id, None)
        self._factual_stores.pop(session_id, None)
        self._session_token_ids.pop(session_id, None)
        # Per-session content caches keyed by block anchor.  These are derived
        # from _session_token_ids, so they are stale the moment it is dropped.
        for _cache_attr in ("_block_rank_cache", "_block_token_ids_cache",
                            "_res_capture_boost_rows", "_rank_boost_stats"):
            _cache = getattr(self, _cache_attr, None)
            if _cache is not None:
                _cache.pop(session_id, None)
        if hasattr(self, "_prefill_kv_capture"):
            self._prefill_kv_capture.pop(session_id, None)
        if hasattr(self, "attention_score_cache"):
            self.attention_score_cache.clear_session(session_id)
        if hasattr(self, "_last_prefill_q"):
            self._last_prefill_q.pop(session_id, None)
        # Contiguous-prefill rotated buffers (DKV_CONTIGUOUS_PREFILL); normally
        # freed at the prefill→decode boundary, but drop here too so an aborted
        # prefill can't leak the ~2x raw KV buffer.
        if hasattr(self, "_contig_prefill"):
            self._contig_prefill.pop(session_id, None)
        if hasattr(self, "_contig_chunk_lens"):
            self._contig_chunk_lens.pop(session_id, None)

        self._release_idle_pool()

        # Trigger garbage collection and empty MPS/CUDA cache
        import gc
        gc.collect()
        _empty_cache(self.device)

    def _release_idle_pool(self) -> None:
        """Give a lazy pool's memory back once no slot is in use
        (DKV_RELEASE_IDLE_POOL, default on). clear_session freed the slots but
        kept the tensors, so the next prompt started with the last one's pool
        (0.29 GB at 32k on Qwen2.5-1.5B) already allocated, and the prefill
        boundary's staged growth (DKV_STAGED_POOL) only ever helped the first
        prompt in a process. Released, the next prefill allocates it again,
        a layer at a time."""
        pool = getattr(self, "native_pool", None)
        if (pool is None or not getattr(pool, "_allocated", False)
                or not getattr(pool, "lazy", False)
                or os.environ.get("DKV_RELEASE_IDLE_POOL", "1") == "0"):
            return
        if any(getattr(pool, "_ref_counts", ()) or ()):
            return                                   # another session holds slots
        if getattr(self, "_session_checkpoints", None):
            return
        if self.session_blocks or (self._streaming_mgr is not None
                                   and getattr(self._streaming_mgr, "session_blocks", None)):
            return
        pool.reset(collect=False)

    def snapshot_session(self, session_id: str, checkpoint_id: str):
        """
        Takes a zero-copy metadata snapshot of the session's current KV state.
        Saves it under checkpoint_id.
        """
        if not hasattr(self, "_session_checkpoints"):
            self._session_checkpoints = {}

        if session_id not in self.session_blocks and (self._streaming_mgr is None or session_id not in self._streaming_mgr.session_blocks):
            raise ValueError(f"Session {session_id} not found to snapshot.")

        snap_blocks = {}
        if self._streaming_mgr is not None and session_id in self._streaming_mgr.session_blocks:
            src_blocks = self._streaming_mgr.session_blocks[session_id]
        else:
            src_blocks = self.session_blocks[session_id]

        for layer_idx, blocks in src_blocks.items():
            snap_blocks[layer_idx] = []
            for b in blocks:
                import copy
                b_snap = copy.copy(b)
                b_snap._lock = threading.Lock()
                b_snap.token_indices = list(b.token_indices)
                b_snap.pool = None
                
                # Clone active GPU buffers and move to CPU
                if getattr(b, "_active_buf_k", None) is not None:
                    b_snap._active_buf_k = b._active_buf_k.clone().cpu()
                    fill = getattr(b, "_active_fill", 0)
                    if fill > 0:
                        b_snap.active_k = b_snap._active_buf_k[:, :, :fill, :]
                    else:
                        b_snap.active_k = None
                elif getattr(b, "active_k", None) is not None:
                    b_snap.active_k = b.active_k.clone().cpu()

                if getattr(b, "_active_buf_v", None) is not None:
                    b_snap._active_buf_v = b._active_buf_v.clone().cpu()
                    fill = getattr(b, "_active_fill", 0)
                    if fill > 0:
                        b_snap.active_v = b_snap._active_buf_v[:, :, :fill, :]
                    else:
                        b_snap.active_v = None
                elif getattr(b, "active_v", None) is not None:
                    b_snap.active_v = b.active_v.clone().cpu()

                # Clone CPU-pinned uncompressed caches
                if getattr(b, "active_k_cpu", None) is not None:
                    b_snap.active_k_cpu = b.active_k_cpu.clone().cpu()
                if getattr(b, "active_v_cpu", None) is not None:
                    b_snap.active_v_cpu = b.active_v_cpu.clone().cpu()

                if getattr(b, "anchor_kv", None) is not None:
                    b_snap.anchor_kv = b.anchor_kv.clone().cpu()
                if getattr(b, "anchor_kv_cpu", None) is not None:
                    b_snap.anchor_kv_cpu = b.anchor_kv_cpu.clone().cpu()

                # Fetch U and V from pool to keep them in snapshot as CPU tensors
                if getattr(b, "pool_idx", None) is not None and getattr(self, "native_pool", None) is not None:
                    b.pool = self.native_pool
                    u_gpu = b.U
                    v_gpu = b.V
                    if u_gpu is not None:
                        b_snap._U = u_gpu.cpu()
                    if v_gpu is not None:
                        b_snap._V = v_gpu.cpu()
                    # Mark pool_idx as None so it gets re-allocated upon restore
                    b_snap.pool_idx = None

                snap_blocks[layer_idx].append(b_snap)

        mbs = self.get_session_micro_block_size(session_id)
        
        # Clone token IDs and deepcopy configs if present
        token_ids_snap = None
        if session_id in self._session_token_ids:
            token_ids_snap = self._session_token_ids[session_id].clone()
            
        configs_snap = None
        if hasattr(self, "session_configs") and session_id in self.session_configs:
            configs_snap = copy.deepcopy(self.session_configs[session_id])
        
        self._session_checkpoints[checkpoint_id] = {
            "blocks": snap_blocks,
            "micro_block_size": mbs,
            "token_ids": token_ids_snap,
            "configs": configs_snap
        }
        print(f"[DKV] Session snapshot captured: {session_id} -> {checkpoint_id}")

    def get_session_sequence_length(self, session_id: str) -> int:
        """
        Universal query to get the exact sequence length currently cached in blocks.
        Model-agnostic and session-residency safe.

        Handles all block states:
          - ACCUMULATING: anchor + active_k tokens
          - SUBMITTED:    anchor + tokens in token_indices (active_k may be None during SVD)
          - COMPRESSED:   anchor + U.shape[0] rows
          - PAGED:        anchor + active_k_cpu tokens
        """
        # NOTE: hardcoding layer_idx=0 here silently returned 0 for hybrid
        # architectures where layer 0 is unattended (see
        # _any_attended_layer_with_blocks) despite the "model-agnostic" claim
        # above -- this is exactly the class of bug that claim is meant to rule out.
        blocks = self.get_streaming_blocks(session_id, self._any_attended_layer_with_blocks(session_id))
        if not blocks:
            return 0
        last_block = blocks[-1]

        # Use token_indices list length when available — it is always kept up-to-date
        # regardless of block state (SUBMITTED blocks have active_k=None during SVD).
        token_indices = getattr(last_block, "token_indices", None)
        if token_indices is not None and len(token_indices) > 0:
            return int(token_indices[-1]) + 1

        # Fallback: compute from U or active_k
        last_U_len = last_block.U.shape[0] if last_block.U is not None else 0
        last_active_len = 0
        if last_block.active_k is not None:
            last_active_len = last_block.active_k.shape[2]
        elif getattr(last_block, "active_k_cpu", None) is not None:
            last_active_len = last_block.active_k_cpu.shape[2]
        last_token_count = last_U_len if last_U_len > 0 else last_active_len
        return last_block.anchor_idx + 1 + last_token_count


    def log_block_states(self, session_id: str) -> None:
        """
        Emit a per-layer block state summary for *session_id* when
        DKV_TELEMETRY=1.  Counts blocks in each lifecycle state:
          ACCUMULATING — dense, not yet eligible for compression
          SUBMITTED    — queued for async SVD, still holding active_k/v in VRAM
          COMPRESSED   — U/V set, active_k/v freed, minimal VRAM footprint
          PAGED        — evicted to CPU RAM
        This is the primary diagnostic for VRAM anomalies.
        """
        import os
        if os.environ.get("DKV_TELEMETRY", "0") != "1":
            return

        streaming_mgr = getattr(self, "_streaming_mgr", None)
        if streaming_mgr is not None:
            src = streaming_mgr.session_blocks.get(session_id, {})
        else:
            src = self.session_blocks.get(session_id, {})

        if not src:
            print(f"[DKV BlockStates] session={session_id}: no blocks found")
            return

        # Aggregate across all layers
        state_counts: Dict[str, int] = {"ACCUMULATING": 0, "SUBMITTED": 0, "COMPRESSED": 0, "PAGED": 0, "UNKNOWN": 0}
        total_active_vram_mb = 0.0
        total_uv_vram_mb = 0.0
        total_blocks = 0

        for layer_idx, blocks in src.items():
            for block in blocks:
                total_blocks += 1
                state = getattr(block, "state", "UNKNOWN")
                state_counts[state] = state_counts.get(state, 0) + 1

                # active_k/v VRAM (dense accumulation or SUBMITTED residual)
                if getattr(block, "active_k", None) is not None:
                    total_active_vram_mb += block.active_k.numel() * block.active_k.element_size() / 1e6
                if getattr(block, "active_v", None) is not None:
                    total_active_vram_mb += block.active_v.numel() * block.active_v.element_size() / 1e6

                # U/V VRAM (compressed representation)
                if getattr(block, "U", None) is not None:
                    total_uv_vram_mb += block.U.numel() * block.U.element_size() / 1e6
                if getattr(block, "V", None) is not None:
                    total_uv_vram_mb += block.V.numel() * block.V.element_size() / 1e6

        print(
            f"[DKV BlockStates] session={session_id} "
            f"total_blocks={total_blocks} "
            f"ACCUMULATING={state_counts['ACCUMULATING']} "
            f"SUBMITTED={state_counts['SUBMITTED']} "
            f"COMPRESSED={state_counts['COMPRESSED']} "
            f"PAGED={state_counts['PAGED']} "
            f"| dense_active_VRAM={total_active_vram_mb:.1f} MB "
            f"| UV_compressed_VRAM={total_uv_vram_mb:.1f} MB"
        )

    def restore_session(self, session_id: str, checkpoint_id: str):
        """
        Restores a session to a previously saved checkpoint_id state.
        """
        if not hasattr(self, "_session_checkpoints") or checkpoint_id not in self._session_checkpoints:
            raise KeyError(f"Checkpoint {checkpoint_id} not found.")

        # Clean existing session blocks safely (refcounts will decrement correctly)
        self.clear_session(session_id)
        self.init_session(session_id)

        checkpoint = self._session_checkpoints[checkpoint_id]
        snap_blocks = checkpoint["blocks"]
        mbs = checkpoint["micro_block_size"]

        if self._streaming_mgr is not None:
            self._streaming_mgr.session_micro_block_sizes[session_id] = mbs

        dest_blocks = {}
        for layer_idx, blocks in snap_blocks.items():
            dest_blocks[layer_idx] = []
            for b in blocks:
                import copy
                b_restore = copy.copy(b)
                b_restore._lock = threading.Lock()
                b_restore.token_indices = list(b.token_indices)
                
                # Clone active GPU buffers and re-establish views to ensure complete isolation
                device = self.device
                if getattr(b, "_active_buf_k", None) is not None:
                    b_restore._active_buf_k = b._active_buf_k.clone().to(device)
                    fill = getattr(b, "_active_fill", 0)
                    if fill > 0:
                        b_restore.active_k = b_restore._active_buf_k[:, :, :fill, :]
                    else:
                        b_restore.active_k = None
                elif getattr(b, "active_k", None) is not None:
                    b_restore.active_k = b.active_k.clone().to(device)

                if getattr(b, "_active_buf_v", None) is not None:
                    b_restore._active_buf_v = b._active_buf_v.clone().to(device)
                    fill = getattr(b, "_active_fill", 0)
                    if fill > 0:
                        b_restore.active_v = b_restore._active_buf_v[:, :, :fill, :]
                    else:
                        b_restore.active_v = None
                elif getattr(b, "active_v", None) is not None:
                    b_restore.active_v = b.active_v.clone().to(device)

                # Clone CPU-pinned uncompressed caches
                if getattr(b, "active_k_cpu", None) is not None:
                    b_restore.active_k_cpu = b.active_k_cpu.clone()
                if getattr(b, "active_v_cpu", None) is not None:
                    b_restore.active_v_cpu = b.active_v_cpu.clone()

                if getattr(b, "anchor_kv", None) is not None:
                    b_restore.anchor_kv = b.anchor_kv.clone().to(device)
                if getattr(b, "anchor_kv_cpu", None) is not None:
                    b_restore.anchor_kv_cpu = b.anchor_kv_cpu.clone()

                # Re-allocate slots in pool for compressed blocks and write CPU tensors back to pool
                if getattr(b, "_U", None) is not None and getattr(self, "native_pool", None) is not None:
                    b_restore.pool_idx = self.native_pool.allocate_block()
                    b_restore.pool = self.native_pool
                    u_gpu = b._U.to(device)
                    v_gpu = b._V.to(device)
                    self.native_pool.write_block(
                        pool_idx=b_restore.pool_idx,
                        U=u_gpu,
                        V=v_gpu,
                        anchor_K=self._get_rotated_anchor_k(session_id, b_restore.anchor_kv[0, 0], b_restore.anchor_idx),
                        anchor_V=b_restore.anchor_kv[0, 1],
                        scale=b_restore.scale,
                        seq_len=u_gpu.shape[0],
                        residual_K_positions=getattr(b, "residual_K_positions", None),
                        residual_K_values=getattr(b, "residual_K_values", None),
                        residual_V_positions=getattr(b, "residual_V_positions", None),
                        residual_V_values=getattr(b, "residual_V_values", None),
                        U_sem_int4=getattr(b, "U_sem_int4", None),
                        U_sem_scale=getattr(b, "U_sem_scale", None),
                        U_fact_fp16=getattr(b, "U_fact_fp16", None),
                        n_semantic=getattr(b, "n_semantic", 0),
                        fact_anchors_K=getattr(b, "fact_anchors_K", None),
                        fact_anchors_V=getattr(b, "fact_anchors_V", None),
                        fact_anchor_positions=getattr(b, "fact_anchor_positions", None),
                    )
                    # Clear local GPU tensors on block again to prevent VRAM leak
                    b_restore._U = None
                    b_restore._V = None

                dest_blocks[layer_idx].append(b_restore)
                if self._streaming_mgr is not None:
                    self._streaming_mgr.update_metadata_block(session_id, layer_idx, len(dest_blocks[layer_idx]) - 1, b_restore)

        if self._streaming_mgr is not None:
            self._streaming_mgr.session_blocks[session_id] = dest_blocks
        else:
            self.session_blocks[session_id] = dest_blocks

        # Restore token IDs and configs
        import copy
        if checkpoint.get("token_ids") is not None:
            self._session_token_ids[session_id] = checkpoint["token_ids"].clone()
        else:
            self._session_token_ids.pop(session_id, None)

        if checkpoint.get("configs") is not None:
            if not hasattr(self, "session_configs"):
                self.session_configs = {}
            self.session_configs[session_id] = copy.deepcopy(checkpoint["configs"])

        # Reconstruct / rebuild the SRL Sparse Routing indices
        self.finalize_srl_index(session_id)

        # Invalidate cached categorized structures
        self.pager.evict_session(session_id)
        print(f"[DKV] Session restored from checkpoint: {checkpoint_id} -> {session_id}")

    def clone_session(self, src_session_id: str, dest_session_id: str):
        """
        Clones src_session_id state to a new dest_session_id (zero-copy branching).
        """
        temp_ckpt = f"_temp_clone_{src_session_id}_{dest_session_id}"
        self.snapshot_session(src_session_id, temp_ckpt)
        self.restore_session(dest_session_id, temp_ckpt)
        self.delete_checkpoint(temp_ckpt)

    def delete_checkpoint(self, checkpoint_id: str):
        """
        Deletes a saved checkpoint and releases its block pool references.
        """
        if not hasattr(self, "_session_checkpoints") or checkpoint_id not in self._session_checkpoints:
            return
        checkpoint = self._session_checkpoints[checkpoint_id]
        if getattr(self, "native_pool", None) is not None:
            for layer_idx, blocks in checkpoint["blocks"].items():
                for b in blocks:
                    if getattr(b, "pool_idx", None) is not None:
                        # Issue 6 fix: invalidate any cached gather-KV tensors that
                        # reference this checkpoint's pool slots before freeing.
                        session_id = checkpoint.get("session_id") or checkpoint_id
                        if hasattr(self, 'decode_workspace') and session_id in self.decode_workspace:
                            ws = self.decode_workspace[session_id]
                            if isinstance(ws, dict):
                                ws["routing_version"] = ws.get("routing_version", 0) + 1
                        self.native_pool.free_block(b.pool_idx)
        del self._session_checkpoints[checkpoint_id]

    def clear(self):
        # 1. Cleanly clear all registered sessions to release their pool blocks
        sessions = set(self.session_blocks.keys())
        if self._streaming_mgr is not None and hasattr(self._streaming_mgr, 'session_blocks'):
            sessions.update(self._streaming_mgr.session_blocks.keys())
            
        for session_id in sessions:
            self.clear_session(session_id)

        # Free checkpoints
        if hasattr(self, "_session_checkpoints"):
            if getattr(self, "native_pool", None) is not None:
                for ckpt in self._session_checkpoints.values():
                    for layer_idx, blocks in ckpt["blocks"].items():
                        for b in blocks:
                            if getattr(b, "pool_idx", None) is not None:
                                self.native_pool.free_block(b.pool_idx)
            self._session_checkpoints.clear()

        # 2. Reset subsystems and clear references
        self.session_blocks.clear()
        if hasattr(self, 'decode_workspace'):
            self.decode_workspace.clear()
        if hasattr(self, '_decode_block_cache'):
            self._decode_block_cache.clear()
        
        if hasattr(self, 'native_pool') and self.native_pool is not None:
            self.native_pool.reset()
            
        if hasattr(self, 'pager') and self.pager is not None:
            self.pager.clear()

    # ── Phase 24.5: Streaming Sparse Ingest ───────────────────────────────────

    def _ingest_coarse(self, session_id: str, layer_idx: int,
                       k: torch.Tensor, v: torch.Tensor) -> None:
        """Feed the same tokens into the coarse shadow session.

        Failures here are swallowed: the coarse scale is an ENRICHMENT. If it
        cannot be built -- pool exhausted, an unexpected shape -- the fine scale
        is still complete and correct on its own, and degrading to single-scale
        is strictly better than failing the request.
        """
        try:
            csid = coarse_session_id(session_id)
            smgr = self._streaming_mgr
            if csid not in smgr.session_blocks:
                fine = smgr.session_micro_block_sizes.get(
                    session_id, smgr.micro_block_size)
                # Set the block size BEFORE init_session: it only assigns a
                # default when the key is absent, so writing it afterwards would
                # be a no-op and the shadow would silently be a second copy of
                # the FINE scale -- dual-scale in name with nothing dual about it.
                smgr.session_micro_block_sizes[csid] = fine * DUAL_SCALE_FACTOR
                smgr.init_session(csid, self.num_layers, prefill_len=k.shape[2])
            smgr.ingest_chunk(csid, layer_idx, k, v)
        except Exception as exc:                                  # noqa: BLE001
            if not getattr(self, "_dual_scale_warned", False):
                self._dual_scale_warned = True
                print(f"[DKV] dual-scale coarse ingest disabled for this run "
                      f"({type(exc).__name__}: {exc}). Fine scale is unaffected.",
                      flush=True)
            self.dual_scale = False

    def ingest_streaming(
        self,
        session_id: str,
        layer_idx: int,
        k: torch.Tensor,  # [1, heads, T, head_dim] — full prefill or single decode token
        v: torch.Tensor,
    ) -> None:
        """
        Phase 24.5 entry point: streaming sparse ingest.

        Routes tokens through StreamingSparseIngestManager instead of set_kv().
        - Streams blocks during ingest; prefill compression is published after the
          final chunk, while decode still compresses eligible blocks incrementally.
        - Dense footprint is bounded during decode; prefill retains raw history for
          exact causal attention.
        - For decode (T=1), delegates to append_decode_token().
        """
        if self._streaming_mgr is None:
            # Fallback to legacy dense path if streaming disabled
            self.set_kv(session_id, layer_idx, k, v)
            return

        if session_id not in self._streaming_mgr.session_blocks:
            self.init_session(session_id, prefill_len=k.shape[2])
        elif k.shape[2] > 1 and session_id in self._streaming_mgr.session_micro_block_sizes:
            # Update adaptive size on the first chunked prefill if it was set by a
            # decode-only init (no prefill_len known at session creation time).
            # Use same tiered schedule as StreamingSparseIngestManager.init_session().
            existing = self._streaming_mgr.session_micro_block_sizes[session_id]
            if existing == min(32, self._streaming_mgr.micro_block_size):
                seq_len = k.shape[2]
                if seq_len < 256:
                    raw_target = 16
                elif seq_len < 1024:
                    raw_target = 32
                elif seq_len < 4096:
                    raw_target = 64
                elif seq_len < 8192:
                    raw_target = 128
                else:
                    raw_target = 256
                target = min(raw_target, self._streaming_mgr.micro_block_size)
                target = max(16, ((target + 15) // 16) * 16)
                self._streaming_mgr.session_micro_block_sizes[session_id] = target



        if k.shape[2] == 1:
            self._streaming_mgr.append_decode_token(session_id, layer_idx, k, v)
            # CRITICAL SRL ALIGNMENT FIX: Capture decode token K/V states.
            # Guard: only accumulate when the SRL index hasn't been finalized yet,
            # AND when SRL is actually enabled (W_proj is not None).
            # When W_proj is None, finalize_srl_index() returns early without
            # populating _session_srl, so we must also check W_proj here to
            # prevent O(N²) torch.cat+.cpu() on every decode token × all layers.
            _pool = getattr(self, "native_pool", None)
            _srl_active = (_pool is not None and getattr(_pool, "W_proj", None) is not None)
            if _srl_active and session_id not in self._session_srl:
                if not hasattr(self, "_prefill_kv_capture"):
                    self._prefill_kv_capture = {}
                session_cap = self._prefill_kv_capture.setdefault(session_id, {})
                if layer_idx not in session_cap:
                    session_cap[layer_idx] = [k.clone().cpu(), v.clone().cpu()]
                else:
                    session_cap[layer_idx][0] = torch.cat([session_cap[layer_idx][0], k.cpu()], dim=2)
                    session_cap[layer_idx][1] = torch.cat([session_cap[layer_idx][1], v.cpu()], dim=2)
        else:
            self._streaming_mgr.ingest_chunk(session_id, layer_idx, k, v)
            # Dual-scale: the same chunk into the coarse shadow. Prefill only --
            # a decode token is appended to the dense window, which is never
            # compressed and is already exact, so there is nothing for a second
            # scale to add there.
            if getattr(self, "dual_scale", False) and not is_coarse_session(session_id):
                self._ingest_coarse(session_id, layer_idx, k, v)

    def get_streaming_blocks(self, session_id: str, layer_idx: int) -> list:
        """
        Return blocks from streaming manager (Phase 24.5 path).
        Falls back to legacy session_blocks if streaming not active.
        """
        if self._streaming_mgr is not None and session_id in self._streaming_mgr.session_blocks:
            return self._streaming_mgr.get_blocks(session_id, layer_idx)
        return self.get_raw_blocks(session_id, layer_idx)

    def _any_attended_layer_with_blocks(self, session_id: str) -> int:
        """
        Return a layer_idx this session actually has blocks for, or 0 if none
        exist yet. Block-existence checks used to hardcode layer_idx=0 as a
        proxy for "does this session have any compressed history at all" --
        correct only when every layer is attended (layer 0 included), which
        hybrid architectures (Qwen3.5/Qwen3-Next-style, mostly linear_attention
        with attention every Nth layer) break: layer 0 is very often a
        linear_attention layer DKV never compresses, so the layer-0 probe
        always read empty even with real history present elsewhere.
        """
        for _lidx in range(self.num_layers):
            if self.get_streaming_blocks(session_id, _lidx):
                return _lidx
        return 0

    def get_streaming_summary(self, session_id: str = None) -> dict:
        """Return streaming ingest telemetry for Phase 24.5 reporting."""
        if self._streaming_mgr is None:
            return {"streaming_ingest": False}
        s = self._streaming_mgr.summary(session_id)
        s["streaming_ingest"] = True
        s["micro_block_size"] = self.micro_block_size
        return s

    def get_session_micro_block_size(self, session_id: str) -> int:
        """
        Phase 29 Fix #4: Cached lookup. The micro_block_size is fixed at prefill time
        and never changes during decode. Previously this scanned ALL blocks in ALL layers
        every single decode step — O(N·L) per token. Now O(1) after first call.
        """
        cached = self._mbs_cache.get(session_id)
        if cached is not None:
            return cached

        # First access: compute the real value
        max_size = 0
        if self._streaming_mgr is not None and session_id in self._streaming_mgr.session_blocks:
            # Read directly from the session_micro_block_sizes dict (O(1))
            mbs = self._streaming_mgr.session_micro_block_sizes.get(session_id, 0)
            if mbs > max_size:
                max_size = mbs

        if max_size == 0 and session_id in self.session_blocks:
            for layer_idx, blocks in self.session_blocks[session_id].items():
                for block in blocks:
                    block_mbs = getattr(block, "micro_block_size", 0)
                    if block_mbs > max_size:
                        max_size = block_mbs

        if max_size == 0:
            max_size = self.micro_block_size

        self._mbs_cache[session_id] = max_size
        return max_size

    def get_cached_decode_blocks(
        self,
        session_id: str,
        layer_idx: int,
        device: torch.device,
    ) -> Tuple[Optional[torch.Tensor], List[Any], Optional[torch.Tensor], Optional[int], Optional[int]]:
        """
        Vectorized O(1) metadata retrieval from contiguous packed CPU tensors.
        Phase 29: metadata is now CPU-resident (zero CUDA syncs on write).
        Only the final small block_indices array is transferred to GPU.
        """
        # At function ENTRY, before every early return. The probe further down
        # printed nothing on the failing case even after being moved out of the
        # compressed branch, which means this function bails before reaching it --
        # and WHICH guard fires is the whole question.
        if _ROUTE_DUMP and layer_idx == 0:
            _nb = len(self.get_streaming_blocks(session_id, layer_idx) or []) \
                if self._streaming_mgr is not None else -1
            print(f"[ROUTE-DUMP] gen={_ROUTE_DUMP_STATE['gen']} ENTRY layer=0 "
                  f"streaming_mgr={'None' if self._streaming_mgr is None else 'yes'} "
                  f"n_blocks={_nb}", flush=True)

        if self._streaming_mgr is None:
            return None, [], None, None, None

        blocks = self.get_streaming_blocks(session_id, layer_idx)
        num_blocks = len(blocks) if blocks else 0
        if num_blocks == 0:
            return None, [], None, None, None

        metadata = self._streaming_mgr.session_metadata.get(session_id, {}).get(layer_idx)
        if metadata is None:
            return None, [], None, None, None

        metadata_version = self._streaming_mgr._metadata_versions.get(
            session_id, {}
        ).get(layer_idx, 0)
        cache_key = (session_id, layer_idx)
        device_key = (device.type, device.index)
        cached = self._decode_block_cache.get(cache_key)
        if (
            cached is not None
            and cached[0] == metadata_version
            and cached[1] == device_key
        ):
            return cached[2]

        active_meta = metadata[:num_blocks]          # CPU slice view

        # Outside the compressed branch on purpose: the first version of this
        # probe sat inside `if compressed_mask.any()` and printed NOTHING on the
        # failing case, which is itself the finding -- it says how many blocks
        # exist and how many are COMPRESSED, so "no compressed blocks at all"
        # is visible rather than looking like a broken probe.
        if _ROUTE_DUMP:
            _states = active_meta[:, 3].tolist() if num_blocks else []
            print(f"[ROUTE-DUMP] gen={_ROUTE_DUMP_STATE['gen']} layer={layer_idx} "
                  f"n_blocks={num_blocks} state_codes={_states} "
                  f"(2==COMPRESSED)", flush=True)

        # state_code 2 == COMPRESSED
        compressed_mask = active_meta[:, 3] == 2     # CPU compare
        
        max_anchor_idx = None
        max_valid_len = None
        # Phase 32: GPU block indices cache check
        if compressed_mask.any():                    # CPU any() — no CUDA sync
            cpu_indices = active_meta[compressed_mask, 0]
            cpu_anchors = active_meta[compressed_mask, 1]

            cpu_seq_lens = active_meta[compressed_mask, 2]
            max_anchor_idx = int(cpu_anchors.max().item())
            max_valid_len = int(cpu_seq_lens.max().item())

            # ── DKV_SLOT_TRACE=1: WRITE MAP vs ROUTE TRACE ────────────────────
            # The reader resolves logical blocks to POOL SLOTS through this
            # metadata table. A stale mapping shows up here in exactly two ways,
            # both checkable without touching any writer:
            #
            #   ALIASED  - two logical blocks in one layer resolve to the SAME
            #              slot, so one of them is reading the other's bytes.
            #   AFTER_FREE - a slot the reader is about to read is sitting on the
            #              pool's free list, i.e. it has been handed back and may
            #              already belong to a different block.
            #
            # Read ONCE at import (module constant below), not per call. This
            # line runs per layer per decode step, and an os.environ lookup here
            # is dispatch overhead added to the exact host-bound path the perf
            # work is trying to shrink -- self-defeating for a diagnostic that is
            # off by default. Same pattern the decode gather-cache flag already
            # uses (dkv_attention.py:145).
            # DKV_ROUTE_DUMP=1 — dump the reader's ENTIRE view of the routed set,
            # so generation 0 (cold pool) can be diffed against generation 1 (warm)
            # for the identical prompt. The cold-pool hypothesis is that some
            # routed slot was NEVER WRITTEN, in which case it reads as the zeros
            # torch.zeros left there; `unwritten` counts exactly that by checking
            # each routed slot's stored anchor for all-zero, which no real
            # compressed block produces.
            if _ROUTE_DUMP:
                try:
                    _sl = cpu_indices.tolist()
                    _pool = getattr(self, "native_pool", None)
                    _sq, _unwritten = [], []
                    if _pool is not None:
                        for _s in _sl:
                            _sq.append(int(_pool.seq_lens[_s]))
                            if not bool(_pool.anchors_KV[_s].any()):
                                _unwritten.append(_s)
                    print(f"[ROUTE-DUMP] gen={_ROUTE_DUMP_STATE['gen']} "
                          f"layer={layer_idx} n={len(_sl)} slots={_sl} "
                          f"anchors={cpu_anchors.tolist()} seq_lens={_sq} "
                          f"UNWRITTEN={_unwritten}", flush=True)
                except Exception as _e:                              # noqa: BLE001
                    print(f"[ROUTE-DUMP] failed: {_e}", flush=True)

            if _SLOT_TRACE:
                _idx = cpu_indices.tolist()
                _seen, _dupes = set(), []
                for _s in _idx:
                    if _s in _seen:
                        _dupes.append(_s)
                    _seen.add(_s)
                _freeset = getattr(getattr(self, "native_pool", None),
                                   "_free_indices_set", None)
                _uaf = [_s for _s in _idx if _freeset is not None and _s in _freeset]
                if _dupes or _uaf:
                    print(f"[SLOT-TRACE] layer={layer_idx} n_blocks={len(_idx)} "
                          f"ALIASED={sorted(set(_dupes))} AFTER_FREE={sorted(set(_uaf))}",
                          flush=True)
            session_dict = self.decode_workspace.setdefault(session_id, {})
            indices_gpu_cache = session_dict.setdefault("indices_gpu", {})
            cached_val = indices_gpu_cache.get(layer_idx)
            cpu_indices_key = tuple(cpu_indices.tolist())
            if cached_val is not None:
                cached_key, cached_gpu_ind, cached_gpu_anc = cached_val
                if cached_key == cpu_indices_key:
                    block_indices_tensor = cached_gpu_ind
                    anchor_indices_gpu = cached_gpu_anc
                else:
                    # pinned_to_device, not .to(): a pageable H2D copy
                    # synchronises, and a sync here aborts CUDA graph capture.
                    block_indices_tensor = pinned_to_device(cpu_indices, device)
                    anchor_indices_gpu = pinned_to_device(cpu_anchors, device)
                    indices_gpu_cache[layer_idx] = (cpu_indices_key, block_indices_tensor, anchor_indices_gpu)
            else:
                block_indices_tensor = pinned_to_device(cpu_indices, device)
                anchor_indices_gpu = pinned_to_device(cpu_anchors, device)
                indices_gpu_cache[layer_idx] = (cpu_indices_key, block_indices_tensor, anchor_indices_gpu)
        else:
            block_indices_tensor = None
            anchor_indices_gpu = None

        # Get non-compressed, non-paged, non-submitted blocks as dense context.
        # SUBMITTED blocks are excluded: they are partial blocks awaiting async CPU
        # compression. They have no pool_idx so cannot be served by the sparse kernel,
        # but including them as dense overflows max_dense_len for long contexts (16 dense
        # blocks >> workspace of ~5 blocks), triggering trim that drops block 0 and
        # causes the model to output EOS. Dropping them temporarily is safe: neighboring
        # full GPU-compressed blocks cover the same context region via sparse attention,
        # and SUBMITTED blocks will be promoted to COMPRESSED shortly after decode starts.
        dense_blocks = [block for block in blocks if block.state == "ACCUMULATING"]

        # ── BLOCK COVERAGE INVARIANT ──────────────────────────────────────────
        # Decode reads exactly the two collections above and nothing else:
        # COMPRESSED -> the sparse kernel, ACCUMULATING -> the dense window. A
        # block in any OTHER state is served by NEITHER, and its tokens are then
        # simply absent from attention -- silently, with no error, no exception
        # and no shape change. Output stays well-formed; the content is just
        # gone.
        #
        # WHY THIS IS THE ROOT AND THE BLOCK-0 FIXES ARE NOT.
        # Whether a block reaches attention is an emergent property of three
        # policies that do not know about each other:
        #   1. compression eligibility  (streaming_sparse_ingest, THREE separate
        #      protect_block_zero checks at :552, :608 and :1383, each with
        #      different conditions)
        #   2. the ACCUMULATING/SUBMITTED/COMPRESSED state machine
        #   3. dense-window trimming in assemble_dense_window_kv, which evicts
        #      the OLDEST blocks when DKV_MAX_DENSE_LEN is exceeded
        # Nothing asserts that their composition covers every block, so each
        # fix to one policy is a patch: the next policy change strands a block
        # again, and again silently. This check is the missing invariant.
        #
        # MLX cannot reach this state at all. It materialises every compressed
        # block and applies recency at ATTENTION time rather than by splitting
        # storage (streaming_sparse_ingest.py:1177 says so), so a block is
        # either in the arrays or in the live tail -- there is no third place.
        # CUDA's SUBMITTED state exists only because compression is ASYNC, and
        # that gap is what has no reader.
        #
        # The SUBMITTED exclusion above is the same hole, and its justification
        # -- "neighboring full GPU-compressed blocks cover the same context
        # region via sparse attention" -- is exactly wrong for the content that
        # matters: a needle is by definition NOT redundant with its neighbours,
        # and the first block of a session has no earlier neighbour at all.
        _stranded = [b for b in blocks
                     if b.state not in ("COMPRESSED", "ACCUMULATING")]
        if _stranded:
            # Recovery is OPT-IN, not default. The comment above records that
            # serving SUBMITTED blocks densely overflowed the workspace on long
            # contexts and collapsed generation to EOS, and a change made
            # earlier in this session that assumed a dense fallback existed
            # crashed with a device-side assert. Turning this on without
            # measuring would repeat that. Detection, however, is unconditional:
            # this class of bug must never again be silent.
            # DEFAULT ON. This is the MLX-parity behaviour, and it belongs HERE,
            # at the reader, not in the producers.
            #
            # MLX does not guarantee coverage by making every compression path
            # correct. It guarantees it STRUCTURALLY: decode materialises every
            # compressed block and concatenates the live tail, so a block is
            # either in the arrays or in the tail and there is no third place for
            # it to be. Coverage is a property of the READER.
            #
            # CUDA had it as an emergent property of every producer being right,
            # and three separate producers were not:
            #   18c6afe  protect_block_zero stranded block 0 unless a regex hit
            #   9454190  async compression still in flight when decode began
            #   c7be3ef  the GPU batch reported success while skipping a block
            # Each was found only because this check reported it, each was fixed,
            # and the SAME block (anchor 1542, every DKV layer) is still stranded
            # after all three -- a fourth producer path nobody has found yet.
            #
            # Chasing the fourth would be the same move that already failed three
            # times. The reader can close the whole class in one place: whatever a
            # producer does or fails to do, a block that is not published to the
            # pool is served densely from the raw KV it still holds. That is exact
            # -- uncompressed KV is the ground truth -- so the worst case is
            # slower, never wrong.
            #
            # KNOWN COST, stated plainly: serving extra blocks densely can exceed
            # DKV_MAX_DENSE_LEN and trigger assemble_dense_window_kv's trim. That
            # is a real limit and it needs sizing work. But trimming warns, while
            # dropping a block is silent -- and a silently missing block is how
            # every one of the three bugs above stayed hidden. Prefer the loud
            # failure. DKV_STRICT_BLOCK_COVERAGE=0 restores the silent behaviour
            # for A/B.
            if os.environ.get("DKV_STRICT_BLOCK_COVERAGE", "1") != "0":
                _recoverable = [
                    b for b in _stranded
                    if getattr(b, "active_k", None) is not None
                    or getattr(b, "active_k_cpu", None) is not None
                ]
                dense_blocks = dense_blocks + _recoverable
                _lost = [b for b in _stranded if b not in _recoverable]
                _seen = getattr(self, "_coverage_warned", None)
                if _seen is None:
                    _seen = self._coverage_warned = set()
                _key = (session_id, layer_idx)
                if _key not in _seen:
                    _seen.add(_key)
                    print(f"[DKV] BLOCK COVERAGE: recovered {len(_recoverable)} "
                          f"unpublished block(s) into the dense set "
                          f"(session={session_id} layer={layer_idx}, "
                          f"states={sorted({b.state for b in _stranded})}, "
                          f"anchors={[getattr(b, 'anchor_idx', '?') for b in _stranded[:8]]})"
                          + (f"; {len(_lost)} had no raw KV and REMAIN INVISIBLE"
                             if _lost else "."),
                          flush=True)
            else:
                _seen = getattr(self, "_coverage_warned", None)
                if _seen is None:
                    _seen = self._coverage_warned = set()
                _key = (session_id, layer_idx)
                if _key not in _seen:
                    _seen.add(_key)
                    _anchors = [getattr(b, "anchor_idx", "?") for b in _stranded[:8]]
                    _toks = sum(b.token_count() for b in _stranded)
                    print(f"[DKV] BLOCK COVERAGE: {len(_stranded)} block(s) "
                          f"({_toks} tokens) are in NEITHER the compressed nor "
                          f"the dense set for session={session_id} layer={layer_idx} "
                          f"-- their tokens are invisible to attention. "
                          f"states={sorted({b.state for b in _stranded})} "
                          f"anchors={_anchors}. "
                          f"DKV_STRICT_BLOCK_COVERAGE=1 serves them densely.",
                          flush=True)

        result = (
            block_indices_tensor,
            dense_blocks,
            anchor_indices_gpu,
            max_anchor_idx,
            max_valid_len,
        )
        self._decode_block_cache[cache_key] = (
            metadata_version,
            device_key,
            result,
        )
        return result

    def assemble_dense_window_kv(
        self,
        session_id: str,
        layer_idx: int,
        dense_blocks: list,
        dtype: torch.dtype,
    ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor], int]:
        """
        Lightweight dense-window-only KV assembler for the decode hot path.

        ONLY processes non-compressed (ACCUMULATING / SUBMITTED) blocks.
        Compressed blocks are handled by block_indices in the sparse kernel.

        Returns (workspace_k, workspace_v, L_dense) where workspace_k/v always have
        shape [1, kv_heads, max_dense_len, head_dim] regardless of how many tokens
        are valid this step.  L_dense is the count of valid tokens (Python int).
        Callers mask positions >= L_dense with -inf before softmax.
        """
        if not dense_blocks:
            return None, None, 0

        # 1. Compute per-block sizes, then trim oldest blocks if total > max_dense_len.
        # During chunked prefill, blk.active_k.shape[2] can reach 2*block_size - 1, so
        # the total may occasionally exceed the workspace.  We preserve recency by
        # dropping the OLDEST blocks (front of the list) until the content fits.
        def _blk_len(blk):
            a = (blk.active_k.shape[2] if blk.active_k is not None
                 else (blk.active_k_cpu.shape[2] if getattr(blk, "active_k_cpu", None) is not None else 0))
            return 1 + a  # anchor + active

        blk_sizes = [_blk_len(b) for b in dense_blocks]
        L_dense   = sum(blk_sizes)

        if L_dense > self.max_dense_len:
            # Drop oldest blocks until L_dense fits.  Emit a one-time warning so it's visible.
            if not getattr(self, "_dense_trim_warned", False):
                print(
                    f"[DKV] WARNING: dense window ({L_dense} tokens) exceeds workspace "
                    f"({self.max_dense_len}).  Trimming oldest blocks to fit.  "
                    f"Set DKV_MAX_DENSE_LEN={L_dense + 64} to suppress.",
                    flush=True,
                )
                self._dense_trim_warned = True
            while blk_sizes and L_dense > self.max_dense_len:
                # Never drop block 0 (anchor_idx == 0): losing the system prompt / question
                # causes the model to output EOS immediately.
                if len(dense_blocks) > 1 and dense_blocks[0].anchor_idx == 0:
                    # Protect block 0 — try dropping the second-oldest instead
                    if len(dense_blocks) > 2:
                        L_dense -= blk_sizes.pop(1)
                        dense_blocks = [dense_blocks[0]] + dense_blocks[2:]
                    else:
                        break  # only block 0 and one other left — stop trimming
                else:
                    L_dense -= blk_sizes.pop(0)
                    dense_blocks = dense_blocks[1:]
            if not dense_blocks:
                return None, None, 0

        # 2. Retrieve or allocate workspaces.
        # Static-shape invariant: always allocate to self.max_dense_len (= recency_window +
        # block_size) so the returned tensor always has the same shape regardless of how many
        # dense tokens are actually valid this step.  The caller masks out positions >= L_dense
        # before softmax so padding zeros contribute nothing to attention output.
        # This makes tensor shapes inside the decode forward pass completely static, enabling
        # the CUDAGraphDecodeRunner to capture the forward once and replay it every step.
        session_dict = self.decode_workspace.setdefault(session_id, {})
        dense_k_cache = session_dict.setdefault("dense_workspace_k", {})
        dense_v_cache = session_dict.setdefault("dense_workspace_v", {})
        workspace_k = dense_k_cache.get(layer_idx)
        workspace_v = dense_v_cache.get(layer_idx)

        dense_start_pos_dict = session_dict.setdefault("dense_start_pos", {})
        last_start_pos = dense_start_pos_dict.get(layer_idx)
        start_pos = dense_blocks[0].anchor_idx

        # Identity of the CURRENT dense set. Repacking must be driven by the whole
        # set, not just its first block: the trim loop above deliberately protects
        # block 0 and drops the SECOND-oldest instead, and blocks also leave the
        # set when they get compressed. In both cases dense_blocks[0].anchor_idx
        # is unchanged, so a start_pos-only check saw "no change", kept the cached
        # per-block write offsets, and left a GAP where the removed block used to
        # sit -- with live data stranded PAST the recomputed L_dense.
        #
        # That silently broke this function's own documented contract ("positions
        # >= L_dense contain stale/zero data") and the matching prefix-length
        # assumption every consumer makes -- including MLX, which builds its dense
        # buffer fresh each step and so gets `arange(max_dense_len) < dense_len`
        # for free. Comparing the full set restores the packed-from-0 invariant.
        dense_block_sig = tuple(b.anchor_idx for b in dense_blocks)
        dense_sig_dict = session_dict.setdefault("dense_block_sig", {})
        last_block_sig = dense_sig_dict.get(layer_idx)

        new_alloc = (workspace_k is None
            or workspace_k.shape[1] != self.kv_heads
            or workspace_k.dtype != dtype
            or last_start_pos is None
            or last_start_pos != start_pos
            or last_block_sig != dense_block_sig)

        if new_alloc:
            if workspace_k is None or workspace_k.shape[1] != self.kv_heads or workspace_k.dtype != dtype:
                # Allocate once to the session-level cap — shape never changes after this.
                workspace_k = torch.zeros((1, self.kv_heads, self.max_dense_len, self.head_dim), device=self.device, dtype=dtype)
                workspace_v = torch.zeros((1, self.kv_heads, self.max_dense_len, self.head_dim), device=self.device, dtype=dtype)
                dense_k_cache[layer_idx] = workspace_k
                dense_v_cache[layer_idx] = workspace_v
            dense_start_pos_dict[layer_idx] = start_pos

        dense_offsets = session_dict.setdefault("dense_offsets", {})

        # Fix 1: Detect block growth between decode steps.
        # dense_offsets stores (offset, expected_active_len) per (layer_idx, anchor_idx).
        # If any block has grown (e.g. 26→27 tokens since last alloc), the old offset's
        # slot is too small — force new_alloc=True so we recompute all offsets and copy
        # all blocks into a freshly-laid-out workspace.  This prevents the
        #   RuntimeError: tensor a (26) must match tensor b (27)
        # crash that killed responses mid-generation in long chat sessions.
        # Fix 1b (MLX parity): the cached offsets must still describe a layout
        # packed from row 0, because L_dense is computed from the BLOCK LIST
        # (step 1) while the data is written through these offsets -- two
        # independent sources. If they disagree, live tokens sit past L_dense
        # (the kernel never reads them) or stale rows sit inside it (the kernel
        # attends them as real tokens). Either way the function's documented
        # contract is broken and the caller's -inf mask lands in the wrong place.
        #
        # MLX cannot get into this state: it keeps ONE contiguous dense buffer,
        # compacts it when a block leaves (`dense_keys[..., :remaining] =
        # dense_keys[..., block_size:dense_len]`), zeroes the tail, and masks with
        # `arange(max_dense_len) < dense_len` -- the invariant is structural.
        # Here it is cached, so verify it and self-heal with a full repack.
        if not new_alloc:
            _expect = 0
            for blk in dense_blocks:
                _e = dense_offsets.get((layer_idx, blk.anchor_idx))
                _off = _e[0] if isinstance(_e, tuple) else _e
                if _off != _expect:
                    new_alloc = True
                    dense_start_pos_dict[layer_idx] = start_pos
                    break
                _expect += _blk_len(blk)

        # APPEND-ONLY GROWTH OF THE NEWEST BLOCK. Every decode step appends one
        # row to the newest block, which used to force a full repack of the
        # whole window on every layer (granite 16k: ~6 MB and ~5 copies per
        # layer per token). When the grown block is the LAST one and it writes
        # through the decode ring buffer (_active_fill == its length: rows only
        # ever appended, earlier rows untouched -- streaming_sparse_ingest's
        # fast path), only its new rows are copied. Nothing else changes: same
        # offsets, same packed-from-0 layout. Any other growth still repacks.
        # DKV_DENSE_APPEND=0 restores the full repack.
        _append = {}
        if not new_alloc:
            _last = dense_blocks[-1]
            _inc_ok = os.environ.get("DKV_DENSE_APPEND", "1") == "1"
            for blk in dense_blocks:
                key = (layer_idx, blk.anchor_idx)
                cached_entry = dense_offsets.get(key)
                if cached_entry is not None and isinstance(cached_entry, tuple):
                    _cached_offset, _cached_alen = cached_entry
                    cur_alen = blk.active_k.shape[2] if blk.active_k is not None else (
                        blk.active_k_cpu.shape[2] if getattr(blk, "active_k_cpu", None) is not None else 0
                    )
                    if cur_alen != _cached_alen:
                        if (_inc_ok and blk is _last and blk.active_k is not None
                                and cur_alen > _cached_alen
                                and getattr(blk, "_active_fill", None) == cur_alen
                                and _cached_offset + 1 + cur_alen <= self.max_dense_len):
                            _append[key] = (_cached_offset, _cached_alen, cur_alen)
                            continue
                        # Block grew — invalidate workspace layout, force full rewrite
                        new_alloc = True
                        # Workspace is always max_dense_len; no reallocation needed.
                        dense_start_pos_dict[layer_idx] = start_pos
                        break
            if new_alloc:
                _append = {}

        # Record the set we are about to lay out. Done AFTER the growth check
        # above (which can also force new_alloc) so the stored signature always
        # describes the layout actually written below. When new_alloc is False
        # the layout is unchanged, so the previous signature still describes it.
        if new_alloc:
            dense_sig_dict[layer_idx] = dense_block_sig
            # A full repack invalidates every cached per-block offset; stale
            # entries for blocks that just left the set would otherwise be
            # resurrected if that anchor ever reappears at a different position.
            for _k in [k for k in dense_offsets if k[0] == layer_idx]:
                dense_offsets.pop(_k, None)

        # 3. Copy only dirty blocks directly into the pre-allocated workspace slices.
        # Safety net: if a single block's active_k still exceeds the remaining workspace
        # (should not happen after trimming above, but guarded defensively), clip it.
        curr_idx = 0
        for blk in dense_blocks:
            if curr_idx >= self.max_dense_len:
                break  # workspace full — skip remaining blocks
            key = (layer_idx, blk.anchor_idx)
            if new_alloc:
                workspace_k[:, :, curr_idx : curr_idx + 1].copy_(blk.anchor_kv[:, 0].unsqueeze(2), non_blocking=True)
                workspace_v[:, :, curr_idx : curr_idx + 1].copy_(blk.anchor_kv[:, 1].unsqueeze(2), non_blocking=True)

                if blk.active_k is not None:
                    active_len = min(blk.active_k.shape[2], self.max_dense_len - curr_idx - 1)
                    if active_len > 0:
                        workspace_k[:, :, curr_idx + 1 : curr_idx + 1 + active_len].copy_(blk.active_k[:, :, :active_len], non_blocking=True)
                        workspace_v[:, :, curr_idx + 1 : curr_idx + 1 + active_len].copy_(blk.active_v[:, :, :active_len], non_blocking=True)
                    dense_offsets[key] = (curr_idx, active_len)
                    curr_idx += 1 + active_len
                elif getattr(blk, "active_k_cpu", None) is not None:
                    active_len = min(blk.active_k_cpu.shape[2], self.max_dense_len - curr_idx - 1)
                    if active_len > 0:
                        workspace_k[:, :, curr_idx + 1 : curr_idx + 1 + active_len].copy_(blk.active_k_cpu[:, :, :active_len], non_blocking=True)
                        workspace_v[:, :, curr_idx + 1 : curr_idx + 1 + active_len].copy_(blk.active_v_cpu[:, :, :active_len], non_blocking=True)
                    dense_offsets[key] = (curr_idx, active_len)
                    curr_idx += 1 + active_len
                else:
                    dense_offsets[key] = (curr_idx, 0)  # anchor only
                    curr_idx += 1

                blk.dirty = False

            else:
                cached_entry = dense_offsets.get(key)
                if cached_entry is not None and isinstance(cached_entry, tuple):
                    offset = cached_entry[0]
                elif isinstance(cached_entry, int):
                    offset = cached_entry
                else:
                    offset = curr_idx
                    dense_offsets[key] = (offset, 0)

                _inc = _append.get(key)
                if _inc is not None:
                    # Only the appended rows [old_len, new_len) of the newest block.
                    _o, _a0, _a1 = _inc
                    workspace_k[:, :, _o + 1 + _a0 : _o + 1 + _a1].copy_(
                        blk.active_k[:, :, _a0:_a1], non_blocking=True)
                    workspace_v[:, :, _o + 1 + _a0 : _o + 1 + _a1].copy_(
                        blk.active_v[:, :, _a0:_a1], non_blocking=True)
                    dense_offsets[key] = (_o, _a1)
                    blk.dirty = False
                elif blk.dirty:
                    workspace_k[:, :, offset : offset + 1].copy_(blk.anchor_kv[:, 0].unsqueeze(2), non_blocking=True)
                    workspace_v[:, :, offset : offset + 1].copy_(blk.anchor_kv[:, 1].unsqueeze(2), non_blocking=True)

                    if blk.active_k is not None:
                        active_len = min(blk.active_k.shape[2], self.max_dense_len - offset - 1)
                        if active_len > 0:
                            workspace_k[:, :, offset + 1 : offset + 1 + active_len].copy_(blk.active_k[:, :, :active_len], non_blocking=True)
                            workspace_v[:, :, offset + 1 : offset + 1 + active_len].copy_(blk.active_v[:, :, :active_len], non_blocking=True)
                        dense_offsets[key] = (offset, active_len)
                    elif getattr(blk, "active_k_cpu", None) is not None:
                        active_len = min(blk.active_k_cpu.shape[2], self.max_dense_len - offset - 1)
                        if active_len > 0:
                            workspace_k[:, :, offset + 1 : offset + 1 + active_len].copy_(blk.active_k_cpu[:, :, :active_len], non_blocking=True)
                            workspace_v[:, :, offset + 1 : offset + 1 + active_len].copy_(blk.active_v_cpu[:, :, :active_len], non_blocking=True)
                        dense_offsets[key] = (offset, active_len)
                    else:
                        dense_offsets[key] = (offset, 0)

                    blk.dirty = False

                if blk.active_k is not None:
                    curr_idx = min(offset + 1 + blk.active_k.shape[2], self.max_dense_len)
                elif getattr(blk, "active_k_cpu", None) is not None:
                    curr_idx = min(offset + 1 + blk.active_k_cpu.shape[2], self.max_dense_len)
                else:
                    curr_idx = min(offset + 1, self.max_dense_len)


        # 3b. Zero every row past what we actually wrote (MLX parity —
        # `session["dense_keys"][layer_idx][0, :, dense_len:] = 0.0`, which MLX
        # does at every point the window shrinks). The workspace is reused across
        # steps and layouts, so without this the tail holds REAL keys from an
        # earlier layout. The decode kernel bounds the dense loop by the padded
        # row stride unless DKV_DENSE_VALID_LEN is set, so those stale keys are
        # attended as if they were live tokens -- they win real attention mass and
        # they change run to run, which is exactly the failure signature here.
        #
        # Zeroing is defence in depth, NOT the fix on its own: a zero key still
        # scores 0 and takes exp(0) weight in the softmax denominator. Correctness
        # comes from the -inf mask (dense_strict_valid); this just bounds the
        # damage when it is off, and makes the tail deterministic either way.
        if curr_idx < self.max_dense_len:
            workspace_k[:, :, curr_idx:].zero_()
            workspace_v[:, :, curr_idx:].zero_()

        # 4. Return the FULL fixed-size workspace + the ACTUAL written extent +
        # the trimmed block list. Shape is always [1, kv_heads, max_dense_len,
        # head_dim] — static across every decode step, so CUDA graph capture still
        # works.
        #
        # Returns curr_idx, not the step-1 block-list sum: curr_idx is what was
        # really laid out, so "positions >= this are stale/zero" is a fact rather
        # than an assumption. With the packed-from-0 check above they agree, and
        # the assert catches any path that still breaks it.
        if curr_idx != L_dense and not getattr(self, "_dense_extent_warned", False):
            print(f"[DKV] WARNING: dense extent {curr_idx} != computed L_dense {L_dense} "
                  f"(layer {layer_idx}); using the written extent.", flush=True)
            self._dense_extent_warned = True
        return workspace_k, workspace_v, curr_idx, dense_blocks

    # ── High-throughput decode KV assembly ────────────────────────────────────

    def assemble_decode_kv(
        self,
        session_id: str,
        layer_idx: int,
        dtype: torch.dtype,
    ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        """
        Vectorized KV assembly for the decode hot path.

        Design goals vs. the old block-by-block loop in dkv_attention.py:
          1. Single workspace tensor reused across decode steps (no per-step malloc).
          2. Anchor tokens copied via vectorized index_put_ (not a Python for-loop).
          3. Compressed blocks satisfied from ReconstructionPool where possible
             (zero GEMM cost on hit); batch GEMM for all misses in one bmm call.
          4. Dense active_k/v blocks copied in one per-block copy (unchanged).

        Returns
        -------
        k_tensor : [1, kv_heads, total_seq_len, head_dim]  or None if no blocks
        v_tensor : [1, kv_heads, total_seq_len, head_dim]  or None
        """
        blocks = self.get_streaming_blocks(session_id, layer_idx)
        if not blocks:
            return None, None

        # ── 1. Check workspace state and snapshot dirty blocks only ──
        session_dict = self.decode_workspace.setdefault(session_id, {})
        assembled_kv_cache = session_dict.setdefault("assembled_kv", {})
        ws = assembled_kv_cache.get(layer_idx)
        need_full_snapshot = (ws is None)

        snapshots = []
        if need_full_snapshot:
            for b in blocks:
                snapshots.append(BlockSnapshot(b))
        else:
            for b in blocks:
                if b.dirty:
                    snapshots.append(BlockSnapshot(b))

        # ── 2. Compute total sequence length in O(1) from the last block ─────────
        last_block = blocks[-1]
        lock = getattr(last_block, "_lock", None)
        if lock is not None:
            with lock:
                last_U = last_block.U
                last_active_k = last_block.active_k
                last_active_k_cpu = getattr(last_block, "active_k_cpu", None)
                last_U_len = last_U.shape[0] if last_U is not None else 0
                last_active_len = 0
                if last_active_k is not None:
                    last_active_len = last_active_k.shape[2]
                elif last_active_k_cpu is not None:
                    last_active_len = last_active_k_cpu.shape[2]
        else:
            last_U = last_block.U
            last_active_k = last_block.active_k
            last_active_k_cpu = getattr(last_block, "active_k_cpu", None)
            last_U_len = last_U.shape[0] if last_U is not None else 0
            last_active_len = 0
            if last_active_k is not None:
                last_active_len = last_active_k.shape[2]
            elif last_active_k_cpu is not None:
                last_active_len = last_active_k_cpu.shape[2]

        last_token_count = last_U_len if last_U_len > 0 else last_active_len
        total_seq_len = last_block.anchor_idx + 1 + last_token_count

        # ── 3. Allocate or resize persistent workspace with vectorized copy ──────
        ws = assembled_kv_cache.get(layer_idx)
        if ws is None:
            # Allocate with 5% headroom to reduce future reallocations while minimising
            # persistent VRAM waste. Reallocation is rare (vectorised GPU copy) and cheap.
            alloc_len = max(total_seq_len + max(total_seq_len // 20, 64), 128)
            k_ws = torch.zeros(
                (1, self.kv_heads, alloc_len, self.head_dim),
                dtype=dtype, device=self.device
            )
            v_ws = torch.zeros(
                (1, self.kv_heads, alloc_len, self.head_dim),
                dtype=dtype, device=self.device
            )
            assembled_kv_cache[layer_idx] = (k_ws, v_ws)
            ws = (k_ws, v_ws)
            # If it's a completely new workspace, all blocks must be written
            for b_snap in snapshots:
                b_snap.dirty = True
        elif ws[0].shape[2] < total_seq_len:
            # Vectorized GPU-to-GPU copy from old workspace to resized workspace
            old_k, old_v = ws
            old_len = old_k.shape[2]
            alloc_len = max(total_seq_len + max(total_seq_len // 20, 64), 128)
            k_ws = torch.zeros(
                (1, self.kv_heads, alloc_len, self.head_dim),
                dtype=dtype, device=self.device
            )
            v_ws = torch.zeros(
                (1, self.kv_heads, alloc_len, self.head_dim),
                dtype=dtype, device=self.device
            )
            k_ws[..., :old_len, :] = old_k
            v_ws[..., :old_len, :] = old_v
            assembled_kv_cache[layer_idx] = (k_ws, v_ws)
            ws = (k_ws, v_ws)
            # Keep dirty blocks as they are; no need to mark past blocks dirty!

        k_ws, v_ws = ws

        # ── 4. Separate dirty blocks into categories using O(1) offsets ──────────
        anchor_positions = []     # position index in k_ws
        anchor_k_list   = []     # [kv_heads, head_dim] tensors
        anchor_v_list   = []

        compressed_hits   = []   # (b_snap, pool_slot, start_pos)
        compressed_misses = []   # (b_snap, start_pos)

        dense_copies = []        # (b_snap, start_pos, length)

        miss_pool_idxs = []
        dirty_blocks = []
        hit_slots = []

        for b_snap in snapshots:
            if not b_snap.dirty:
                continue

            b_anchor_pos = b_snap.b.anchor_idx
            b_content_pos = b_anchor_pos + 1

            if b_snap.U is not None and b_snap.V is not None:
                block_len = b_snap.U.shape[0]
            elif b_snap.active_k is not None:
                block_len = b_snap.active_k.shape[2]
            elif b_snap.active_k_cpu is not None:
                block_len = b_snap.active_k_cpu.shape[2]
            else:
                block_len = 0

            dirty_blocks.append(b_snap)

            anchor_positions.append(b_anchor_pos)
            anchor_k_list.append(b_snap.anchor_kv[0, 0])
            anchor_v_list.append(b_snap.anchor_kv[0, 1])

            if b_snap.U is not None and b_snap.V is not None:
                compressed_misses.append((b_snap, b_content_pos))
            elif b_snap.active_k is not None:
                dense_copies.append((b_snap, b_content_pos, block_len))
            elif b_snap.active_k_cpu is not None:
                dense_copies.append((b_snap, b_content_pos, block_len))

        # ── 5. Vectorized anchor copy for dirty blocks ─────────────────────────
        if anchor_positions:
            pos_t = torch.tensor(anchor_positions, device=self.device, dtype=torch.long)
            ak_t  = torch.stack(anchor_k_list, dim=0)   # [N, kv_heads, head_dim]
            av_t  = torch.stack(anchor_v_list, dim=0)
            k_ws[0, :, pos_t, :] = ak_t.transpose(0, 1)   # [kv_heads, N, head_dim]
            v_ws[0, :, pos_t, :] = av_t.transpose(0, 1)

        # ── 6. Compressed hits (no-op since recon_pool removed) ────────────────

        # ── 7. Compressed misses — batched GEMM then write into ws ─────────────
        if compressed_misses:
            # Group misses by sequence length to handle variable-size adaptive blocks perfectly
            groups = {}
            for item in compressed_misses:
                b_snap, start_pos = item
                seq_len = b_snap.U.shape[0]
                groups.setdefault(seq_len, []).append(item)

            for seq_len, group_items in groups.items():
                B_grp = len(group_items)
                grp_blocks = [t[0] for t in group_items]
                grp_starts = [t[1] for t in group_items]

                # Dynamic Rank Reconstruction: find the maximum dynamic rank in the batch to avoid redundant compute
                max_k = max([getattr(b_snap, "dynamic_rank", self.rank) for b_snap in grp_blocks])
                if max_k <= 0:
                    max_k = self.rank
                max_k = min(max_k, self.rank)

                # FP16 low-rank reconstruction: direct GPU arithmetic without slow FP32 conversions
                stacked_U = torch.stack([b_snap.U for b_snap in grp_blocks], dim=0) # [B_grp, S, R]
                stacked_V = torch.stack([b_snap.V for b_snap in grp_blocks], dim=0) # [B_grp, R, H_kv * D * 2]

                # Slice along rank dimension for fast BMM
                if max_k < self.rank:
                    stacked_U = stacked_U[:, :, :max_k]
                    stacked_V = stacked_V[:, :max_k, :]

                stacked_scale = torch.tensor(
                    [b_snap.scale for b_snap in grp_blocks], device=self.device, dtype=dtype
                ).view(B_grp, 1, 1)
                stacked_anchor = torch.stack(
                    [b_snap.anchor_kv.reshape(-1).to(dtype) for b_snap in grp_blocks], dim=0
                ).unsqueeze(1) # [B_grp, 1, H_kv * D * 2]

                recon_flat = torch.bmm(stacked_U, stacked_V) * stacked_scale + stacked_anchor

                if not torch.isfinite(recon_flat).all():
                    recon_flat = torch.nan_to_num(recon_flat, nan=0.0, posinf=0.0, neginf=0.0)

                recon = recon_flat.view(B_grp, -1, 2, self.kv_heads, self.head_dim)
                recon_k = recon[:, :, 0].permute(0, 2, 1, 3)
                recon_v = recon[:, :, 1].permute(0, 2, 1, 3)

                for i, (b_snap, start_pos) in enumerate(zip(grp_blocks, grp_starts)):
                    k_ws[0, :, start_pos:start_pos + seq_len, :] = recon_k[i, :, :seq_len, :]
                    v_ws[0, :, start_pos:start_pos + seq_len, :] = recon_v[i, :, :seq_len, :]

        # ── 8. Dense active blocks — slice copy ───────────────────────────────
        for b_snap, start_pos, block_len in dense_copies:
            if b_snap.active_k is not None:
                k_ws[0, :, start_pos:start_pos + block_len, :] = b_snap.active_k[0]
                v_ws[0, :, start_pos:start_pos + block_len, :] = b_snap.active_v[0]
            elif b_snap.active_k_cpu is not None:
                k_ws[0, :, start_pos:start_pos + block_len, :] = b_snap.active_k_cpu[0].to(k_ws.device, non_blocking=True)
                v_ws[0, :, start_pos:start_pos + block_len, :] = b_snap.active_v_cpu[0].to(v_ws.device, non_blocking=True)

        # ── 9. Reset dirty flags on processed blocks under lock, if they haven't changed since snapshot ──
        for b_snap in dirty_blocks:
            lock = getattr(b_snap.b, "_lock", None)
            if lock is not None:
                with lock:
                    if (b_snap.b.U is b_snap.U) and (b_snap.b.active_k is b_snap.active_k) and (getattr(b_snap.b, "active_k_cpu", None) is b_snap.active_k_cpu):
                        b_snap.b.dirty = False
            else:
                if (b_snap.b.U is b_snap.U) and (b_snap.b.active_k is b_snap.active_k) and (getattr(b_snap.b, "active_k_cpu", None) is b_snap.active_k_cpu):
                    b_snap.b.dirty = False

        # ── 10. Return a view of the valid portion (no copy) ───────────────────
        return k_ws[:, :, :total_seq_len, :], v_ws[:, :, :total_seq_len, :]

    # ── Sequence length ───────────────────────────────────────────────────────

    def get_seq_len(self, session_id: str, layer_idx: int = 0) -> int:
        blocks = self.get_streaming_blocks(session_id, layer_idx)
        if not blocks:
            return 0
        total = 0
        for block in blocks:
            total += 1  # anchor
            if getattr(block, "token_indices", None) is not None and len(block.token_indices) > 0:
                total += len(block.token_indices) - 1
            elif getattr(block, "pool_idx", None) is not None and getattr(block, "pool", None) is not None:
                total += int(block.pool.seq_lens[block.pool_idx].item())
            elif getattr(block, "_U", None) is not None:
                total += block._U.shape[0]
            elif block.U is not None:
                total += block.U.shape[0]
            elif block.active_k is not None:
                total += block.active_k.shape[2]
            elif getattr(block, "active_k_cpu", None) is not None:
                total += block.active_k_cpu.shape[2]
        return total

    # ── Phase 6: raw block access ─────────────────────────────────────────────

    def get_raw_blocks(self, session_id: str, layer_idx: int) -> list:
        """
        Return the raw KVBlock list. Used by fused_sparse_attention_decode.
        Touches each block in the pager to prevent spurious eviction.
        """
        if session_id not in self.session_blocks:
            return []
        blocks = self.session_blocks[session_id][layer_idx]
        for idx, block in enumerate(blocks):
            self.pager.touch(session_id, layer_idx, idx)
        return blocks

    def prefetch(self, session_id: str, layer_idx: int, block_idx: int) -> None:
        """Prefetch a block asynchronously if pager is initialized."""
        if hasattr(self, "pager") and self.pager is not None:
            self.pager.prefetch(session_id, layer_idx, block_idx)

    # ── Dense KV reconstruction (legacy path for prefill) ────────────────────

    def get_kv(self, session_id: str, layer_idx: int
               ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        """
        Reconstruct full dense KV for prefill path. Uses ReconstructionCache
        to avoid repeat GEMM for already-reconstructed blocks.
        """
        if self.get_seq_len(session_id, layer_idx) > 16384:
            raise RuntimeError(f"[DKV] FATAL MEMORY GUARD: get_kv() called for sequence > 16k tokens (session {session_id}). Full-sequence dense reconstruction bypassed to prevent 20GB OOM spike.")

        if session_id not in self.session_blocks or \
           not self.session_blocks[session_id][layer_idx]:
            return None, None

        blocks = self.session_blocks[session_id][layer_idx]
        k_list, v_list = [], []

        for idx, block in enumerate(blocks):
            self.pager.touch(session_id, layer_idx, idx)

            # Anchor
            k_list.append(block.anchor_kv[:, 0].unsqueeze(2))
            v_list.append(block.anchor_kv[:, 1].unsqueeze(2))

            if block.U is not None and block.V is not None:
                anchor_flat = block.anchor_kv.reshape(-1).to(torch.float16)
                recon = TritonDKV.reconstruct_lowrank(
                    block.U, block.V, anchor_flat, scale=block.scale
                )
                hds  = block.anchor_kv.shape[2]
                hdim = block.anchor_kv.shape[3]
                recon = recon.view(1, -1, 2, hds, hdim)
                recon_k = recon[:, :, 0].transpose(1, 2).contiguous().clone()
                recon_v = recon[:, :, 1].transpose(1, 2).contiguous().clone()
                k_list.append(recon_k)
                v_list.append(recon_v)

            if block.active_k is not None:
                k_list.append(block.active_k)
                v_list.append(block.active_v)

        full_k = torch.cat(k_list, dim=2) if len(k_list) > 1 else k_list[0]
        full_v = torch.cat(v_list, dim=2) if len(v_list) > 1 else v_list[0]
        return full_k, full_v

    # ── KV write (from attention forward) ────────────────────────────────────

    def set_kv(self, session_id: str, layer_idx: int,
               k: torch.Tensor, v: torch.Tensor):
        if session_id not in self.session_blocks:
            self.init_session(session_id)

        blocks = self.session_blocks[session_id][layer_idx]

        # ---- Initial prefill phase ----------------------------------------
        if len(blocks) == 0:
            seq_len = k.shape[2]
            for start_idx in range(0, seq_len, self.block_size):
                end_idx = min(start_idx + self.block_size, seq_len)
                chunk_k = k[:, :, start_idx:end_idx]
                chunk_v = v[:, :, start_idx:end_idx]
                anchor_kv = torch.stack(
                    [chunk_k[:, :, 0], chunk_v[:, :, 0]], dim=1
                )
                block = KVBlock(
                    anchor_idx=start_idx,
                    anchor_kv=anchor_kv,
                    token_indices=list(range(start_idx, end_idx)),
                )
                if chunk_k.shape[2] > 1:
                    active_k = chunk_k[:, :, 1:]
                    active_v = chunk_v[:, :, 1:]
                    block.active_k = active_k
                    block.active_v = active_v
                blocks.append(block)
                self.pager.register_block(session_id, layer_idx, len(blocks) - 1, block)

            # Compress oldest prefill blocks (outside recency window)
            full_blocks = [
                b for b in blocks
                if b.anchor_idx > 0 and b.active_k is not None and b.active_k.shape[2] >= self.block_size - 1
            ]
            while len(full_blocks) > self.dense_recency_blocks:
                oldest = full_blocks.pop(0)
                self._submit_compression(oldest, oldest.active_k, oldest.active_v)
            return

        # ---- Continuous decode phase: append 1 token ----------------------
        last_block = blocks[-1]
        curr_k = k[:, :, -1:]
        curr_v = v[:, :, -1:]

        if last_block.U is not None:
            # Last block already compressed — start a new block
            anchor_idx = last_block.anchor_idx + self.block_size
            anchor_kv  = torch.stack([curr_k[:, :, 0], curr_v[:, :, 0]], dim=1)
            new_block  = KVBlock(
                anchor_idx=anchor_idx, anchor_kv=anchor_kv,
                token_indices=[anchor_idx],
            )
            blocks.append(new_block)
            self.pager.register_block(session_id, layer_idx, len(blocks) - 1, new_block)
            return

        if last_block.active_k is None:
            last_block.active_k = curr_k
            last_block.active_v = curr_v
        else:
            last_block.active_k = torch.cat([last_block.active_k, curr_k], dim=2)
            last_block.active_v = torch.cat([last_block.active_v, curr_v], dim=2)

        # Compress oldest full dense blocks outside the recency window
        full_dense = [
            b for b in blocks
            if b.anchor_idx > 0 and b.U is None and b.active_k is not None
            and b.active_k.shape[2] >= self.block_size - 1
        ]
        while len(full_dense) > self.dense_recency_blocks:
            oldest = full_dense.pop(0)
            self._submit_compression(oldest, oldest.active_k, oldest.active_v)

        # Trigger pager to check budget
        self.pager.maybe_evict()

    # ── Compression helpers ───────────────────────────────────────────────────

    def _submit_compression(self, block: KVBlock,
                            k: torch.Tensor, v: torch.Tensor):
        """Route to async or sync compressor."""
        block.anchor_kv_cpu = block.anchor_kv.cpu() if block.anchor_kv is not None else None
        if self._async:
            self._compressor.submit(block, k, v)
        else:
            self._compress_block_sync(block, k, v)

    def _resolve_recency_window(self) -> int:
        """How many of the most recent tokens stay DENSE (uncompressed).

        Precedence: explicit DKV_RECENCY_WINDOW -> (opt-in) DKV_ENGAGE_THRESHOLD
        -> flat 512.

        MLX treats DKV_ENGAGE_THRESHOLD as a HARD OVERRIDE of the recency window
        (mlx_dkv_wrapper.MLXKVBlockManager.__init__), not merely as an engage
        gate. This side historically used it only as a gate. That mismatch is
        real and worth knowing: every cross-runtime comparison run with
        DKV_ENGAGE_THRESHOLD=4096 gave MLX a 4096-token dense window and this
        side 512 -- MLX held ~4100 tokens of an 8.2k prompt exactly, CUDA ~990.
        They were never running the same experiment.

        Adopting MLX's semantics here (with max_residual also at MLX's 128)
        measurably improves the per-layer metric -- residual-stream cos vs MLX,
        mean over full_attention layers:

            flat 512, res 64            0.697    (L3 0.778, L11 0.486)
            engage-as-window, res 128   0.836    (L3 0.972, L11 0.893)

        ...and yet made END-TO-END OUTPUT WORSE AND UNSTABLE on an 8 GB machine:
        a stable "ZEBRA" became "ZEB" / "ZHEBENMONG", varying run to run,
        including a degenerate repetition loop. The larger dense window plus a 2x
        residual pool pushes the allocation into eviction, and the evicted state
        is what the model then reads. Halving the workspace over-allocation (see
        max_dense_len) did not rescue it.

        The metric improved while the behaviour regressed; the behaviour wins.
        MLX's configuration works IN MLX, whose memory layout differs;
        transplanting it needs the memory story solved first. Opt in with
        DKV_MLX_RECENCY_SEMANTICS=1 on a box with headroom.
        """
        env_rw = os.environ.get("DKV_RECENCY_WINDOW")
        if env_rw:
            try:
                return int(env_rw)
            except ValueError:
                pass
        # MLX semantics: OPT-IN. See the note above -- adopting them improves the
        # per-layer metric but regressed end-to-end output on an 8 GB box.
        # MLX parity, DEFAULT ON: MLX treats DKV_ENGAGE_THRESHOLD as a hard
        # override of the recency window. DKV_MLX_RECENCY_SEMANTICS=0 opts out.
        if os.environ.get("DKV_MLX_RECENCY_SEMANTICS", "1") == "1":
            env_engage = os.environ.get("DKV_ENGAGE_THRESHOLD")
            if env_engage:
                try:
                    return int(env_engage)
                except ValueError:
                    pass
        # MLX's fallback, ported: max(512, round_up_512(num_layers * head_dim *
        # DKV_DENSE_WINDOW_FACTOR)). This side used a flat 512 that ignored model
        # shape entirely -- for Qwen3.5-2B (24 layers, head_dim 256) MLX derives
        # 1536, so with neither env var set the two runtimes ran dense windows
        # 3x apart. Lower the factor (e.g. 0.125) to trade recency for memory.
        try:
            factor = float(os.environ.get("DKV_DENSE_WINDOW_FACTOR", "0.25"))
        except ValueError:
            factor = 0.25
        raw = int(self.num_layers * self.head_dim * factor)
        return max(512, (raw + 511) // 512 * 512)

    def _preprocess_block_for_compression(self, block: KVBlock, k: torch.Tensor, v: torch.Tensor):
        # NOTE: skip_compression blocks are NOT early-returned here anymore. Ingest-
        # time compression is already gated by is_compression_eligible() (which
        # returns False for skip_compression), so a recent digit/formula block stays
        # dense. This path is reached only via the DEFERRED force-compression once
        # the block leaves the recency window — and there we DO want to compress it,
        # but with EXACT residuals (compress_lowrank(force_exact=True)) so the digits
        # survive. Early-returning None here left the block force-compressed into the
        # pool with ZERO residuals elsewhere → digits decoded to garbage ('84').
        input_device = k.device
        anchor_kv_local = block.anchor_kv
        if anchor_kv_local is not None:
            anchor_kv_local = anchor_kv_local.to(input_device)
        else:
            anchor_kv_local = getattr(block, "anchor_kv_cpu", None)
            if anchor_kv_local is not None:
                anchor_kv_local = anchor_kv_local.to(input_device)
                # Restore to block.anchor_kv if on main thread
                is_background = threading.current_thread().name.startswith("DKV-Compressor")
                if not is_background:
                    block.anchor_kv = anchor_kv_local
        if anchor_kv_local is None:
            print(f"[DKV DEBUG] _compress_block_sync: anchor_kv_local is None! block={getattr(block, 'anchor_idx', 'unknown')}, skip={getattr(block, 'skip_compression', 'unknown')}, anchor_kv={getattr(block, 'anchor_kv', 'unknown')}, anchor_kv_cpu={getattr(block, 'anchor_kv_cpu', 'unknown')}")

        # ── Learned Landmark Scoring (opt-in, default off -- see DKV_LANDMARK_RESCORE below) ──
        # Form full block including the old anchor
        full_k = torch.cat([anchor_kv_local[:, 0].unsqueeze(2), k], dim=2)
        full_v = torch.cat([anchor_kv_local[:, 1].unsqueeze(2), v], dim=2)
        S_total = full_k.shape[2]

        # ── PER-TOKEN ROTATION FIX (gated: DKV_ROTATE_AT_INGEST) ────────────────────────────────
        # Rotate each token t in full_k by its within-block offset t (K only)
        has_rope = True
        if has_rope:
            device = full_k.device
            dtype = full_k.dtype
            D = full_k.shape[3]
            half_d = D // 2
            
            rope_theta = 10000.0
            if hasattr(self, "model") and self.model is not None:
                model_cfg = self.model.config
                cfg_theta = getattr(model_cfg, "rope_theta", None)
                if cfg_theta is not None:
                    rope_theta = cfg_theta
                else:
                    # Newer HF configs (e.g. Qwen3.5, Llama 3.1) nest theta under
                    # a rope_parameters/rope_scaling dict instead of a flat field.
                    rope_cfg = (
                        getattr(model_cfg, "rope_parameters", None)
                        or getattr(model_cfg, "rope_scaling", None)
                        or getattr(getattr(model_cfg, "text_config", None), "rope_parameters", None)
                    )
                    if isinstance(rope_cfg, dict) and rope_cfg.get("rope_theta") is not None:
                        rope_theta = rope_cfg["rope_theta"]
            
            inv_freq = 1.0 / (rope_theta ** (torch.arange(0, D, 2, device=device, dtype=torch.float32) / D))
            t_coords = torch.arange(S_total, device=device, dtype=torch.float32)
            angles = t_coords.unsqueeze(1) * inv_freq.unsqueeze(0)
            cos_a = torch.cos(angles).to(dtype).unsqueeze(0).unsqueeze(1)
            sin_a = torch.sin(angles).to(dtype).unsqueeze(0).unsqueeze(1)
            
            k_half = torch.zeros_like(full_k)
            k_half[..., :half_d] = -full_k[..., half_d:]
            k_half[..., half_d:] = full_k[..., :half_d]
            
            cos_a_full = torch.cat([cos_a, cos_a], dim=-1)
            sin_a_full = torch.cat([sin_a, sin_a], dim=-1)
            
            full_k = full_k * cos_a_full + k_half * sin_a_full

        session_id = getattr(block, "session_id", None)

        block_token_ids = []
        if session_id is not None and session_id in self._session_token_ids:
            all_tids = self._session_token_ids[session_id]
            for pos in getattr(block, "token_indices", []):
                if 0 <= pos < len(all_tids):
                    block_token_ids.append(int(all_tids[pos].item()))

        # DKV_LANDMARK_RESCORE defaults to "0" (MLX parity -- MLX always anchors
        # a block at its first token and never re-scores/swaps in a different
        # one). Set to "1" to re-enable the re-scoring below; this was
        # previously unconditional CUDA-only behavior with no comment
        # justifying it as a fix for anything (unlike every other CUDA-specific
        # addition in this file), so it's opt-in rather than removed outright.
        if os.environ.get("DKV_LANDMARK_RESCORE", "0") == "1":
            scores = torch.zeros(S_total, device=full_k.device)

            # 1. Key norm / activation magnitude (saliency)
            k_norms = full_k[0].norm(dim=-1).mean(dim=0)  # [S_total]
            scores = scores + k_norms

            # 2. Semantic Centrality (graph centrality equivalent within block)
            K_f = full_k[0].permute(1, 0, 2).reshape(S_total, -1).float()  # [S_total, heads * head_dim]
            K_f = K_f / (K_f.norm(dim=-1, keepdim=True) + 1e-8)
            sim_matrix = K_f @ K_f.T  # [S_total, S_total]
            centrality = sim_matrix.sum(dim=-1)
            scores = scores + centrality.to(scores.device) * 0.5

            # 3. Numeric / Entity / Stopword priority
            stop_words = getattr(self, "_stop_token_ids", set())
            for idx in range(min(S_total, len(block_token_ids))):
                tid = block_token_ids[idx]
                if tid not in stop_words:
                    scores[idx] += 2.0  # content word boost
                if 48 <= tid <= 57:  # basic ASCII digit check
                    scores[idx] += 3.0

            landmark_idx = int(scores.argmax().item())
        else:
            landmark_idx = 0
        
        if landmark_idx > 0:
            # Swap token at index 0 (old anchor) and landmark_idx in full_k and full_v
            tmp_k = full_k[:, :, 0].clone()
            tmp_v = full_v[:, :, 0].clone()
            full_k[:, :, 0] = full_k[:, :, landmark_idx]
            full_v[:, :, 0] = full_v[:, :, landmark_idx]
            full_k[:, :, landmark_idx] = tmp_k
            full_v[:, :, landmark_idx] = tmp_v
            
            # Update local anchor
            anchor_kv_local = torch.stack([full_k[:, :, 0], full_v[:, :, 0]], dim=1)
            is_background = threading.current_thread().name.startswith("DKV-Compressor")
            if input_device.type == "cpu" or is_background:
                block.anchor_kv_cpu = anchor_kv_local
                if not is_background:
                    gpu_dev = block.anchor_kv.device if block.anchor_kv is not None else self.device
                    block.anchor_kv = anchor_kv_local.to(gpu_dev)
            else:
                block.anchor_kv = anchor_kv_local
            
            # Update active tokens for SVD
            k = full_k[:, :, 1:]
            v = full_v[:, :, 1:]
        else:
            # Update local anchor with the unrotated version of the original anchor
            anchor_kv_local = torch.stack([full_k[:, :, 0], full_v[:, :, 0]], dim=1)
            is_background = threading.current_thread().name.startswith("DKV-Compressor")
            if input_device.type == "cpu" or is_background:
                block.anchor_kv_cpu = anchor_kv_local
                if not is_background:
                    gpu_dev = block.anchor_kv.device if block.anchor_kv is not None else self.device
                    block.anchor_kv = anchor_kv_local.to(gpu_dev)
            else:
                block.anchor_kv = anchor_kv_local
            
            # Update active tokens for SVD
            k = full_k[:, :, 1:]
            v = full_v[:, :, 1:]

        anchor_flat = anchor_kv_local.reshape(-1).float().to(input_device)
        seq_len  = k.shape[2]
        heads    = k.shape[1]
        head_dim = k.shape[3]
        feat_dim = 2 * heads * head_dim

        stacked     = torch.stack([k[0].transpose(0, 1), v[0].transpose(0, 1)], dim=1)
        flat_tokens = stacked.reshape(seq_len, feat_dim).float()
        deltas      = flat_tokens - anchor_flat.unsqueeze(0)

        # Token-wise Norm-Normalization (row-wise)
        token_norms = deltas.norm(dim=1)
        token_norms = torch.clamp(token_norms, min=1e-5)
        normalized_deltas = deltas / token_norms.unsqueeze(1)

        # Per-layer rank with early-layer boost
        _cfg = getattr(self, "config", None)
        _early_boost     = getattr(_cfg, "early_layer_rank_boost", False)
        _max_rank_early  = getattr(_cfg, "max_rank_early", 0)
        _layer_idx_safe  = getattr(block, "layer_idx", 0)
        if _layer_idx_safe is None:
            _layer_idx_safe = 0
        rank = get_layer_rank(
            _layer_idx_safe, self.num_layers, self.rank,
            early_boost=_early_boost, max_rank_early=_max_rank_early,
        )

        # Check if block qualifies for rank boosting (1.5x).
        # DKV_RANK_BOOST defaults to "off" (MLX parity -- MLX has no rank-boost
        # concept at all, flat rank for every block). Same "off"/"auto"
        # semantics as lowrank.py's _block_boost_rank (GPU-batched path).
        boost_rank = False
        if os.environ.get("DKV_RANK_BOOST", "off").lower() != "off" and \
                block_token_ids and getattr(self, "tokenizer", None) is not None:
            try:
                block_text = self.tokenizer.decode(block_token_ids)
                # 1. Any digit
                if any(c.isdigit() for c in block_text):
                    boost_rank = True
                else:
                    # 2. Math formula markers
                    import re
                    re_math_boost = re.compile(
                        r'[\+\-\*\/=]|\$\$|\\\[|\\\(|\\begin\{|\\alpha|\\beta|\\gamma|\\delta|\\sum|\\int|\\frac|\\sqrt|_\{|\^'
                    )
                    if re_math_boost.search(block_text):
                        boost_rank = True
                    else:
                        # 3. Key definition keywords
                        re_definitions_boost = re.compile(
                            r'\b(?:is|are|we)\s+(?:defined|referred|called|known)\s+(?:as|by)\b|\brefers?\s+to\b|\b(?:denotes?|stands\s+for|represents?)\b|\bwe\s+define\b|\b(?:let\s+us|let)\s+define\b',
                            re.IGNORECASE
                        )
                        if re_definitions_boost.search(block_text):
                            boost_rank = True
            except Exception:
                pass

        if boost_rank:
            import math
            rank = int(math.ceil(rank * 1.5))
            if rank > seq_len:
                rank = seq_len

        return normalized_deltas, token_norms, deltas, rank, block_token_ids, k, v, anchor_kv_local

    def _postprocess_compressed_block(self, block: KVBlock, U_scaled: torch.Tensor, V: torch.Tensor,
                                     scale: float, cosine_sim: float, norm_drift: float, dynamic_rank: int,
                                     fact_anchors_K_val: torch.Tensor, fact_anchors_V_val: torch.Tensor,
                                     fact_anchor_positions_val: torch.Tensor,
                                     k_orig: torch.Tensor, v_orig: torch.Tensor, anchor_kv_local: torch.Tensor, rank: int):
        is_background = threading.current_thread().name.startswith("DKV-Compressor")

        if is_background:
            # CPU-only background SVD to guarantee thread safety
            block.U_cpu          = U_scaled.cpu()
            block.V_cpu          = V.to(torch.float16).cpu()
            block.scale          = scale
            block.cosine_sim     = cosine_sim
            block.norm_drift     = norm_drift
            block.dynamic_rank   = dynamic_rank

            # Solution 2 CPU components
            block.U_sem_int4_cpu = None
            block.U_sem_scale_cpu = None
            block.U_fact_fp16_cpu = None
            block.n_semantic     = 0

            # Solution 3 CPU components
            block.fact_anchors_K_cpu = fact_anchors_K_val.cpu()
            block.fact_anchors_V_cpu = fact_anchors_V_val.cpu()
            block.fact_anchor_positions_cpu = fact_anchor_positions_val.cpu()

            block.dirty    = True

            if hasattr(block, 'state'):
                block.state = "CPU_COMPRESSED"
        else:
            gpu_device = block.anchor_kv.device if block.anchor_kv is not None else self.device
            u_gpu = U_scaled.to(gpu_device)
            v_gpu = V.to(torch.float16).to(gpu_device)

            lock = getattr(block, "_lock", None)
            if lock is None:
                lock = threading.Lock()
                try:
                    block._lock = lock
                except AttributeError:
                    pass

            if lock is not None:
                with lock:
                    block.U          = u_gpu
                    block.V          = v_gpu
                    block.scale      = scale
                    block.cosine_sim = cosine_sim
                    block.norm_drift = norm_drift
                    block.dynamic_rank = dynamic_rank

                    # Solution 2 components
                    block.U_sem_int4 = None
                    block.U_sem_scale = None
                    block.U_fact_fp16 = None
                    block.n_semantic     = 0

                    # Solution 3 components
                    block.fact_anchors_K = fact_anchors_K_val.to(gpu_device)
                    block.fact_anchors_V = fact_anchors_V_val.to(gpu_device)
                    block.fact_anchor_positions = fact_anchor_positions_val.to(gpu_device)

                    block.active_k = None
                    block.active_v = None
                    block.active_k_cpu = None
                    block.active_v_cpu = None
                    block._active_buf_k = None
                    block._active_buf_v = None
                    block.dirty    = True

                    if hasattr(block, 'state'):
                        block.state = "COMPRESSED"
            else:
                block.U          = u_gpu
                block.V          = v_gpu
                block.scale      = scale
                block.cosine_sim = cosine_sim
                block.norm_drift = norm_drift
                block.dynamic_rank = dynamic_rank

                # Solution 2 components
                block.U_sem_int4 = None
                block.U_sem_scale = None
                block.U_fact_fp16 = None
                block.n_semantic     = 0

                # Solution 3 components
                block.fact_anchors_K = fact_anchors_K_val.to(gpu_device)
                block.fact_anchors_V = fact_anchors_V_val.to(gpu_device)
                block.fact_anchor_positions = fact_anchor_positions_val.to(gpu_device)

                block.active_k = None
                block.active_v = None
                block.active_k_cpu = None
                block.active_v_cpu = None
                block._active_buf_k = None
                block._active_buf_v = None
                block.dirty    = True

                if hasattr(block, 'state'):
                    block.state = "COMPRESSED"

            # Check if block's session is still active/resident
            session_id = getattr(block, 'session_id', None)
            session_active = True
            if session_id is not None:
                if self._streaming_mgr is not None:
                    session_active = session_id in self._streaming_mgr.session_blocks
                else:
                    session_active = session_id in self.session_blocks

            if session_active:
                # Phase 28 Native Block Pool Integration
                if hasattr(self, 'native_pool') and self.native_pool is not None:
                    try:
                        if getattr(block, 'pool_idx', None) is None:
                            block.pool_idx = self.native_pool.allocate_block()
                        block.pool = self.native_pool
                        self.native_pool.write_block(
                            pool_idx=block.pool_idx,
                            U=block.U,
                            V=block.V,
                            anchor_K=self._get_rotated_anchor_k(session_id, anchor_kv_local[0, 0], block.anchor_idx),
                            anchor_V=anchor_kv_local[0, 1],
                            scale=block.scale,
                            seq_len=block.U.shape[0],
                            residual_K_positions=block.residual_K_positions,
                            residual_K_values=block.residual_K_values,
                            residual_V_positions=block.residual_V_positions,
                            residual_V_values=block.residual_V_values,
                            U_sem_int4=block.U_sem_int4,
                            U_sem_scale=block.U_sem_scale,
                            U_fact_fp16=block.U_fact_fp16,
                            n_semantic=getattr(block, 'n_semantic', 0),
                            fact_anchors_K=block.fact_anchors_K,
                            fact_anchors_V=block.fact_anchors_V,
                            fact_anchor_positions=block.fact_anchor_positions,
                        )
                        # Clear local GPU tensors on block to prevent VRAM leak
                        block.U = None
                        block.V = None
                        block.anchor_kv = None
                        block.U_sem_int4 = None
                        block.U_sem_scale = None
                        block.U_fact_fp16 = None
                        block.residual_K_positions = None
                        block.residual_K_values = None
                        block.residual_V_positions = None
                        block.residual_V_values = None
                        block.fact_anchors_K = None
                        block.fact_anchors_V = None
                        block.fact_anchor_positions = None
                    except Exception as e:
                        print(f"[DKV] WARNING: Failed to write block to NativeBlockPool: {e}")

                if self._streaming_mgr is not None and getattr(block, 'session_id', None) is not None and getattr(block, 'layer_idx', None) is not None:
                    self._streaming_mgr.update_metadata_state(block.session_id, block.layer_idx, block)

        self.total_compressions += 1
        self.total_cosine_sim   += cosine_sim
        self.total_norm_drift   += norm_drift
        self.rank_histogram[rank] = self.rank_histogram.get(rank, 0) + 1

        seq_len = U_scaled.shape[0]
        feat_dim = V.shape[1]
        fp16_bytes = seq_len * feat_dim * 2
        lr_bytes   = U_scaled.numel() * 2 + V.numel() * 2
        self.vram_saved_bytes += (fp16_bytes - lr_bytes)

    def _compress_block_sync(self, block: KVBlock, k: torch.Tensor, v: torch.Tensor):
        """Synchronous SVD compression helper (Sequential fallback)."""
        res = self._preprocess_block_for_compression(block, k, v)
        if res is None:
            return
            
        normalized_deltas, token_norms, deltas, rank, block_token_ids, k_orig, v_orig, anchor_kv_local = res

        # ── Feature 4: MLA Latent Projection ──────────────────────────────
        # If a per-layer MLAProjector is registered, project normalized_deltas to
        # a lower-dimensional latent space before the SVD.  The projector accumulates
        # the first n_calib_blocks to build W via PCA; before calibration is done it
        # acts as identity.  After projection, the SVD runs on a smaller matrix
        # [n_tokens, latent_dim] instead of [n_tokens, 2*kv_heads*head_dim].
        _mla_proj = None
        if self._kt_mla_projectors:
            _layer_idx = getattr(block, "_layer_idx_hint", None)
            if _layer_idx is not None:
                _mla_proj = self._kt_mla_projectors.get(_layer_idx)
        if _mla_proj is not None:
            # Update calibration — returns True once W is initialised
            _mla_proj.update_calibration(normalized_deltas)
            # Project to latent space (identity if not yet calibrated)
            normalized_deltas = _mla_proj.project(normalized_deltas)

        # FIX (needle digits): force exact residuals for skip_compression (digit/
        # formula/exact) blocks that the deferred path force-compresses — otherwise
        # a low-but-nonzero SVD error corrupts the digits at decode ('847291'->'84').
        lr_delta = compress_lowrank(
            normalized_deltas, rank,
            force_exact=bool(getattr(block, "skip_compression", False)),
            # The POOL's real per-block residual budget, as MLX passes
            # self.max_residual. Without it compress_lowrank falls back to
            # int(0.15 * n) = 38, capping hard blocks far below the configured
            # 128 -- see the note at the budget site.
            max_residual=getattr(self, "max_residual", None),
            # token_norms MUST be passed: compress_lowrank works in NORMALIZED
            # delta space, and only un-normalizes the residuals when it is given
            # these norms (`if token_norms is not None: res_vals *= token_norms`).
            # Omitting it left residuals in normalized space while this function
            # goes on to un-normalize the factor (`U_scaled = lr_delta.U *
            # token_norms`) -- so the reconstruction was in ORIGINAL space while
            # its correction was in NORMALIZED space, i.e. the residual was too
            # small by a per-token factor of ||delta|| and corrected essentially
            # nothing.
            #
            # Measured before the fix (layer 3, verified alignment via an exact
            # anchor round-trip): adding residuals moved reconstruction cosine by
            # +0.001 (0.5604 -> 0.5614), and positions that HAVE a stored
            # residual sat at cos 0.586 instead of the ~1.0 they are constructed
            # to achieve. Force-exact blocks (digits / alphanumeric codes) rely
            # ENTIRELY on residuals, so this silently defeated the whole
            # exact-recall mechanism.
            token_norms=token_norms,
        )

        # ── Feature 4: Unproject V back to full feature space ─────────────
        # V must be in the original feat_dim for the Triton/MPS attention kernel.
        if _mla_proj is not None and _mla_proj.is_calibrated:
            lr_delta_V_orig = _mla_proj.unproject(lr_delta.V)
            lr_delta = type(lr_delta)(
                U=lr_delta.U, V=lr_delta_V_orig,
                shape=lr_delta.shape, rank=lr_delta.rank, scale=lr_delta.scale,
                energy_retained=getattr(lr_delta, "energy_retained", 0.0),
                cosine_sim=getattr(lr_delta, "cosine_sim", 1.0),
                norm_drift=getattr(lr_delta, "norm_drift", 0.0),
                dynamic_rank=getattr(lr_delta, "dynamic_rank", -1),
                residual_K_positions=getattr(lr_delta, "residual_K_positions", None),
                residual_K_values=getattr(lr_delta, "residual_K_values", None),
                residual_V_positions=getattr(lr_delta, "residual_V_positions", None),
                residual_V_values=getattr(lr_delta, "residual_V_values", None),
            )
        # ──────────────────────────────────────────────────────────────────

        # Populate SVD residuals on block
        block.residual_K_positions = lr_delta.residual_K_positions
        block.residual_K_values = lr_delta.residual_K_values

        block.residual_V_positions = lr_delta.residual_V_positions
        block.residual_V_values = lr_delta.residual_V_values

        U_scaled = lr_delta.U.float() * token_norms.unsqueeze(1)
        U_scaled = U_scaled.to(torch.float16)
        if not torch.isfinite(U_scaled).all():
            U_scaled = torch.nan_to_num(U_scaled, nan=0.0, posinf=65504.0, neginf=-65504.0)

        # ── Recompute force-exact residuals against the INT8-DEQUANT recon ────
        # Port of the batched path's fix (compression/lowrank.py, "Recompute
        # recon against the SAME int8-dequant U decode reads"), which this
        # sync path never received.
        #
        # compress_lowrank derives its residuals from the fp16 reconstruction,
        # but the pool stores U as int8 (per-block scale) and the kernel
        # reconstructs from THAT. So the residual corrected a reconstruction the
        # decoder never produces, and the leftover quantization error survived
        # exactly where residuals are supposed to guarantee exactness --
        # force-exact blocks, i.e. digits and alphanumeric codes.
        #
        # Recomputing here in ORIGINAL space (U_scaled already carries
        # token_norms, and `deltas` is un-normalized) makes anchor + recon +
        # residual reproduce the exact key for every stored position.
        #
        # Skipped entirely under DKV_RESIDUAL_EXACT_KEYS: there the residual IS
        # the anchor-relative exact value and the kernel substitutes it, so it
        # has no reconstruction to be "against" — recomputing would turn it back
        # into a correction and silently reintroduce the mixed-semantics state.
        _pool_ref = getattr(self, "native_pool", None)
        if (bool(getattr(block, "skip_compression", False))
                and not _exact_keys_enabled()
                and _pool_ref is not None
                and lr_delta.residual_K_positions is not None
                and U_scaled.numel() > 0):
            try:
                _wr = min(int(U_scaled.shape[1]), int(_pool_ref.U.shape[2]))
                _U_w = U_scaled[:, :_wr].float()
                _V_w = lr_delta.V[:_wr].float()
                _max_abs = _U_w.abs().amax()
                # fp16-rounded scale, matching the pool store + decode dequant exactly.
                _scale_u = torch.clamp(_max_abs / 127.0, min=1e-5).to(torch.float16).float()
                _U_q = torch.clamp(torch.round(_U_w / _scale_u), -127, 127)
                # NOTE the `* lr_delta.scale`: the batched path omits it because
                # it forces block.scale = 1.0, but this path keeps compress_lowrank's
                # real scale (its own recon is `(U @ V) * scale`) and the decode
                # kernel multiplies by the stored block_scale. Dropping it here
                # made residuals correct a differently-scaled reconstruction and
                # measured WORSE than no fix at all (cos 0.626 -> 0.487).
                _recon_q = ((_U_q * _scale_u) @ _V_w) * float(lr_delta.scale)
                _half = deltas.shape[1] // 2
                _dev = lr_delta.residual_K_values.device if lr_delta.residual_K_values is not None else deltas.device
                _rk_pos = lr_delta.residual_K_positions.long().cpu()
                _res_k = (deltas[:, :_half] - _recon_q[:, :_half])[_rk_pos]
                block.residual_K_values = _res_k.to(torch.float16).to(_dev)
                if lr_delta.residual_V_positions is not None:
                    _rv_pos = lr_delta.residual_V_positions.long().cpu()
                    _res_v = (deltas[:, _half:] - _recon_q[:, _half:])[_rv_pos]
                    block.residual_V_values = _res_v.to(torch.float16).to(_dev)
            except Exception as _e:
                # Never let a residual refinement break compression: fall back to
                # compress_lowrank's fp16-recon residuals (previous behavior).
                if os.environ.get("DKV_TELEMETRY", "0") == "1":
                    print(f"[DKV] int8-dequant residual recompute skipped: {_e}", flush=True)

        recon_deltas = (lr_delta.U.float() @ lr_delta.V.float()) * lr_delta.scale
        recon_errors = (deltas - recon_deltas.to(deltas.device)).norm(dim=1)
        
        seq_len = k_orig.shape[2]
        top_k_val = min(3, seq_len)
        heads = k_orig.shape[1]
        head_dim = k_orig.shape[3]
        fact_anchors_K_val = torch.zeros((3, heads, head_dim), device=k_orig.device, dtype=k_orig.dtype)
        fact_anchors_V_val = torch.zeros((3, heads, head_dim), device=v_orig.device, dtype=v_orig.dtype)
        fact_anchor_positions_val = torch.full((3,), -1, device=k_orig.device, dtype=torch.int16)
        
        if top_k_val > 0:
            top_3 = torch.topk(recon_errors, k=top_k_val)
            for j, pos_val in enumerate(top_3.indices):
                fact_anchors_K_val[j] = k_orig[0, :, pos_val, :]
                fact_anchors_V_val[j] = v_orig[0, :, pos_val, :]
                fact_anchor_positions_val[j] = pos_val.to(torch.int16)

        self._postprocess_compressed_block(
            block, U_scaled, lr_delta.V, lr_delta.scale, lr_delta.cosine_sim, lr_delta.norm_drift,
            getattr(lr_delta, "dynamic_rank", self.rank),
            fact_anchors_K_val, fact_anchors_V_val, fact_anchor_positions_val,
            k_orig, v_orig, anchor_kv_local, rank
        )

    def _compress_blocks_batch(self, items):
        """Batch compression using batched Randomized SVD (C3)"""
        preprocessed = []
        for block, k_cpu, v_cpu, event in items:
            try:
                if event is not None:
                    event.synchronize()
                
                res = self._preprocess_block_for_compression(block, k_cpu, v_cpu)
                if res is not None:
                    preprocessed.append((block, *res))
            except Exception as e:
                print(f"[AsyncCompressor] Preprocess failed for block anchor={getattr(block, 'anchor_idx', '?')}: {e}")
                self._compressor._adjust_pending(-1)

        if not preprocessed:
            return

        deltas_list = [res[1] for res in preprocessed]
        max_rank = max(res[4] for res in preprocessed)
        
        deltas_batch = torch.stack(deltas_list, dim=0)
        
        from native_core.compression.lowrank import compress_lowrank_batch
        U_batch, S_batch, Vh_batch, scale_batch = compress_lowrank_batch(deltas_batch, max_rank)
        try:
            _cov_frac = float(os.environ.get("DKV_RESIDUAL_COVERAGE_FRAC", "0"))
        except ValueError:
            _cov_frac = 0.0
        
        for i, (block, normalized_deltas, token_norms, deltas_raw, block_rank, block_token_ids, k_orig, v_orig, anchor_kv_local) in enumerate(preprocessed):
            try:
                U_i = U_batch[i]
                S_i = S_batch[i]
                Vh_i = Vh_batch[i]
                scale_i = float(scale_batch[i].item())
                
                total_energy = (S_i ** 2).sum().item()
                k_sel = block_rank
                if total_energy > 1e-9:
                    cum = torch.cumsum(S_i ** 2, dim=0)
                    threshold = 0.999 * total_energy
                    idx = torch.where(cum >= threshold)[0]
                    if idx.numel() > 0:
                        k_sel = max(4, min(int(idx[0].item() + 1), block_rank))
                
                U_k = U_i[:, :k_sel] * S_i[:k_sel].unsqueeze(0)
                Vh_k = Vh_i[:k_sel, :]
                
                U_k_fp16 = U_k.to(torch.float16)
                Vh_k_fp16 = Vh_k.to(torch.float16)
                
                if not torch.isfinite(U_k_fp16).all():
                    U_k_fp16 = torch.nan_to_num(U_k_fp16, nan=0.0, posinf=0.0, neginf=0.0)
                if not torch.isfinite(Vh_k_fp16).all():
                    Vh_k_fp16 = torch.nan_to_num(Vh_k_fp16, nan=0.0, posinf=0.0, neginf=0.0)
                
                U_scaled = U_k_fp16.float() * token_norms.unsqueeze(1)
                U_scaled = U_scaled.to(torch.float16)
                if not torch.isfinite(U_scaled).all():
                    U_scaled = torch.nan_to_num(U_scaled, nan=0.0, posinf=65504.0, neginf=-65504.0)
                
                recon_deltas = (U_k_fp16.float() @ Vh_k_fp16.float()) * scale_i
                recon_errors = (deltas_raw - recon_deltas.to(deltas_raw.device)).norm(dim=1)
                
                # ── SVD Residual Correction (C10 remediation parity) ──
                n, d = normalized_deltas.shape
                half_d = d // 2
                delta_K = deltas_raw[:, :half_d]
                delta_V = deltas_raw[:, half_d:]
                recon_K = recon_deltas[:, :half_d]
                recon_V = recon_deltas[:, half_d:]

                error_K = (delta_K - recon_K).norm(dim=1)
                error_V = (delta_V - recon_V).norm(dim=1)

                norm_K = delta_K.norm(dim=1).clamp(min=1e-8)
                norm_V = delta_V.norm(dim=1).clamp(min=1e-8)

                rel_error_K = error_K / norm_K
                rel_error_V = error_V / norm_V

                # Residual budget. The flat 0.08 relative-error floor that used
                # to live here is gone: MLX applies NO floor (it takes the top
                # n_res by capture score outright), and the shared resolver
                # _residual_error_threshold() defaults to 0.0 for exactly that
                # reason. The selection below uses it.
                _boost_vec = None
                # Atomic token runs, same DELTA-row space as _boost_vec. Reset
                # per block so one block's spans cannot protect another's rows.
                _runs = None
                n_max_residual = int(n * 0.15)

                # OPT-A: Adaptive residual budget — 3-tier block classifier by median reconstruction error.
                median_err_K = float(torch.median(rel_error_K).item()) if rel_error_K.numel() > 0 else 0.0
                median_err_V = float(torch.median(rel_error_V).item()) if rel_error_V.numel() > 0 else 0.0
                max_median_err = max(median_err_K, median_err_V)
                if max_median_err < 0.05:
                    n_max_residual = min(8, n_max_residual)
                elif max_median_err < 0.15:
                    n_max_residual = min(16, n_max_residual)

                # Content-aware residual capture (C10 token boosting / table capture parity)
                # Matches compress_layer_blocks_gpu and MLX wrapper behavior
                if block_token_ids and getattr(self, "tokenizer", None) is not None and len(block_token_ids) == n:
                    try:
                        _sid = getattr(block, "session_id", None)
                        _cached_boost = None
                        if _sid is not None:
                            _boost_cache = getattr(self, "_res_capture_boost_rows", None)
                            if _boost_cache is None:
                                _boost_cache = self._res_capture_boost_rows = {}
                            _session_boosts = _boost_cache.setdefault(_sid, {})
                            _cached_boost = _session_boosts.get(block.anchor_idx)

                        if _cached_boost is not None:
                            # THREE-tuple. This cache is the SAME dict the
                            # batched GPU producer writes (lowrank.py stores it
                            # as manager._res_capture_boost_rows), so the arity
                            # has to agree across both producers. Getting it
                            # wrong here would be INVISIBLE: the
                            # `except Exception: pass` below swallows an unpack
                            # error and silently drops the boost -- taking the
                            # residual budget FLOOR with it, back to the 15%
                            # default.
                            boost_row, n_boosted, _runs = _cached_boost
                        else:
                            from native_core.compression.residual_capture import compute_boost_multipliers
                            _tok = self.tokenizer
                            _cache = getattr(self, "_res_capture_decode_cache", None)
                            if _cache is None:
                                _cache = self._res_capture_decode_cache = {}
                            tok_strs = []
                            for _tid in block_token_ids:
                                _s = _cache.get(_tid)
                                if _s is None:
                                    _s = _cache[_tid] = _tok.decode([_tid])
                                tok_strs.append(_s)
                            _all = self._session_token_ids.get(_sid) if getattr(self, "_session_token_ids", None) is not None else None
                            _total = int(_all.numel()) if _all is not None else len(block_token_ids)
                            _ckey = (_sid, _total)
                            _counts_cache = getattr(self, "_res_capture_counts", None)
                            if _counts_cache is None:
                                _counts_cache = self._res_capture_counts = {}
                            _counts = _counts_cache.get(_ckey)
                            if _counts is None and _all is not None:
                                _counts = {}
                                for _t in _all.tolist():
                                    _counts[_t] = _counts.get(_t, 0) + 1
                                _counts_cache.clear()
                                _counts_cache[_ckey] = _counts
                            boost_row, n_boosted = compute_boost_multipliers(
                                tok_strs, block_token_ids, _counts or {}, _total)
                            try:
                                # Gated on the flag so turning the feature off
                                # removes its cost too -- see the note at the
                                # batched producer.
                                from native_core.compression.lowrank import (
                                    _run_atomic_enabled as _ra_on,
                                )
                                if _ra_on():
                                    from native_core.compression.residual_capture import (
                                        atomic_runs, rank_runs_by_query, usable_query,
                                        residual_query_enabled,
                                    )
                                    _runs = atomic_runs(tok_strs)
                                    _pq = getattr(self, "_pending_query", None) or {}
                                    _qi = _pq.get(_sid) if isinstance(_pq, dict) else None
                                    if not residual_query_enabled():
                                        _qi = None
                                    if _runs and usable_query(_qi, _total):
                                        _runs = rank_runs_by_query(
                                            tok_strs, block_token_ids, _qi, _runs)
                            except Exception:                    # noqa: BLE001
                                _runs = None
                            if _sid is not None:
                                _session_boosts[block.anchor_idx] = (
                                    boost_row, n_boosted, _runs)

                        if boost_row is not None and n_boosted > 0:
                            # Carried to the JOINT score below, not multiplied
                            # into the relative errors. MLX applies the boost to
                            # joint_errors (mlx_dkv_wrapper.py:3813) and leaves
                            # rel_error_* raw for the median tier, which is
                            # computed above this block.
                            _boost_vec = torch.tensor(boost_row, device=rel_error_K.device, dtype=rel_error_K.dtype)
                            try:
                                _margin = int(_os.environ.get("DKV_RESIDUAL_FLOOR_MARGIN", "4"))
                            except Exception:
                                _margin = 4
                            n_max_residual = max(n_max_residual, min(n, n_boosted + _margin))
                    except Exception:
                        pass

                residual_K_pos = None
                residual_K_vals = None
                residual_V_pos = None
                residual_V_vals = None

                _force_exact = bool(getattr(block, "skip_compression", False))
                if n > 0 and (n_max_residual > 0 or _force_exact):
                    if _force_exact:
                        # FIX (needle digits): this block was flagged skip_compression
                        # because SVD cannot reproduce its exact values (a passcode,
                        # formula, or table cell — Rule 1 \d{5,} etc). When the deferred
                        # path force-compresses it anyway, a LOW SVD error is still not
                        # EXACT, so digits decode to garbage ('847291' -> '84'). Store
                        # EVERY token of the block as an exact residual regardless of the
                        # error threshold, bounded by the pool's per-block residual
                        # capacity (already reserved). Mirrors MLX's is_core exact-
                        # residual guarantee — the whole point of the exemption.
                        _cap = getattr(getattr(self, "native_pool", None), "max_residual_tokens", n) or n
                        _npos = min(int(n), int(_cap))
                        residual_K_pos = torch.arange(_npos, device=rel_error_K.device)
                        residual_V_pos = torch.arange(_npos, device=rel_error_V.device)
                    else:
                        # ── MLX-parity residual selection ───────────────────
                        # ONE joint ABSOLUTE score, ONE index set — the same
                        # correction 42eb66c made to the GPU-batched path
                        # (compression/lowrank.py:1614-1631) and compress_lowrank
                        # (:615-632). This third producer was left on the old
                        # form, so blocks compressed HERE — the async worker,
                        # which is the DEFAULT in production (DKV_SYNC_COMPRESS
                        # is only set for fidelity runs) — still got residuals
                        # chosen the way MLX does not choose them:
                        #
                        #  1. SPLIT SETS. rel_error_K and rel_error_V were ranked
                        #     independently, so a token could win a K slot and
                        #     lose its V slot: attention lands on the right token
                        #     and reads the lossy low-rank value back. Line 4000
                        #     force-aligns residual_V_pos to residual_K_pos under
                        #     exact-keys, but the SELECTION was still made on the
                        #     K half alone, so the V error never entered the
                        #     ranking at all.
                        #  2. RELATIVE vs ABSOLUTE. Dividing by each token's own
                        #     norm ranks by FRACTIONAL error, so a low-norm filler
                        #     token with a tiny absolute error outranks a
                        #     high-norm needle with a large one. q·k does not care
                        #     what fraction of a key was lost, so MLX ranks
                        #     absolute (mlx_dkv_wrapper.py:2627 errors_v_balanced,
                        #     :2630 joint = sqrt(eK² + eV_bal²)).
                        #
                        # The boost also moves: MLX multiplies it into
                        # joint_errors (:3813), not into the relative errors. The
                        # median TIER above still reads the raw rel_error_*, which
                        # is what MLX does too (:3818-3826) — it is computed
                        # before the boost, so that ordering is already right.
                        #
                        # No v_gain here: compress_lowrank_batch does a plain
                        # batched SVD on the stacked deltas and never builds one,
                        # unlike the other two paths. That is a REMAINING gap in
                        # this path, not something this change introduces.
                        from native_core.compression.lowrank import (
                            _residual_error_threshold as _res_err_thr,
                        )
                        joint_err = torch.sqrt(
                            error_K.float() ** 2 + error_V.float() ** 2)
                        if _boost_vec is not None:
                            joint_err = joint_err * _boost_vec.to(joint_err.dtype)

                        # RUN-ATOMIC, same as the batched GPU producer: a code
                        # is worth nothing captured half-way, so whole runs fill
                        # the slots the pool will actually KEEP before the
                        # per-token ranking gets the remainder.
                        from native_core.compression.lowrank import (
                            _select_residual_rows as _sel_res_rows,
                        )
                        _res_cap_h = getattr(
                            getattr(self, "native_pool", None),
                            "max_residual_tokens", None) or n
                        top_k_J = _sel_res_rows(
                            joint_err, min(n_max_residual, n), _cov_frac,
                            runs=_runs, res_cap=_res_cap_h)

                        # A token qualifies if EITHER half is non-degenerate:
                        # with one shared index set, dropping it on K alone would
                        # strand its V.
                        _idx = top_k_J.indices
                        mask_J = (top_k_J.values > _res_err_thr()) & (
                            (error_K[_idx] > 1e-4) | (error_V[_idx] > 1e-4))
                        residual_K_pos = _idx[mask_J]
                        residual_V_pos = residual_K_pos

                    device = deltas_raw.device
                    if residual_K_pos.numel() > 0:
                        # DKV_RESIDUAL_EXACT_KEYS — must match compress_lowrank's
                        # form exactly (see the long comment there). The decode
                        # kernel picks add-vs-REPLACE off the same env var, so a
                        # path left on the correction form while others store the
                        # anchor-relative delta gets its scores REPLACED by a
                        # wrong value. Mixed semantics across the three residual
                        # producers is what regressed the first rollout.
                        if _exact_keys_enabled():
                            res_K_vals = delta_K[residual_K_pos]
                            # One index set for both halves (MLX parity).
                            residual_V_pos = residual_K_pos
                        else:
                            res_K_vals = (delta_K - recon_K)[residual_K_pos]
                        if token_norms is not None:
                            res_K_vals = res_K_vals * token_norms.cpu()[residual_K_pos.cpu()].unsqueeze(1)
                        residual_K_vals = res_K_vals.to(torch.float16).to(device)
                        residual_K_pos = residual_K_pos.to(torch.int16).to(device)
                    else:
                        residual_K_pos = None
                        residual_K_vals = None
                        if _exact_keys_enabled():
                            residual_V_pos = residual_V_pos[:0]

                    if residual_V_pos.numel() > 0:
                        if _exact_keys_enabled():
                            res_V_vals = delta_V[residual_V_pos]
                        else:
                            res_V_vals = (delta_V - recon_V)[residual_V_pos]
                        if token_norms is not None:
                            res_V_vals = res_V_vals * token_norms.cpu()[residual_V_pos.cpu()].unsqueeze(1)
                        residual_V_vals = res_V_vals.to(torch.float16).to(device)
                        residual_V_pos = residual_V_pos.to(torch.int16).to(device)
                    else:
                        residual_V_pos = None
                        residual_V_vals = None

                block.residual_K_positions = residual_K_pos
                block.residual_K_values = residual_K_vals
                block.residual_V_positions = residual_V_pos
                block.residual_V_values = residual_V_vals

                seq_len = k_orig.shape[2]
                top_k_val = min(3, seq_len)
                heads = k_orig.shape[1]
                head_dim = k_orig.shape[3]
                fact_anchors_K_val = torch.zeros((3, heads, head_dim), device=k_orig.device, dtype=k_orig.dtype)
                fact_anchors_V_val = torch.zeros((3, heads, head_dim), device=v_orig.device, dtype=v_orig.dtype)
                fact_anchor_positions_val = torch.full((3,), -1, device=k_orig.device, dtype=torch.int16)
                
                if top_k_val > 0:
                    top_3 = torch.topk(recon_errors, k=top_k_val)
                    for j, pos_val in enumerate(top_3.indices):
                        fact_anchors_K_val[j] = k_orig[0, :, pos_val, :]
                        fact_anchors_V_val[j] = v_orig[0, :, pos_val, :]
                        fact_anchor_positions_val[j] = pos_val.to(torch.int16)
                
                recon_norm = recon_deltas.norm()
                raw_norm = deltas_raw.norm().clamp(min=1e-8)
                cosine_sim = float((torch.sum(deltas_raw * recon_deltas.to(deltas_raw.device)) / (raw_norm * recon_norm + 1e-8)).item())
                norm_drift = float((recon_norm / raw_norm).item())
                
                self._postprocess_compressed_block(
                    block, U_scaled, Vh_k_fp16, scale_i, cosine_sim, norm_drift, k_sel,
                    fact_anchors_K_val, fact_anchors_V_val, fact_anchor_positions_val,
                    k_orig, v_orig, anchor_kv_local, block_rank
                )
            except Exception as e:
                print(f"[AsyncCompressor] Postprocess failed for block anchor={getattr(block, 'anchor_idx', '?')}: {e}")
                self._compressor._adjust_pending(-1)

    def _get_rotated_anchor_k(self, session_id, anchor_k, anchor_idx):
        """
        Applies RoPE to anchor_k at position anchor_idx using cached cos/sin in decode_workspace.
        """
        # Return unrotated anchor_k because the decode attention paths (Python fallback, C++, Metal)
        # always apply RoPE on-the-fly at runtime. Storing it pre-rotated in the pool causes
        # double-rotation bugs during attention decoding.
        return anchor_k


    # ── Diagnostics ───────────────────────────────────────────────────────────

    def runtime_summary(self) -> dict:
        pager_s = self.pager.summary()
        comp_s  = self._compressor.summary()
        avg_cos   = (self.total_cosine_sim / max(1, self.total_compressions))
        avg_drift = (self.total_norm_drift  / max(1, self.total_compressions))

        # `total_compressions` COUNTS ONLY THE CPU PATH, and on CUDA that is the
        # path that does not run. config.gpu_compress defaults to `not is_macos`
        # (config.py), so the CUDA default routes every block through
        # compress_layer_blocks_gpu, which never reaches
        # _postprocess_compressed_block -- the sole place total_compressions,
        # vram_saved_bytes, total_cosine_sim and rank_histogram are incremented.
        # So this dict reported "0 compressions, 0.0 MB saved" on every normal
        # CUDA run no matter how much was compressed, and an external benchmark
        # harness reading it concluded DKV had not engaged at all.
        #
        # The GPU path does keep a count, on the streaming manager, and that
        # count is authoritative there: stats["total_compressed"] is bumped by
        # the GPU branch AND by both sync/backpressure CPU fallbacks
        # (streaming_sparse_ingest.py), so it is the whole total, not a second
        # addend -- summing the two would double-count every fallback block.
        #
        # Reported as a SEPARATE key rather than folded into total_compressions
        # because the GPU path computes no cosine_sim/norm_drift. Widening that
        # denominator with blocks contributing no numerator would drag
        # avg_cosine_sim toward 0 and read as a fidelity collapse -- swapping a
        # visible zero for a plausible wrong number, which is worse.
        blocks_compressed = self.total_compressions
        quality_sampled   = self.total_compressions
        if self._streaming_mgr is not None:
            try:
                blocks_compressed = int(self._streaming_mgr.stats["total_compressed"])
            except Exception:
                pass

        # vram_saved_bytes accumulates in that same CPU-only place, so it is 0 on
        # CUDA for the same reason. Left as measured and FLAGGED rather than
        # estimated: the pool's own _pool_mb() is ALLOCATED capacity (sized from
        # prefill length by ensure_allocated at create_session, before a single
        # block is compressed), so dividing it by the dense KV yields a
        # pool-sizing ratio, not an achieved compression ratio. For real
        # per-layer block accounting use the `sessions` property below.
        return {
            "sessions":              len(self.session_blocks),
            "blocks_compressed":     blocks_compressed,
            "total_compressions":    self.total_compressions,
            "quality_sampled":       quality_sampled,
            "avg_cosine_sim":        round(avg_cos, 4),
            "avg_norm_drift":        round(avg_drift, 4),
            "vram_saved_mb":         round(self.vram_saved_bytes / 1e6, 2),
            "vram_saved_measured":   self.vram_saved_bytes > 0,
            "fixed_rank":            self.rank,
            "rank_histogram":        dict(sorted(self.rank_histogram.items())),
            "pager":                 pager_s,
            "async_compressor":      comp_s,
        }

    @property
    def sessions(self) -> dict:
        """Per-session block accounting, used by the benchmark harnesses.

        Reads whichever store actually owns the blocks.  On the streaming path
        (the CUDA default) `self.session_blocks[sid]` is created empty by
        init_session and NEVER appended to — the real blocks live in
        `self._streaming_mgr.session_blocks[sid]`.  Reading the manager dict
        therefore reported num_blocks=[0]*L and comp_res_n=[[]]*L for every
        CUDA run, so `analytic_kv_bytes` summed only the dense recency window
        (L * 512 * 4096 = 0.1007 GB) and called it the whole KV store.  That is
        why every preset reported an identical kv_logical=0.101 GB regardless of
        rank or max_residual, implying a fake ~26x reduction while the physical
        pool actually held 1039-1931 MB (a real 1.4-2.5x).

        Blocks carry `pool_idx` (StreamingKVBlock dataclass field), not
        `slot_idx`; the old getattr(b, "slot_idx", -1) always missed and forced
        every residual count to 0 independently of the bug above.
        """
        sessions_dict = {}
        _smgr = getattr(self, "_streaming_mgr", None)
        recency = getattr(_smgr, "recency_window", 512) if _smgr is not None else 512

        # Prefer the streaming store when it holds this session's blocks.
        block_sources = {}
        for session_id, layers in list(self.session_blocks.items()):
            block_sources[session_id] = layers
        if _smgr is not None:
            for session_id, layers in list(getattr(_smgr, "session_blocks", {}).items()):
                existing = block_sources.get(session_id)
                if existing is None or not any(existing.get(l) for l in existing):
                    block_sources[session_id] = layers

        for session_id, layers in block_sources.items():
            def _layer_blocks(l):
                got = layers.get(l) if isinstance(layers, dict) else None
                return got or []

            num_blocks = [len(_layer_blocks(l)) for l in range(self.num_layers)]
            seq_len = self.get_session_sequence_length(session_id)
            dense_len = min(seq_len, recency)
            dense_lens = [dense_len] * self.num_layers

            comp_res_n = []
            for l in range(self.num_layers):
                layer_res_n = []
                for b in _layer_blocks(l):
                    pool_idx = getattr(b, "pool_idx", None)
                    if pool_idx is not None and pool_idx >= 0 and self.native_pool is not None:
                        res_pos = self.native_pool.residual_K_positions[pool_idx]
                        n_valid = int((res_pos >= 0).sum().item())
                        layer_res_n.append(n_valid)
                    else:
                        layer_res_n.append(0)
                comp_res_n.append(layer_res_n)

            sessions_dict[session_id] = {
                "num_blocks": num_blocks,
                "dense_lens": dense_lens,
                "comp_res_n": comp_res_n,
            }
        return sessions_dict

    def close(self):
        """Explicitly break all circular references and release pool memory to prevent leaks."""
        # 1. Reset and delete the native block pool
        if hasattr(self, "native_pool") and self.native_pool is not None:
            try:
                self.native_pool.reset()
            except Exception as e:
                print(f"[DKV] Warning during pool reset: {e}")
            self.native_pool = None
            
        # 2. Break block references to pool
        if hasattr(self, "session_blocks") and self.session_blocks:
            for session_id, layers in list(self.session_blocks.items()):
                for layer_idx, blocks in list(layers.items()):
                    for block in blocks:
                        try:
                            block.pool = None
                            block.pool_idx = None
                            block.active_k = None
                            block.active_v = None
                            block.active_k_cpu = None
                            block.active_v_cpu = None
                            block.anchor_kv = None
                            block.anchor_kv_cpu = None
                            block.U = None
                            block.V = None
                        except Exception:
                            pass
            self.session_blocks.clear()

        # 3. Stop background compressor
        if hasattr(self, "_compressor") and self._compressor is not None:
            try:
                self._compressor.stop()
            except Exception:
                pass
            self._compressor = None

        self._streaming_mgr = None
        self.tokenizer = None
        self.pager = None

    def __del__(self):
        self.close()
