"""
compression/lowrank.py — Phase 3 Stage A

Low-rank delta representation for KV cache compression.
ΔKV ≈ U @ V.T  where U=[n_deltas, rank], V=[rank, feat_dim]

Mac/MPS: when MLX is installed, uses mlx_svd_lowrank() for rSVD on the
Apple Neural Engine / GPU via unified memory — significantly faster than
PyTorch CPU for large blocks.  Falls back to PyTorch rSVD if MLX fails.
"""

import contextlib
import math
import os
import re
from dataclasses import dataclass
from typing import List, Optional, Tuple
import torch




def _h2d(data, dtype, device):
    """A host list/array onto `device` without a host sync: pinned staging and a non-blocking copy (a pageable
    copy waits for the whole stream first). Same values as torch.tensor(data, dtype=dtype, device=device)."""
    t = torch.tensor(data, dtype=dtype)
    if torch.device(device).type != "cuda":
        return t.to(device)
    return t.pin_memory().to(device, non_blocking=True)


def _weights_to_host(aw_all):
    """resid_attn_weights' per-block weights on the host in one transfer: list of fp32 CPU tensors (None where the
    block had none), or False when there is no batched list (the per-block fallback)."""
    if not isinstance(aw_all, (list, tuple)):
        return False
    live = [j for j, a in enumerate(aw_all) if a is not None]
    out = [None] * len(aw_all)
    if live:
        flat = torch.cat([aw_all[j].float().reshape(-1) for j in live]).cpu()
        o = 0
        for j in live:
            n = aw_all[j].numel()
            out[j] = flat[o:o + n].view(aw_all[j].shape)
            o += n
    return out


def _svd_energy_target() -> float:
    """Fraction of spectral energy a block's low-rank form must retain.

    This is what actually decides a block's rank. `rank` is only a CEILING: the
    compressor keeps the smallest k whose singular values carry this fraction of
    the total energy, and 0.999 is reached early enough that raising the ceiling
    changes almost nothing. Measured on Qwen3.5-2B at 16k, asking for rank 32 vs
    128 moved the ACTUAL median dynamic_rank only 24 -> 34, which is why a rank
    sweep looked like "fidelity does not matter" when it was really "the knob was
    not connected to what it appeared to control".

    Raising this raises the real rank, at proportional cost in pool bytes (U is
    [tokens, k]) and reconstruction work.
    """
    try:
        v = float(os.environ.get("DKV_SVD_ENERGY", "0.999"))
    except ValueError:
        return 0.999
    return min(max(v, 0.5), 1.0 - 1e-9)


# A compress call may cover a slice of the batch the sketch was drawn for (the
# prefill boundary splits each batch to bound its transients). Set by
# compress_layer_blocks_gpu(omega_slice=(offset, span)); read by the batched
# draws, which then take rows [offset, offset + N) of the span-row draw -- the
# rows those blocks get when the whole batch compresses at once.
import threading as _threading
_OMEGA_TLS = _threading.local()
_OMEGA_SPAN_CACHE = {}


def _omega_slice():
    return getattr(_OMEGA_TLS, "slice", None)


def _rsvd_omega(*shape, device=None, dtype=torch.float32, batch_slice=None) -> torch.Tensor:
    """Deterministic random projection for the randomized SVD.

    The rSVD sketches B = A @ Omega with a RANDOM Omega. Every call site used a
    bare `torch.randn`, which draws from the global RNG -- so two runs of the same
    build on the same prompt got different projections, hence a different
    truncated U/V, hence a different reconstruction and different output tokens.

    That was THE source of this runtime's nondeterminism at temperature 0.
    Measured signature: across two identical runs the pool's `anchors_K`,
    `anchors_V`, `scales`, `U_scale`, `seq_lens`, slot mapping and dense/compressed
    split were all IDENTICAL, while `U`, `V_K`, `V_V` and the residuals derived
    from them differed -- i.e. exactly the tensors that depend on Omega. Layer 3's
    attention output then differed at cos~0.25 on the FIRST decode step.

    (Sign flips alone would be harmless -- they cancel between U and Vh. The
    damage comes from rank TRUNCATION: with a near-degenerate spectrum, which
    directions land inside the kept rank-r subspace depends on the sketch, so the
    truncated reconstruction genuinely changes.)

    Uses a dedicated generator rather than torch.manual_seed so it never perturbs
    or depends on global RNG state (sampling, dropout, anything else). Generated
    on CPU so the draw is identical regardless of device backend, then moved.
    Set DKV_RSVD_SEED to change it; there is no reason to make it random again.
    """
    try:
        # MLX calls this DKV_SVD_SEED; accept both.
        seed = int(os.environ.get("DKV_RSVD_SEED",
                                  os.environ.get("DKV_SVD_SEED", "0")))
    except ValueError:
        seed = 0
    if batch_slice is not None:
        # The draw the whole batch would have made (span rows), cached on the CPU
        # for the batch's other slices, then this slice's rows.
        off, span = int(batch_slice[0]), int(batch_slice[1])
        key = (seed, span, tuple(shape[1:]), dtype)
        full = _OMEGA_SPAN_CACHE.get(key)
        if full is None:
            g = torch.Generator(device="cpu")
            g.manual_seed(seed)
            full = torch.randn(span, *shape[1:], generator=g, dtype=dtype, device="cpu")
            _OMEGA_SPAN_CACHE.clear()
            _OMEGA_SPAN_CACHE[key] = full
        out = full[off:off + shape[0]].contiguous()
        return out.to(device) if device is not None and str(device) != "cpu" else out
    g = torch.Generator(device="cpu")
    g.manual_seed(seed)
    out = torch.randn(*shape, generator=g, dtype=dtype, device="cpu")
    return out.to(device) if device is not None and str(device) != "cpu" else out


def _residual_error_threshold() -> float:
    """Relative-error floor a token must clear to be given an exact residual.

    MLX applies NO such floor: it takes the top-n_res by capture score outright
    (`top_k_indices = mx.argsort(capture_scores)[-n_res:]`) -- the string "0.08"
    does not appear anywhere in mlx_dkv_wrapper.py.

    This side filtered the top-k afterwards with `values > 0.08`, so a token the
    SVD got only MODERATELY wrong never received a residual -- even when that
    error is enough to flip a digit, which is exactly the failure residuals exist
    to prevent. It also meant a raised max_residual could not actually be spent:
    the budget grew, then the filter threw the extra slots away.

    Default 0.0 = MLX behaviour (spend the whole budget on the worst rows).
    Set DKV_RESIDUAL_ERR_THRESHOLD to restore a floor.
    """
    try:
        return float(os.environ.get("DKV_RESIDUAL_ERR_THRESHOLD", "0.0"))
    except ValueError:
        return 0.0


def _exact_keys_enabled(device=None) -> bool:
    """DKV_RESIDUAL_EXACT_KEYS — MLX-parity residual semantics.

    ON (default on every device):
    residual_{K,V}_values hold the anchor-relative EXACT value, so
    `anchor + residual` is the true K/V, and the decode kernel SUBSTITUTES it — replacing the token's score and removing its lossy twin from
    the block's value accumulation. This is what MLX does (it masks the twin and
    re-attends the exact row) and what dkv_decode.metal does.

    OFF: they hold a CORRECTION to the low-rank reconstruction and the kernel ADDS
    them, leaving the twin in. Approximate; kept as an escape hatch.

    Read via a function, not a module constant, because the tests and the
    per-block compress paths toggle it per-process after import.

    The STORAGE FORMAT has to satisfy every decoder that reads it. All of them
    now substitute (see the list at the return), so CUDA no longer runs a
    lower-fidelity residual algorithm than Metal and MLX on identical inputs.

    Pass the target `device`; an explicit DKV_RESIDUAL_EXACT_KEYS (or MLX's
    DKV_RESIDUAL_EXCLUDE_SVD) overrides the default either way.

    Measured on Qwen3.5-2B / MPS, per-layer attention cos vs dense (8217-token
    needle prompt, reproducible runtime). EVERY full_attention layer improves:

        layer   3      7      11      15     19     23
        off   0.093  0.074  -0.049  0.707  0.878  0.872
        on    0.116  0.782   0.048  0.892  0.910  0.926

    Set DKV_RESIDUAL_EXACT_KEYS=0 to revert to the correction form.
    """
    # MLX gates the same behaviour on DKV_RESIDUAL_EXCLUDE_SVD (default "1").
    # Accept either name so a config written against MLX works here.
    v = os.environ.get("DKV_RESIDUAL_EXACT_KEYS")
    if v is None:
        v = os.environ.get("DKV_RESIDUAL_EXCLUDE_SVD")
    if v is not None:
        return str(v).strip().lower() not in ("0", "off", "false", "no", "")

    # No explicit setting: the storage format MUST match EVERY decoder that reads
    # it back. As of the substitution port below, they all agree.
    #
    # SUBSTITUTES (wants EXACT form) -- every reader:
    #   dkv_decode.metal
    #   mlx_dkv_wrapper           (DKV_RESIDUAL_EXCLUDE_SVD default "1")
    #   triton_fused_decode._fused_sparse_decode_kernel      via EXACT_RESIDUAL
    #   triton_fused_decode._fused_decode_combined_kernel    via EXACT_RESIDUAL
    #   remat_cache._scatter_residuals
    #   triton_fused_decode._prefill_fused_history_attend_compiled  (exact_residual arg)
    #   triton_fused_decode.fused_decode_mps
    #   triton_fused_decode._pytorch_vectorized_sparse_attn_decode
    #
    # The last three used to do a bare `scatter_add_` of the residual onto the
    # low-rank row, so exact-form values landed ON TOP of the twin instead of
    # replacing it -- adding nearly the whole key a second time. That made
    # residuals actively HARMFUL: test_sparse_residual_correctness measured
    # attention error 0.047 WITH residuals against 0.014 without. With
    # substitution ported to all three it is 0.000013 with vs 0.014 without, so
    # residuals now help by ~1000x instead of hurting.
    #
    # CUDA therefore no longer needs a lower-fidelity default than Metal/MLX.
    # Set DKV_RESIDUAL_EXACT_KEYS=0 to fall back to correction form.
    return True

try:
    from native_core.mac_utils import mlx_svd_lowrank as _mlx_svd, mlx_available as _mlx_available, has_cuda as _has_cuda
except ImportError:
    def _mlx_svd(*a, **kw): return None
    def _mlx_available(): return False
    def _has_cuda(): return torch.cuda.is_available()


def pack_int4(x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Pack float32 U_semantic of shape [S, R] into int8 U_sem_packed of shape [S // 2, R].
    S does not need to be even; if odd, we pad with a row of zeros before packing.
    Quantizes values to the range [-8, 7].
    """
    S, R = x.shape
    device = x.device
    
    # Pad to even S if odd
    if S % 2 != 0:
        x_padded = torch.cat([x, torch.zeros((1, R), device=device, dtype=x.dtype)], dim=0)
    else:
        x_padded = x
        
    S_pad = x_padded.shape[0]
    
    # Scale per column: [R]
    max_abs = x_padded.abs().max(dim=0).values
    scale = torch.clamp(max_abs / 7.0, min=1e-5)
    
    # Quantize to [-8, 7]
    q = torch.clamp(torch.round(x_padded / scale.unsqueeze(0)), -8, 7).to(torch.int8)
    
    # Shift to unsigned [0, 15] for safe bitwise operation
    q_shifted = (q + 8).to(torch.uint8 if hasattr(torch, "uint8") else torch.int8)
    
    # Pack consecutive rows
    even = q_shifted[0::2, :]
    odd = q_shifted[1::2, :]
    
    # even is in low 4 bits, odd in high 4 bits
    packed = (even & 0x0F) | ((odd & 0x0F) << 4)
    return packed.to(torch.int8), scale


def unpack_int4(packed: torch.Tensor, scale: torch.Tensor, original_S: int) -> torch.Tensor:
    """
    Unpack int8 U_sem_packed of shape [S // 2, R] to float16 U_semantic of shape [S, R].
    Slices the result back to original_S.
    """
    S_half, R = packed.shape
    device = packed.device
    
    # Cast to uint8 to avoid signed bitwise operation bugs (e.g. sign extension on shift)
    packed_u8 = packed.to(torch.uint8)
    
    # Extract low and high 4 bits
    even = packed_u8 & 0x0F
    odd = (packed_u8 >> 4) & 0x0F
    
    # Subtract the offset of 8 that was added during packing to recover signed range [-8, 7]
    even_signed = even.to(torch.float32) - 8.0
    odd_signed = odd.to(torch.float32) - 8.0
    
    # Interleave
    unpacked = torch.zeros((S_half * 2, R), device=device, dtype=torch.float32)
    unpacked[0::2, :] = even_signed
    unpacked[1::2, :] = odd_signed
    
    # Slice to original_S and scale
    unpacked = unpacked[:original_S, :] * scale.unsqueeze(0)
    return unpacked.to(torch.float16)


@dataclass
class LowRankDelta:
    U: torch.Tensor       # [n_deltas, rank] float16
    V: torch.Tensor       # [rank, feat_dim] float16
    shape: tuple
    rank: int
    scale: float
    energy_retained: float = 0.0
    cosine_sim: float = 1.0
    norm_drift: float = 0.0
    dynamic_rank: int = -1
    residual_K_positions: Optional[torch.Tensor] = None
    residual_K_values:    Optional[torch.Tensor] = None
    residual_V_positions: Optional[torch.Tensor] = None
    residual_V_values:    Optional[torch.Tensor] = None
    U_sem_int4:           Optional[torch.Tensor] = None
    U_sem_scale:          Optional[torch.Tensor] = None
    U_fact_fp16:          Optional[torch.Tensor] = None
    n_semantic:           int = 0

    def nbytes(self) -> int:
        return self.U.numel() * 2 + self.V.numel() * 2

    def nbytes_vs_fp16(self) -> int:
        return self.U.shape[0] * self.V.shape[1] * 2

    def nbytes_vs_int8(self) -> int:
        return self.U.shape[0] * self.V.shape[1] + 4

    def ratio_vs_fp16(self) -> float:
        return self.nbytes_vs_fp16() / (self.nbytes() + 1e-9)

    def ratio_vs_int8(self) -> float:
        return self.nbytes_vs_int8() / (self.nbytes() + 1e-9)

    def estimate_compute_ops(self) -> int:
        """Estimate FLOPs for reconstruction: U @ V.T"""
        n, r = self.U.shape
        _, d = self.V.shape
        return n * r * d * 2

    def estimate_bandwidth_bytes(self) -> int:
        return self.nbytes()


from collections import namedtuple as _namedtuple

_TopKCov = _namedtuple("_TopKCov", ["indices", "values"])


def _topk_with_coverage(rel_err_vec: torch.Tensor, n_budget: int, cov_frac: float):
    """topk with optional stride-stratified coverage bonus (MLX parity:
    DKV_RESIDUAL_COVERAGE_FRAC). Reserves round(cov_frac * n_budget) slots for
    evenly-spaced positions regardless of their individual error, so residual
    capture is never fully zero-sum on error alone — MLX's own docstring for
    this documents the concrete failure mode it fixes (boosting one high-error
    row evicting an adjacent low-error-but-load-bearing row). Single-block
    granularity — shared by compress_lowrank and the GPU-batched compress path.
    """
    if cov_frac <= 0.0 or n_budget <= 0:
        return torch.topk(rel_err_vec, k=min(n_budget, rel_err_vec.shape[0]))
    import numpy as _np
    n_cov = min(n_budget, max(1, int(round(cov_frac * n_budget))))
    n_rank = max(0, n_budget - n_cov)
    T = rel_err_vec.shape[0]
    # Stride-sampled coverage indices (CPU arithmetic only, no GPU sync)
    cov_idx_np = _np.unique(_np.round(_np.linspace(0, T - 1, n_cov)).astype(int))
    cov_idx = torch.from_numpy(cov_idx_np).long().to(rel_err_vec.device)
    # Exclude coverage positions from the error-ranked selection
    errs_for_rank = rel_err_vec.clone()
    errs_for_rank[cov_idx] = -1.0
    if n_rank > 0:
        ranked = torch.topk(errs_for_rank, k=min(n_rank, T))
        valid_rank = ranked.indices[ranked.values > 0.0]
        combined = torch.cat([cov_idx, valid_rank])
    else:
        combined = cov_idx
    combined = torch.unique(combined)
    vals = rel_err_vec[combined]
    order = torch.argsort(vals, descending=True)
    combined = combined[order]
    return _TopKCov(indices=combined, values=vals[order])


def _run_atomic_enabled() -> bool:
    """DKV_RESIDUAL_RUN_ATOMIC — take a token RUN whole, or not at all.

    Read as a function rather than a module constant so a test can toggle it
    per-process, same as _exact_keys_enabled.
    """
    return os.environ.get("DKV_RESIDUAL_RUN_ATOMIC", "1") == "1"


def _greedy_whole_runs(s_np, runs, T, budget):
    """Fill `budget` slots with WHOLE runs, best run first. Host-side only.

    Returns (front_rows, taken_set). A run that does not fit in what is left is
    SKIPPED, not partially taken: `atomic_runs`' docstring records why -- a code
    kept through 'Falcon-9427-' and dropped from there answers
    "Falcon-9427-6137", which is worth exactly as much as answering nothing while
    costing seven of the forty slots.
    """
    # CLAMP THE SPANS TO THE SCORE VECTOR. `runs` is built from the block's
    # decoded token strings and the scores from its delta rows -- two lengths
    # this codebase has already had disagree once (token_indices carries the
    # anchor, active_k does not, so a full block compared 257 against 256 and
    # silently skipped the whole content boost).
    # Spans arrive as (lo, hi) or, when a query was pinned at prefill, as
    # (lo, hi, priority) from residual_capture.rank_runs_by_query.
    # A 3-tuple means residual_capture.rank_runs_by_query actually ran with a
    # usable query. A bare 2-tuple means it did not: no query was pinned, or the
    # one that was matched more than half the block's runs and was dropped as
    # carrying no ranking information.
    _has_priority = any(len(r) > 2 for r in runs)
    spans = [(r[0], min(r[1], T), (r[2] if len(r) > 2 else 0)) for r in runs
             if 0 <= r[0] < T and r[1] > r[0]]
    if not spans or budget <= 0:
        return [], set()
    # A run's claim is as strong as its most distinctive token, not as long as
    # the run: ranking by SUM would let a long bland span outbid a short code.
    #
    # NUMPY, not torch, for the per-run maximum. `float(t[lo:hi].max())` on a CPU
    # TENSOR still pays the PyTorch dispatcher, ~15 us a call -- and this runs
    # once per run per block per layer, which is ~21k calls on an 8k prefill and
    # measured as most of a 314 ms (11.6%) prefill regression. The same slice in
    # numpy is a couple of microseconds.
    # PRIORITY FIRST, then error. Reconstruction error cannot express "does
    # anyone want this", and in a block whose competitors are a paper's title,
    # authors and a URL that is the only question that separates them from the
    # answer. `priority` is 0 for every run unless a query was pinned, so this
    # reduces to the pure error order whenever there is no query to ask.
    ranked = sorted(((prio, float(s_np[lo:hi].max()), lo, hi)
                     for lo, hi, prio in spans),
                    key=lambda t: (t[0], t[1]), reverse=True)
    # DKV_RESIDUAL_RUN_RESERVE — WHICH runs may claim slots all-or-nothing.
    #
    #   query  (default) ONLY runs the pinned query points at; if none is
    #          marked, reserve nothing and leave the whole budget to the
    #          per-token ranking
    #   all    every run, best-scoring first (priority still breaks ties)
    #
    # THE RESERVATION'S COST IS ENTIRELY COMPOSITIONAL, and this is what fixes
    # it. `all` bought needle recall at the price of document synthesis, and
    # nothing AROUND the selection could recover that: on multifact synthesis at
    # 16k, attend-all reads 6.7, DKV_REMAT_CACHE=0 reads 6.7, both together read
    # 6.7, and run-atomic off reads 13.3. Only WHICH forty rows are spent moves
    # it. Reserving whole runs for content nobody asked for is what costs
    # synthesis its scattered rare-prose rows, so scoping the reservation to the
    # query keeps the guarantee exactly where an answer needs it and hands the
    # rest of the budget straight back.
    #
    # It is strictly better on every gate, not a trade (dense control 12/12 at
    # every point, twelve depths):
    #
    #                          all      query
    #     needle 8k natural    12/12    12/12
    #     needle 32k natural   11/12    12/12   <- dense parity
    #     needle 8k tiled      12/12    12/12
    #     needle 32k tiled     12/12    12/12
    #     multifact relational   4/4      4/4
    #     multifact multi-needle 3/3      3/3
    #     multifact synthesis    6.7     13.3   <- 4f's regression, gone
    #     validate_cuda_dkv --long  ALL CHECKS PASSED both
    #
    # The 32k row is the interesting one: `all` left depth 0.58 failing and no
    # other lever reached it, including DKV_TOPK_BLOCKS=32 and a doubled residual
    # budget. Handing the un-asked-for runs' slots back to the error ranking did.
    _mode = os.environ.get("DKV_RESIDUAL_RUN_RESERVE", "query_first").strip().lower()
    if _mode in ("query", "query_first"):
        if _has_priority or _mode == "query":
            # A USABLE QUERY WAS CONSULTED. Scope the reservation to what it
            # points at -- reserving for content nobody asked for is what cost
            # 4f its synthesis rows.
            _marked = [r for r in ranked if r[0]]
            if _marked:
                ranked = _marked
            elif _mode == "query":
                # STRICT. Nothing marked -> reserve nothing, whether that is
                # because the query pointed elsewhere or because no query was
                # pinned at all. This branch MUST be tested before the
                # `not _has_priority` one below: strict mode is the only way
                # into this chain without priority information (the outer gate
                # admits `query_first` only when _has_priority), so ordering
                # them the other way round let `not _has_priority` swallow
                # every unpinned strict-mode call and fall through to
                # reserve-by-error -- i.e. strict `query` silently behaved as
                # `all`, the exact opposite of its contract, and any A/B run
                # against unprioritised runs compared `all` with `all`.
                return [], set()
            elif not _has_priority:
                pass          # NO query at all -> reserve by error, untouched.
            else:
                # NOTHING MARKED IN THIS BLOCK. Two very different situations
                # produce that and they are NOT separable per block:
                #
                #   * the block is filler and the query rightly ignores it;
                #   * the query is right about the block and WRONG about the
                #     words, because the answer is phrased differently from the
                #     question.
                #
                # The relevance signal is lexical, so the second is not exotic.
                # Measured on the 8k natural sweep with the needle reworded to
                # share no content word with the question ('The vault
                # combination is ...' against 'What is the secret passcode?'),
                # reserving nothing for unmarked blocks scores **2/12** against
                # 12/12 when the wording matches. A retrieval feature that only
                # works when the asker guesses the document's vocabulary is not
                # a retrieval feature.
                #
                # DKV_RESIDUAL_RUN_UNMARKED lets an unmarked block reserve its
                # best N runs anyway -- bounded crowd-out, on the reasoning that
                # a buried code is typically its block's worst-reconstructed
                # span, so one run is usually the right one.
                #
                # DEFAULT 0 (reserve nothing), because the measurement does not
                # support paying for it by default. Twelve depths, dense control
                # 12/12, `same` = the question shares 'secret passcode' with the
                # needle sentence, `reworded` = the needle says 'vault
                # combination' instead:
                #
                #                      N=0                  N=1
                #     8k  same        12/12                12/12
                #     8k  reworded     2/12                11/12
                #     32k same        12/12                10/12
                #     32k reworded     2/12                 2/12
                #
                # N=1 buys the 8k reworded column and costs two depths at 32k,
                # and it does NOT rescue 32k reworded -- there the block is lost
                # in ROUTING, which scores the same residual keys, so a
                # reservation cannot reach it. Since 32k reworded is 2/12 either
                # way, N=1's benefit is narrow and its cost is on the headline
                # gate, so the default keeps dense parity at both contexts and
                # the knob is there for callers whose questions do not share
                # vocabulary with their documents at <= 8k.
                try:
                    _n_unmarked = int(os.environ.get(
                        "DKV_RESIDUAL_RUN_UNMARKED", "0"))
                except ValueError:
                    _n_unmarked = 0
                if _n_unmarked <= 0:
                    return [], set()
                ranked = ranked[:_n_unmarked]
        # NO USABLE QUERY -> fall through and reserve by error (4f's behaviour).
        #
        # WITHOUT THIS FALLBACK THE WHOLE FIX HANGS ON THE QUERY PIN, which is
        # best-effort: hf_dkv_wrapper fills `_pending_query` from an explicit
        # query_text, else from _extract_query_token_ids over the chat messages,
        # else not at all, and the whole thing sits under `except: pass`. A
        # caller that does not go through the chat template would silently lose
        # every gain in 4f-4h. Measured by neutering the signal
        # (DKV_RESIDUAL_RUN_QUERY_WINDOW=0) on the 8k natural sweep: **3/12**,
        # straight back to the pre-4f defect.
        #
        # So the degradation is graceful in the case that actually happens: a
        # usable query scopes the reservation and synthesis keeps its rows; no
        # query at all gets 4f's guarantee, which is worse for synthesis but
        # 11/12 for recall rather than 3/12.
        #
        # `query` (strict) keeps the old behaviour for A/B: scope even when there
        # was nothing to scope by.

    # BOUNDED CROWD-OUT when the reservation is by error alone (no query
    # priority). Reserving EVERY run first let a block whose prose carries many
    # short core spans -- each 'AI', '2010s', 'GPU' of a repeated sentence is
    # one -- fill the whole budget with runs before any other row was looked
    # at. Measured on Phi-4-mini at 32k (layer 9, block 0, 128 slots,
    # `benchmarks/diag_store_recon.py`): the two rows the factor rebuilt WORST
    # (key error 46.7 / 46.6, ranks 1 and 2 of 1025) got no slot while rows with
    # error 0.50 did, and at decode those two rows took 66% of a head's
    # attention (exact: 1%).
    #
    # The best run is still always reserved whole (a buried code is typically
    # its block's worst-reconstructed span, and keeping it whole is what took
    # the natural sweep from 3/12 to 11/12); further runs may only take up to
    # DKV_RESIDUAL_RUN_SHARE of the budget (default 0.5, 1 = the old
    # runs-first fill). The rest goes to the per-row error ranking.
    _share_cap = budget
    if not _has_priority:
        try:
            _share = float(os.environ.get("DKV_RESIDUAL_RUN_SHARE", "0.5"))
        except ValueError:
            _share = 0.5
        _share_cap = int(budget * min(max(_share, 0.0), 1.0))

    front, seen, remaining = [], set(), budget
    for _prio, _sc, lo, hi in ranked:
        rows = [r for r in range(lo, hi) if r not in seen]
        if not rows or len(rows) > remaining:
            continue
        if front and len(front) + len(rows) > _share_cap:
            continue
        front.extend(rows)
        seen.update(rows)
        remaining -= len(rows)
        if remaining <= 0:
            break
    return front, seen


def _reorder_runs_first(base, scores, runs, res_cap, scores_cpu=None):
    """Promote whole RUNS to the front of an already-built selection.

    Used only when a coverage quota is in play (DKV_RESIDUAL_COVERAGE_FRAC > 0),
    where the base order is not a plain descending sort and has to come from
    `_topk_with_coverage`. The default path decides everything on the host in
    `_select_residual_rows` instead, because reading `base.indices` back costs a
    device SYNC -- see the note there.
    """
    T = int(scores.shape[0])
    n = int(base.indices.numel())
    eff = max(0, min(n, int(res_cap)))
    if eff <= 0 or not runs:
        return base
    if scores_cpu is not None and int(scores_cpu.shape[0]) != T:
        scores_cpu = None
    s_cpu = scores.detach().float().cpu() if scores_cpu is None else scores_cpu
    front, seen = _greedy_whole_runs(s_cpu.numpy(), runs, T, eff)
    if not front:
        return base
    order = front + [int(i) for i in base.indices.tolist() if int(i) not in seen]
    idx = torch.as_tensor(order[:n], device=scores.device, dtype=torch.long)
    return _TopKCov(indices=idx, values=scores[idx])


def _select_residual_rows(scores, n_budget, cov_frac, runs=None, res_cap=None,
                          scores_cpu=None):
    """Error-ranked residual selection, with whole runs promoted to the front.

    Returns the SAME NUMBER of rows as the plain ranking, in a different ORDER:
    the leading `res_cap` slots -- the ones
    `native_block_pool.write_blocks_batched` actually keeps
    (`res_K_positions[:, :mr]`) -- are filled run-by-run, all-or-nothing, and
    everything else keeps its existing relative order behind them. Nothing is
    added to the budget and nothing is dropped from it.

    A run cut by the block edge needs no special case: it is whole WITHIN this
    block, its other half is whole within the neighbouring block, and neither
    needs to know about the other -- which is what lets a straddled answer
    survive two independent 40-slot budgets.

    NO DEVICE SYNC ON THE DEFAULT PATH. Every earlier form of this read something
    back per block -- `scores.cpu()`, then `base.indices.tolist()`, then a
    boolean mask index (whose output shape is data-dependent, so it synchronises
    too). Any of them drains the stream once per block per layer, ~900 times on
    an 8k prefill, and each drain waits on that block's queued int8-recon matmul
    rather than letting the pipeline run ahead. Measured with
    colab/bench_prefill_paired.py, A/A control first: **15.5-15.9% slower
    prefill**, +420 ms on 8k. The whole selection is therefore decided on the
    host from ONE batched score transfer and uploaded once.
    """
    if not runs or not _run_atomic_enabled():
        return _topk_with_coverage(scores, n_budget, cov_frac)

    T = int(scores.shape[0])
    n = min(int(n_budget), T)
    eff = n if (res_cap is None or int(res_cap) <= 0) else max(0, min(n, int(res_cap)))

    if cov_frac and cov_frac > 0.0:
        # The coverage scaffold makes the base order something other than a
        # descending sort, so it has to be built on device and read back.
        base = _topk_with_coverage(scores, n_budget, cov_frac)
        return _reorder_runs_first(base, scores, runs, eff, scores_cpu)

    import numpy as _np
    if scores_cpu is None:
        s_np = scores.detach().float().cpu().numpy()
    elif isinstance(scores_cpu, _np.ndarray):
        s_np = scores_cpu
    else:
        s_np = scores_cpu.numpy()
    if s_np.shape[0] != T:                   # verify the caller, do not trust it
        s_np = scores.detach().float().cpu().numpy()
    order = _select_residual_order_host(T, n_budget, 0.0, runs, res_cap, s_np)
    if order is None:
        return _topk_with_coverage(scores, n_budget, cov_frac)
    idx = torch.from_numpy(order).to(scores.device, non_blocking=True)
    return _TopKCov(indices=idx, values=scores[idx])


def _select_residual_order_host(T, n_budget, cov_frac, runs, res_cap, scores_cpu):
    """_select_residual_rows' host-decided order, as a numpy int64 array, or None
    where that function decides on the device instead (no runs, coverage on, no
    host scores of the right length, or no whole run fits). Both callers --
    _select_residual_rows and the batched residual pass in
    _compress_layer_blocks_gpu_inner -- go through here, so they cannot drift."""
    if not runs or not _run_atomic_enabled() or (cov_frac and cov_frac > 0.0) or scores_cpu is None:
        return None
    import numpy as _np
    s_np = scores_cpu if isinstance(scores_cpu, _np.ndarray) else scores_cpu.numpy()
    if s_np.shape[0] != T:
        return None
    n = min(int(n_budget), T)
    eff = n if (res_cap is None or int(res_cap) <= 0) else max(0, min(n, int(res_cap)))
    front, seen = _greedy_whole_runs(s_np, runs, T, eff)
    if not front:
        return None
    # Vectorised. The obvious form -- argsort().tolist() then a comprehension
    # filtering on a set -- is a 256-iteration Python loop per block per layer,
    # and at ~900 blocks an 8k prefill that is the difference between 6.6% and
    # 2.5% added prefill time. Same result, no interpreter in the inner loop.
    _front = _np.asarray(front, dtype=_np.int64)
    _order = _np.argsort(-s_np, kind="stable")
    _keep = _np.ones(T, dtype=bool)
    _keep[_front] = False
    return _np.concatenate([_front, _order[_keep[_order]]])[:n]


def _batched_residual_rows(joint, orders, gpu_sel, filt, boosts, aws, error_K_all, error_V_all,
                           delta_K_all, delta_V_all, max_res, heads, head_dim, cov_frac,
                           boost_dtype, device):
    """The per-block residual tail of _compress_layer_blocks_gpu_inner, for a whole batch at once.

    Per block i the per-block form did: score = joint[i] * boost_i * aw_i; take the chosen
    order idx (host run-atomic order, or a device top-k of score); keep idx where
    score[idx] > threshold and either half's error > 1e-4 (store-everything blocks keep all);
    store the first max_res kept rows' positions (int16) and fp16 deltas, padded with -1 / 0.
    Here the same steps run as [N, *] ops. Each is elementwise, a gather, or a scatter to
    distinct slots (multiplying by the 1.0 that stands in for a missing boost or weight is
    exact), so the result is bit-identical. Returns (positions [N, max_res] int16 -- shared by
    K and V --, K values, V values [N, max_res, heads, head_dim] fp16)."""
    import numpy as _np
    N, T = joint.shape
    jf = joint
    if any(b is not None for b in boosts):
        B = _np.ones((N, T), dtype=_np.float32)
        for i, b in enumerate(boosts):
            if b is not None:     # the per-block form's dtype chain: boost_dtype, then fp32
                B[i] = torch.tensor(b, dtype=boost_dtype).float().numpy()
        jf = jf * _h2d(B, torch.float32, device)
    if any(a is not None for a in aws):
        ones = torch.ones(T, device=device, dtype=torch.float32)
        jf = jf * torch.stack([a.to(torch.float32) if a is not None else ones for a in aws])
    orders = list(orders)
    for i, (n_res, runs, res_cap, s_cpu) in gpu_sel.items():
        orders[i] = _select_residual_rows(jf[i], n_res, cov_frac, runs=runs, res_cap=res_cap,
                                          scores_cpu=s_cpu).indices
    lens = [0 if o is None else int(o.shape[0]) for o in orders]
    L = max(lens) if lens else 0
    pos = torch.full((N, max_res + 1), -1, device=device, dtype=torch.long)
    if L > 0:
        idx_h = _np.full((N, L), -1, dtype=_np.int64)
        for i, o in enumerate(orders):
            if lens[i] and not torch.is_tensor(o):
                idx_h[i, :lens[i]] = o
        idx = _h2d(idx_h, torch.long, device)
        for i in gpu_sel:
            if lens[i]:
                idx[i, :lens[i]] = orders[i]
        ic = idx.clamp(min=0)
        keep = (jf.gather(1, ic) > _residual_error_threshold()) & (
            (error_K_all.gather(1, ic) > 1e-4) | (error_V_all.gather(1, ic) > 1e-4))
        if not all(filt):
            keep = keep | ~_h2d(filt, torch.bool, device).view(-1, 1)
        keep = keep & (idx >= 0)
        dest = keep.cumsum(1) - 1                    # slot of each kept row, in selection order
        dest = torch.where(keep & (dest < max_res), dest, max_res)   # the rest: a spare column
        pos.scatter_(1, dest, idx)
    pos = pos[:, :max_res]
    has = (pos >= 0).unsqueeze(-1)
    pc = pos.clamp(min=0).unsqueeze(-1)
    vals = []
    for d in (delta_K_all, delta_V_all):
        g = d.gather(1, pc.expand(-1, -1, d.shape[2]))
        vals.append(torch.where(has, g, 0.0).to(torch.float16).view(N, max_res, heads, head_dim))
    return pos.to(torch.int16), vals[0], vals[1]


def compress_lowrank(
    deltas: torch.Tensor,
    rank: int,
    error_threshold: float = None,   # None -> _residual_error_threshold() (MLX: no floor)
    max_residual_frac: float = 0.15,
    token_norms: Optional[torch.Tensor] = None,
    force_exact: bool = False,
    max_residual: Optional[int] = None,
) -> LowRankDelta:
    """
    Compress [n, feat_dim] float32 delta matrix to rank-r approximation.
    Uses Phase 36 Randomized SVD (rSVD) and Energy-Preserving Dynamic Rank.
    """
    if error_threshold is None:
        error_threshold = _residual_error_threshold()
    assert deltas.dim() == 2
    n, d = deltas.shape
    rank = min(rank, n, d)
    
    device = deltas.device

    if deltas.numel() == 0:
        return LowRankDelta(
            U=torch.zeros(n, rank, dtype=torch.float16, device=device),
            V=torch.zeros(rank, d, dtype=torch.float16, device=device),
            shape=(n, d), rank=rank, scale=1.0, energy_retained=0.0, dynamic_rank=rank
        )

    # Perform all operations on CPU to guarantee zero GPU-CPU telemetry synchronizations (.item())
    deltas_cpu = deltas.cpu() if device.type != "cpu" else deltas

    # ── V-side rebalancing for the joint K|V SVD (MLX parity: DKV_V_SCALE) ──
    # Ported from _compress_layer_blocks_gpu_inner (the only one of CUDA's three
    # compress paths that had this) so the single-block sync path also gets it.
    # When a block's V-delta energy is much smaller than its K-delta energy, the
    # joint SVD under-represents V; scale V up before the SVD only, then divide
    # the gain back out of the V factor afterward (below) so decode reconstructs
    # original-space V with no other changes. Default ON to match MLX/the GPU
    # path; DKV_V_SCALE=0 restores the old unscaled behavior.
    half_d = d // 2
    v_scale_on = os.environ.get("DKV_V_SCALE", "1") != "0"
    v_gain = None
    if v_scale_on:
        eK = (deltas_cpu[:, :half_d].float() ** 2).sum()
        eV = (deltas_cpu[:, half_d:].float() ** 2).sum()
        v_gain = torch.sqrt(eK / eV.clamp(min=1e-12)).clamp(1.0, 10000.0)
        deltas_for_svd = torch.cat([
            deltas_cpu[:, :half_d],
            deltas_cpu[:, half_d:] * v_gain,
        ], dim=1)
    else:
        deltas_for_svd = deltas_cpu

    scale = deltas_for_svd.abs().max().item()
    if scale < 1e-9:
        return LowRankDelta(
            U=torch.zeros(n, rank, dtype=torch.float16, device=device),
            V=torch.zeros(rank, d, dtype=torch.float16, device=device),
            shape=(n, d), rank=rank, scale=1.0, energy_retained=0.0, dynamic_rank=rank
        )

    x = deltas_for_svd / scale
    
    # Sanitize inputs to prevent NaNs/Infs from causing SVD failures
    if not torch.isfinite(x).all():
        x = torch.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)

    # --- Phase 36 Randomized SVD (rSVD) with Graceful Fallback ---
    # On Apple Silicon without CUDA, try MLX-accelerated rSVD first.
    U, S, Vh = None, None, None
    svd_success = False

    if _mlx_available() and not _has_cuda():
        mlx_result = _mlx_svd(x, rank, n_oversamples=5, n_iter=2)
        if mlx_result is not None:
            U, S, Vh = mlx_result
            svd_success = True

    if not svd_success:
        try:
            # Oversampling parameter and power iterations
            n_oversamples = 5
            n_iter = 2
            r_proj = min(rank + n_oversamples, n, d)
            
            # 1. Generate random Gaussian projection matrix
            Omega = _rsvd_omega(d, r_proj, dtype=torch.float32)
            
            # 2. Form sample matrix Y with power iterations for stable subspace capture
            Y = x @ Omega
            for _ in range(n_iter):
                Y = x @ (x.T @ Y)
                
            # 3. Orthogonalize Y to find orthonormal basis Q
            Q, _ = torch.linalg.qr(Y, mode="reduced")
            
            # 4. Project original matrix onto low-rank subspace Q
            B = Q.T @ x

            # 5. Decompose the much smaller matrix B (MLX/GPU-batched-path parity:
            # DKV_COMPRESS_GRAM_SVD). Default ON: eigendecompose the small
            # [r_proj, r_proj] Gram matrix instead of a wide SVD on B -- same
            # reconstruction (sign flips in U_b cancel against Vh), numerically
            # equivalent to the exact SVD (see _compress_layer_blocks_gpu_inner's
            # A/B-validated version of this same trick), just cheaper. Any
            # failure falls through to the exact SVD.
            _gram_ok = False
            if os.environ.get("DKV_COMPRESS_GRAM_SVD", "1") != "0":
                try:
                    G = B @ B.T                                  # [r_proj, r_proj]
                    evals, evecs = torch.linalg.eigh(G)          # ascending
                    evals = evals.flip(-1).clamp(min=0.0)        # descending S^2
                    U_b = evecs.flip(-1)                         # [r_proj, r_proj]
                    S = evals.sqrt()                             # [r_proj] desc
                    Vh = (U_b.T @ B) / S.clamp(min=1e-8).unsqueeze(-1)
                    _gram_ok = True
                except Exception as _ge:
                    print(f"[DKV rSVD] Gram eigh path failed ({_ge}); using exact SVD.")
            if not _gram_ok:
                U_b, S, Vh = torch.linalg.svd(B, full_matrices=False)
            U = Q @ U_b
            svd_success = True
        except Exception:
            # Graceful fallback to standard CPU SVD if randomized step fails
            pass

    if not svd_success:
        try:
            U, S, Vh = torch.linalg.svd(x, full_matrices=False)
        except Exception:
            return LowRankDelta(
                U=torch.zeros(n, rank, dtype=torch.float16, device=device),
                V=torch.zeros(rank, d, dtype=torch.float16, device=device),
                shape=(n, d), rank=rank, scale=scale, energy_retained=0.0, dynamic_rank=rank
            )

    # --- Phase 36 Energy-Preserving Dynamic Rank Selection ---
    total_energy = (S ** 2).sum().item()
    k = rank
    if total_energy > 1e-9:
        cum = torch.cumsum(S ** 2, dim=0)
        threshold = _svd_energy_target() * total_energy
        idx = torch.where(cum >= threshold)[0]
        if idx.numel() > 0:
            k = max(4, min(int(idx[0].item() + 1), rank))

    # Slice SVD outputs to dynamic rank k — NO zero-padding.
    # Storing zeros for unused rank slots (rank-k columns) wastes memory proportional
    # to (rank-k)/rank — typically 50-87% of U/V storage for k=4..16, rank=32.
    # NativeBlockPool.write_block() and the GEMM reconstruction path both handle
    # variable-rank tensors correctly via min(U.shape[1], pool_rank) guards.
    U_k = U[:, :k] * S[:k].unsqueeze(0)  # [n, k]
    Vh_k = Vh[:k, :]                      # [k, d]

    # Convert to FP16
    U_k_fp16 = U_k.to(torch.float16)
    Vh_k_fp16 = Vh_k.to(torch.float16)

    # Sanitize outputs against NaNs/Infs
    if not torch.isfinite(U_k_fp16).all():
        U_k_fp16 = torch.nan_to_num(U_k_fp16, nan=0.0, posinf=0.0, neginf=0.0)
    if not torch.isfinite(Vh_k_fp16).all():
        Vh_k_fp16 = torch.nan_to_num(Vh_k_fp16, nan=0.0, posinf=0.0, neginf=0.0)

    # Undo the V-side rebalancing on the FACTOR (not the deltas): divide the V
    # columns of Vh by the same gain so U @ Vh reconstructs original-space V.
    # Everything downstream (recon, residual, returned V) then operates in
    # original space with no further changes — same as the GPU-batched path.
    if v_gain is not None:
        vg = v_gain.to(Vh_k_fp16.dtype)
        Vh_k_fp16 = torch.cat([Vh_k_fp16[:, :half_d], Vh_k_fp16[:, half_d:] / vg], dim=1)

    # ── Singular Value Stratified Quantization (Solution 2) ──
    s_vals = S[:k]
    max_s = s_vals.max().item() if s_vals.numel() > 0 else 0.0
    s_threshold = max_s * 0.05
    n_semantic = int((s_vals > s_threshold).sum().item())
    n_semantic = max(1, min(n_semantic, k))
    
    U_semantic = U_k_fp16[:, :n_semantic]
    U_factual = U_k_fp16[:, n_semantic:]
    
    U_sem_int4, U_sem_scale = pack_int4(U_semantic)
    U_fact_fp16 = U_factual.clone()

    retained = (S[:k]**2).sum().item() / (total_energy + 1e-12)
    
    # Calculate reconstruction metrics on CPU using actual (unpadded) k-rank matrices
    recon = (U_k_fp16.float() @ Vh_k_fp16.float()) * scale
    
    orig_norm = deltas_cpu.norm().item()
    recon_norm = recon.norm().item()
    norm_drift = abs(orig_norm - recon_norm) / (orig_norm + 1e-12)
    
    # Flatten for cosine similarity
    orig_flat = deltas_cpu.reshape(-1)
    recon_flat = recon.reshape(-1)
    cos_sim = torch.nn.functional.cosine_similarity(orig_flat.unsqueeze(0), recon_flat.unsqueeze(0)).item()

    # Move unpadded U and V to the original device
    U_out = U_k_fp16.to(device)   # [n, k]
    V_out = Vh_k_fp16.to(device)  # [k, d]

    # ── Post-SVD Sparse Residual Storage (Solution 1) ──
    delta_K = deltas_cpu[:, :half_d]
    delta_V = deltas_cpu[:, half_d:]
    recon_K = recon[:, :half_d]
    recon_V = recon[:, half_d:]

    error_K = (delta_K - recon_K).norm(dim=1)
    error_V = (delta_V - recon_V).norm(dim=1)

    norm_K = delta_K.norm(dim=1).clamp(min=1e-8)
    norm_V = delta_V.norm(dim=1).clamp(min=1e-8)

    rel_error_K = error_K / norm_K
    rel_error_V = error_V / norm_V

    # Starting budget. MLX uses the POOL's max_residual directly
    # (`b_res = self.max_residual`, then clamps down for easy blocks); this side
    # started from `int(n * 0.15)` = 38 at n=256, so a HARD block -- numbers,
    # codes, exactly the content residuals exist for -- could never receive more
    # than 38 exact tokens no matter how large max_residual was set.
    #
    # That silently defeated raising max_residual to MLX's 128: only force-exact
    # blocks bypassed this cap, so ordinary factual blocks kept the old ceiling.
    # A CUDA-only invention with no MLX counterpart.
    #
    # When the caller passes the real budget, use it (MLX behaviour). The
    # fraction remains as the fallback for callers that do not, so nothing that
    # relied on the old signature changes silently.
    if max_residual is not None and max_residual > 0:
        n_max_residual = min(int(max_residual), n)
    else:
        n_max_residual = int(n * max_residual_frac)

    # Track F2: Adaptive Residual Budget -- matches MLX's ladder exactly
    # (val < 0.05 -> min(8, b); val < 0.15 -> min(16, b); else full budget).
    median_err_K = torch.median(rel_error_K).item() if rel_error_K.numel() > 0 else 0.0
    median_err_V = torch.median(rel_error_V).item() if rel_error_V.numel() > 0 else 0.0
    max_median_err = max(median_err_K, median_err_V)

    if max_median_err < 0.05:
        # Easy block (prose filler/redundant text): limit to at most 8 residuals
        n_max_residual = min(8, n_max_residual)
    elif max_median_err < 0.15:
        # Medium complexity block: limit to at most 16 residuals
        n_max_residual = min(16, n_max_residual)
    # Otherwise: keep full budget for high-complexity blocks (numbers, factual data, code)

    fact_positions_K = None
    residual_K_vals = None
    fact_positions_V = None
    residual_V_vals = None

    # Residual capacity the caller's pool will actually keep. Selecting past it
    # is not "storing more", it is deciding by position which tokens get dropped.
    _res_cap = int(max_residual) if (max_residual is not None and max_residual > 0) else n

    if n > 0 and (n_max_residual > 0 or force_exact):
        if force_exact and n <= _res_cap:
            # This block was flagged skip_compression because SVD cannot reproduce
            # its exact values (a passcode / formula / table cell — Rule 1 \d{5,}
            # etc), and a LOW SVD error is still not exact ('847291' -> '84').
            # Every token fits the budget, so store them all.
            fact_positions_K = torch.arange(n, device=rel_error_K.device)
            fact_positions_V = torch.arange(n, device=rel_error_V.device)
        else:
            if force_exact:
                # n EXCEEDS the budget. This used to select torch.arange(n) and
                # let the pool keep the leading slice, defended as "keeping the
                # earliest positions, where the exact content sits" -- an
                # assumption about where in the block a code lands, false for
                # anything past offset max_residual. MLX never selects by
                # position; it ranks boosted joint error and takes the top
                # max_residual (mlx_dkv_wrapper.py:2852). Same fix as the batched
                # GPU path above; see the long note there.
                n_max_residual = _res_cap
            # Residual coverage quota (MLX parity: DKV_RESIDUAL_COVERAGE_FRAC) —
            # ported from the GPU-batched compress path so the single-block sync
            # path also reserves evenly-spaced coverage slots instead of pure
            # error-ranked selection. Default 0 (off) preserves prior behavior.
            try:
                cov_frac = float(os.environ.get("DKV_RESIDUAL_COVERAGE_FRAC", "0"))
            except ValueError:
                cov_frac = 0.0
            # ── MLX-parity residual selection ────────────────────────────────
            # This path still ranked rel_error_K and rel_error_V SEPARATELY and
            # kept two different index sets:
            #
            #     top_k_K = _topk_with_coverage(rel_error_K, ...)
            #     top_k_V = _topk_with_coverage(rel_error_V, ...)
            #     fact_positions_K = top_k_K.indices[mask_K]
            #     fact_positions_V = top_k_V.indices[mask_V]
            #
            # which is exactly the form 42eb66c removed from the batched GPU
            # path, left behind here. Two independent defects:
            #
            #  1. SPLIT SETS. A token can be selected for K and not for V. Its
            #     score is then made exact while its VALUE stays the lossy
            #     low-rank reconstruction, so attention locates the token
            #     correctly and reads the wrong content back. That is the
            #     ZEBRA-447 / partial-code signature, and it is a V-side failure
            #     that no amount of K-side work can reach.
            #
            #  2. RELATIVE vs ABSOLUTE. Dividing by each token's own norm ranks
            #     by FRACTIONAL error, so a low-norm token with a small absolute
            #     error outranks a high-norm needle with a large one. Attention
            #     error is absolute -- q.k does not care what fraction of the key
            #     was lost -- so MLX ranks absolute (mlx_dkv_wrapper.py:2547,
            #     errors_v_balanced = errors_v * v_gain; joint = sqrt(eK^2+eV^2)).
            #
            # rel_error_* stays as it is above: MLX uses it for the median tier
            # (:3822) and the budget ladder here mirrors that, unchanged.
            _err_V_bal = error_V if v_gain is None else error_V * v_gain
            joint_err = torch.sqrt(error_K.float() ** 2 + _err_V_bal.float() ** 2)
            top_k_J = _topk_with_coverage(joint_err, min(n_max_residual, n), cov_frac)

            # NOTE error_threshold is now compared against an ABSOLUTE joint
            # score rather than a relative one. That is the same change the
            # batched path made (:1600 compares _residual_error_threshold()
            # against joint_err), so both paths agree, and the default is 0.0 --
            # MLX applies no floor at all -- so nothing is filtered unless
            # DKV_RESIDUAL_ERR_THRESHOLD is set deliberately.
            #
            # A token qualifies if EITHER half is non-degenerate; with one shared
            # index set, dropping it on K alone would strand its V.
            _idx = top_k_J.indices
            mask_J = (top_k_J.values > error_threshold) & (
                (error_K[_idx] > 1e-4) | (error_V[_idx] > 1e-4))
            fact_positions_K = _idx[mask_J]
            fact_positions_V = fact_positions_K
        
        if fact_positions_K.numel() > 0:
            # DKV_RESIDUAL_EXACT_KEYS (MLX parity) — store the residual K as the
            # FULL anchor-relative delta (exact_K - anchor_K) instead of the
            # correction-to-the-reconstruction (delta_K - recon_K).
            #
            # Why: the decode kernels rotate a compressed block's base score at
            # the block's ANCHOR position (that anchor-rotation is exactly what
            # makes Project-Then-Attend cheap -- rank ops per token instead of
            # rebuilding D-dim keys). A residual stored as a correction can only
            # be ADDED on top of that anchor-rotated base, so the token's score
            # keeps an irreducible RoPE phase error that grows with its distance
            # from the anchor -- which corrupts precisely the position-sensitive
            # digit/code tokens residuals exist to preserve verbatim.
            #
            # MLX (the reference implementation, which recalls these codes
            # correctly) never forms that hybrid: it masks the lossy SVD twin of
            # a residual position out of the compressed pool entirely and
            # attends the EXACT row as a real token at its true position. DKV
            # already does the same thing for `fact` anchors (they store
            # k_orig[pos] and the kernel REPLACES the score) -- but facts are
            # capped at 3 slots/block while residuals cover up to max_residual.
            #
            # Storing (exact - anchor) lets the kernel reconstruct the exact key
            # as anchor + residual and REPLACE the score, rotating both terms at
            # the token's true position. Exact, and cheap: two D-dim dots, no
            # D*rank reconstruction, and identical tensor shapes/memory.
            #
            # Default OFF: this changes the stored residual SEMANTICS, so every
            # decode path that consumes residual_K_values must agree.
            #
            # MUST be the same gate as the V half below. This line used to read
            # the environment directly with a default of "0" while the V half
            # called _exact_keys_enabled() (default ON), so K was written in
            # CORRECTION form and V in EXACT form in the same block -- while the
            # Metal kernel, which reads its own flag, substituted both. That is
            # precisely the mixed-semantics state the batch path's comment warns
            # is "strictly worse than not enabling the mode at all".
            _exact_keys = _exact_keys_enabled(device)
            if _exact_keys:
                res_K_vals = delta_K[fact_positions_K]
            else:
                res_K_vals = (delta_K - recon_K)[fact_positions_K]
            if token_norms is not None:
                res_K_vals = res_K_vals * token_norms.cpu()[fact_positions_K.cpu()].unsqueeze(1)
            residual_K_vals = res_K_vals.to(torch.float16).to(device)
            if _exact_keys:
                # MLX uses ONE index set for both halves (`res_k_active` and
                # `res_v_active` are both `take(..., top_k_indices + 1)`), and
                # exact-keys mode REQUIRES that: the kernel removes a residual
                # token's lossy twin from the block's V accumulation keyed on the
                # V positions, and replaces its score keyed on the K positions.
                # If the two sets disagree, a token can lose its approximate V
                # without gaining an exact one (or keep both and double-count).
                fact_positions_V = fact_positions_K
            fact_positions_K = fact_positions_K.to(torch.int16).to(device)
        else:
            fact_positions_K = None
            residual_K_vals = None
            if _exact_keys_enabled(device):
                fact_positions_V = fact_positions_V[:0]

        if fact_positions_V.numel() > 0:
            # Exact-keys mode stores the anchor-relative EXACT value (anchor + res
            # == the true V), mirroring the K half, so the kernel can substitute
            # it for the token's low-rank estimate rather than nudge it.
            if _exact_keys_enabled(device):
                res_V_vals = delta_V[fact_positions_V]
            else:
                res_V_vals = (delta_V - recon_V)[fact_positions_V]
            if token_norms is not None:
                res_V_vals = res_V_vals * token_norms.cpu()[fact_positions_V.cpu()].unsqueeze(1)
            residual_V_vals = res_V_vals.to(torch.float16).to(device)
            fact_positions_V = fact_positions_V.to(torch.int16).to(device)
        else:
            fact_positions_V = None
            residual_V_vals = None

    return LowRankDelta(U=U_out, V=V_out, shape=(n, d),
                        rank=rank, scale=scale, energy_retained=float(retained),
                        cosine_sim=cos_sim, norm_drift=norm_drift, dynamic_rank=k,
                        residual_K_positions=fact_positions_K,
                        residual_K_values=residual_K_vals,
                        residual_V_positions=fact_positions_V,
                        residual_V_values=residual_V_vals,
                        U_sem_int4=U_sem_int4.to(device) if U_sem_int4 is not None else None,
                        U_sem_scale=U_sem_scale.to(device) if U_sem_scale is not None else None,
                        U_fact_fp16=U_fact_fp16.to(device) if U_fact_fp16 is not None else None,
                        n_semantic=n_semantic)


def decompress_lowrank(lr: LowRankDelta,
                       dtype: torch.dtype = torch.float16) -> torch.Tensor:
    """Reconstruct [n_deltas, feat_dim] from LowRankDelta."""
    return (lr.U.float() @ lr.V.float() * lr.scale).to(dtype)


def compress_kv_sequence_lowrank(
    kv: torch.Tensor,          # [seq_len, 2, heads, dim]
    anchor_positions: List[int],
    rank: int,
) -> Tuple[dict, dict]:
    """
    Compress all delta blocks in a KV sequence.

    Returns
    -------
    blocks      : dict[anchor_idx -> (LowRankDelta, [token_indices])]
    kv_anchors  : dict[anchor_idx -> Tensor[2, heads, dim]]
    """
    seq_len, _, heads, dim = kv.shape
    feat_dim    = 2 * heads * dim
    anchor_set  = set(anchor_positions)
    sorted_anc  = sorted(anchor_positions)
    blocks      = {}
    kv_anchors  = {ai: kv[ai].clone() for ai in anchor_set if ai < seq_len}

    for i, anchor_idx in enumerate(sorted_anc):
        next_anchor = sorted_anc[i + 1] if i + 1 < len(sorted_anc) else seq_len
        anchor_kv   = kv[anchor_idx].float()
        rows, toks  = [], []

        for t in range(anchor_idx + 1, next_anchor):
            if t in anchor_set:
                break
            rows.append((kv[t].float() - anchor_kv).reshape(-1))
            toks.append(t)

        if rows:
            lr = compress_lowrank(torch.stack(rows), rank)
            blocks[anchor_idx] = (lr, toks)
        else:
            blocks[anchor_idx] = None

    return blocks, kv_anchors


def decompress_kv_sequence_lowrank(
    blocks: dict,
    kv_anchors: dict,
    kv_shape: tuple,
    dtype: torch.dtype = torch.float16,
) -> torch.Tensor:
    """Reconstruct full KV sequence from low-rank blocks."""
    seq_len, _, heads, dim = kv_shape
    out = torch.zeros(seq_len, 2, heads, dim, dtype=dtype)

    for ai, kv_a in kv_anchors.items():
        if ai < seq_len:
            out[ai] = kv_a.to(dtype)

    for anchor_idx, block_data in blocks.items():
        if block_data is None:
            continue
        lr, toks = block_data
        anchor_kv   = kv_anchors[anchor_idx].float()
        recon_matrix = decompress_lowrank(lr, dtype=torch.float32)  # [n, feat_dim]
        for local_i, tok in enumerate(toks):
            if tok < seq_len:
                delta = recon_matrix[local_i].reshape(2, heads, dim)
                out[tok] = (anchor_kv + delta).to(dtype)

    return out


def estimate_memory(seq_len: int, heads: int, dim: int,
                    rank: int, interval: int = 64) -> dict:
    """Compare memory for FP16 / INT8-DKV / LowRank-DKV."""
    feat   = 2 * heads * dim
    n_anc  = max(1, seq_len // interval)
    n_del  = seq_len - n_anc

    fp16   = seq_len * feat * 2
    int8   = n_anc * feat * 2 + n_del * feat + n_anc * 4
    lr     = n_anc * feat * 2 + n_del * rank * 2 + n_anc * rank * feat * 4

    return {
        "fp16_bytes":    fp16,
        "int8_bytes":    int8,
        "lowrank_bytes": lr,
        "ratio_fp16":    round(fp16 / (lr + 1e-9), 3),
        "ratio_int8":    round(int8 / (lr + 1e-9), 3),
        "rank": rank, "seq_len": seq_len,
        "recon_flops_per_token": rank * feat * 2,
        "recon_bandwidth_per_token": rank * 2 + (rank * feat * 4) / (seq_len/interval)
    }


_RE_MATH_BOOST = re.compile(
    r'[\+\-\*\/=]|\$\$|\\\[|\\\(|\\begin\{|\\alpha|\\beta|\\gamma|\\delta|\\sum|\\int|\\frac|\\sqrt|_\{|\^'
)
_RE_DEFINITIONS_BOOST = re.compile(
    r'\b(?:is|are|we)\s+(?:defined|referred|called|known)\s+(?:as|by)\b|\brefers?\s+to\b'
    r'|\b(?:denotes?|stands\s+for|represents?)\b|\bwe\s+define\b|\b(?:let\s+us|let)\s+define\b',
    re.IGNORECASE,
)


def _gather_block_token_ids(block, manager) -> Optional[List[int]]:
    """Return this block's token IDs in order, or None if unavailable.

    Shared by _block_boost_rank (SVD rank boost, below) and
    compress_layer_blocks_gpu's residual-capture finalization loop (content-
    aware residual boost) — both need the same "look up this block's actual
    token ids" step, just for different downstream purposes.  One vectorised
    gather + tolist() replaces a per-position .item() loop (256 Python
    round-trips per block).

    CACHED PER BLOCK, not per layer.  A block's token ids are a property of the
    block, identical for all layers, but the residual-capture loop calls this
    once per (block, layer) — 784 times for a 28-block prompt on 28 layers.  Each
    call ended in .tolist(), a device->host sync, so the uncached form put 756
    redundant syncs in the prefill path.  Measured at 8.4k: 0.47 s of a 4.6 s
    prefill, and prefill is already only 29% GPU-busy, so this is pure added
    latency.  Same key and same lifetime as _block_rank_cache, which caches a
    value derived from this one, and is dropped by KVRuntimeManager.clear_session
    alongside it.
    """
    if manager is None:
        return None
    sid = getattr(block, "session_id", None)
    anchor = getattr(block, "anchor_idx", None)

    tok_cache = None
    if sid is not None and anchor is not None:
        tok_cache = getattr(manager, "_block_token_ids_cache", None)
        if tok_cache is None:
            tok_cache = manager._block_token_ids_cache = {}
        cached = tok_cache.setdefault(sid, {}).get(anchor)
        if cached is not None:
            return cached

    all_tids = None
    if getattr(manager, "_session_token_ids", None) is not None:
        all_tids = manager._session_token_ids.get(sid)
    if all_tids is None:
        return None
    # len(all_tids) is Tensor.__len__ -- hoisted out of the comprehension, where
    # it was re-evaluated for EVERY token position (201,556 calls on an 8.4k
    # prompt), each one a Python-level call through _get_tracing_state.
    _n_tids = all_tids.shape[0]
    positions = [p for p in getattr(block, "token_indices", []) if 0 <= p < _n_tids]
    if not positions:
        return None
    idx = torch.tensor(positions, dtype=torch.long, device=all_tids.device)
    out = all_tids[idx].tolist()
    if tok_cache is not None:
        tok_cache[sid][anchor] = out
    return out


def _block_boost_rank(block, rank: int, manager) -> int:
    """Return the SVD rank for one block, boosting content-bearing blocks by 1.5x.

    The boost depends only on the block's token IDs, so the result is identical
    for every layer.  Recomputing it per layer meant a full tokenizer.decode()
    plus three regex scans for each of (num_blocks x num_layers) calls — 2,352
    times for a 13K prompt on a 48-layer model.  MLX hit the same wall and
    solved it the same way (mlx_dkv_wrapper.py:2424): compute once per
    block, then tile the result across layers.

    Cached on the manager as _block_rank_cache[sid][anchor_idx] -> int, and
    dropped by KVRuntimeManager.clear_session.  The text still comes from one
    whole-block tokenizer.decode() so the matched string is byte-for-byte what
    the uncached path produced; joining per-token decodes would differ whenever
    a multi-byte character is split across two tokens.

    ── The predicate is NOT selective in practice ──────────────────────────────
    Measured on the eval corpus (ACTIVE_RUNTIME/nat_paper.txt, ~256-token
    blocks): any-digit fires on 100% of blocks, _RE_MATH_BOOST on 98%, and the
    union on 100%.  _RE_MATH_BOOST's first alternative is the character class
    [\\+\\-\\*\\/=], so a single hyphen ("self-attention", "state-of-the-art")
    matches, and any citation year or section number satisfies the digit test.
    On technical prose the "boost" is therefore unconditional: every block
    compresses at ceil(rank*1.5), i.e. rank 48 when the preset says 32.

    That is not free.  pool_rank is sized ceil(max_rank*1.5) to cover this
    (kv_runtime_manager ~line 519), so the pool's largest tensor V_KV is
    allocated at 48 ranks and fully used, and the rSVD runs at
    r_proj = 48 + oversamples instead of 32 + oversamples.  MLX has no SVD-rank
    boost at all — it runs a flat rank 32 — so this is a CUDA-only divergence
    that costs ~1.5x pool bytes and ~1.5x compression work.

    DKV_RANK_BOOST:
      off (default, MLX parity) — flat `rank` for every block, matching MLX's
        behavior exactly (MLX has no rank-boost concept at all).
      auto           — the predicate-based 1.5x boost described above. Was the
        default; flip this back on to A/B it against the MLX-parity default —
        its accuracy cost was never conclusively measured either way.
    """
    if manager is None:
        return rank

    mode = os.environ.get("DKV_RANK_BOOST", "off").lower()
    if mode == "off":
        return rank

    sid = getattr(block, "session_id", None)
    anchor = getattr(block, "anchor_idx", None)

    rank_cache = None
    if sid is not None and anchor is not None:
        rank_cache = getattr(manager, "_block_rank_cache", None)
        if rank_cache is None:
            rank_cache = manager._block_rank_cache = {}
        cached = rank_cache.setdefault(sid, {}).get(anchor)
        if cached is not None:
            return cached

    tokenizer = getattr(manager, "tokenizer", None)
    block_rank = rank
    if tokenizer is not None:
        block_token_ids = _gather_block_token_ids(block, manager)
        if block_token_ids:
            try:
                block_text = tokenizer.decode(block_token_ids)
                boost = (
                    any(c.isdigit() for c in block_text)
                    or _RE_MATH_BOOST.search(block_text) is not None
                    or _RE_DEFINITIONS_BOOST.search(block_text) is not None
                )
                if boost:
                    block_rank = int(math.ceil(rank * 1.5))
            except Exception:
                pass

    # Telemetry: the boost rate is the whole question — a rate near 100% means
    # this is a flat rank multiplier wearing a heuristic's clothes.  Counted per
    # session (blocks are cached, so each block is decided exactly once).
    if sid is not None:
        _stats = getattr(manager, "_rank_boost_stats", None)
        if _stats is None:
            _stats = manager._rank_boost_stats = {}
        s = _stats.setdefault(sid, {"boosted": 0, "total": 0})
        s["total"] += 1
        if block_rank > rank:
            s["boosted"] += 1

    if rank_cache is not None:
        rank_cache[sid][anchor] = block_rank
    return block_rank


@contextlib.contextmanager
def _tf32_matmul():
    """Enable TF32 for fp32 matmul inside this block only, then restore.

    torch.backends.cuda.matmul.allow_tf32 is PROCESS-GLOBAL.  Setting it at
    startup (as an earlier version of this work did, from
    hf_dkv_wrapper._configure_cuda_allocator) also changed the fp32 math in
    the decode reconstruction and the block router, which shifted generated
    output across every preset.  Scope it to the compression math so the
    accuracy of decode is untouched.

    Measured worth on A100 (colab/profile_compress_stages.py): compress 4.635 s
    -> 4.453 s, i.e. ~4%.  Small, because 92% of compress is cuSOLVER
    (qr + svd), which does not use TF32 at all.  Kept because it is free and
    confined; DKV_TF32=0 disables it.
    """
    if not (torch.cuda.is_available() and os.environ.get("DKV_TF32", "1") != "0"):
        yield
        return
    _prev = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = True
    try:
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32 = _prev


# DKV_ROUTE_TRACE anchor fingerprint: (layer_idx, anchor_idx) -> (|anchor|, slot).
# Detects the SAME logical block being handed a DIFFERENT anchor on a later
# generation, which separates "prefill recomputed it" from "storage moved it".
_ANCHOR_FP: dict = {}
_ANCHOR_FP_SHOWN = 0
_ANCHOR_FP_CASE = None   # DKV_ROUTE_TRACE_TOKEN of the prompt being compared


class _SkipJointSVD(Exception):
    """Control flow: DKV_KV_SPLIT computed the factors already."""


def _parse_kv_split(s):
    """'rK,rV' -> (rK, rV), or None when unset / malformed."""
    try:
        a, b = (int(x) for x in s.split(","))
        return (a, b) if a > 0 and b > 0 else None
    except (ValueError, AttributeError):
        return None


def _split_kv_factors(deltas, half_d, split, n_oversamples, max_rproj, chnorm):
    """Separate randomized SVDs of the K and V halves of `deltas` [N, T, 2F].

    Each half is token-norm normalized (and optionally channel-normalized) as
    the joint path is, factored at its own rank, and returned already scaled,
    as U = [U_K | U_V] [N, T, rK + rV] with a block-diagonal Vh
    [N, rK + rV, 2F]: U @ Vh reproduces K from U_K alone and V from U_V alone.
    """
    N, T, F2 = deltas.shape
    Us, Vhs = [], []
    for part, r in ((deltas[:, :, :half_d], split[0]), (deltas[:, :, half_d:], split[1])):
        X = part
        c = None
        if chnorm:
            c = X.pow(2).mean(dim=1).sqrt().clamp(min=1e-6)
            X = X / c.unsqueeze(1)
        tn = X.norm(dim=2).clamp(min=1e-5)
        Xn = X / tn.unsqueeze(2)
        rp = min(r + n_oversamples, T, half_d)
        if max_rproj > 0:
            rp = min(rp, max_rproj)
        r = min(r, rp)
        Om = _rsvd_omega(N, half_d, rp, device=deltas.device, dtype=torch.float32,
                         batch_slice=_omega_slice())
        Y = torch.matmul(Xn, Om)
        for _ in range(2):
            Y = torch.matmul(Xn, torch.matmul(Xn.transpose(1, 2), Y))
        Q, _ = torch.linalg.qr(Y, mode="reduced")
        B = torch.matmul(Q.transpose(1, 2), Xn)
        G = torch.matmul(B, B.transpose(1, 2))
        ev, evec = torch.linalg.eigh(G)
        ev, evec = ev.flip(-1).clamp(min=0.0), evec.flip(-1)
        S = ev.sqrt()
        Vh = torch.matmul(evec.transpose(1, 2), B) / S.clamp(min=1e-8).unsqueeze(-1)
        U = torch.matmul(Q, evec)
        U = (U * S.unsqueeze(1) * tn.unsqueeze(2))[:, :, :r]
        Vh = Vh[:, :r, :]
        if c is not None:
            Vh = Vh * c.unsqueeze(1)
        Us.append(U)
        Vhs.append(Vh)
    rK, rV = Us[0].shape[2], Us[1].shape[2]
    Vh = torch.zeros(N, rK + rV, F2, device=deltas.device, dtype=Vhs[0].dtype)
    Vh[:, :rK, :half_d] = Vhs[0]
    Vh[:, rK:, half_d:] = Vhs[1]
    return torch.cat(Us, dim=2), Vh


def compress_layer_blocks_gpu(blocks_list, rank: int, manager = None,
                              omega_slice=None) -> bool:
    """
    Compress a list of StreamingKVBlock objects batched together entirely on the GPU.
    Uses randomized SVD for efficiency and maintains correct K/V layout.

    omega_slice=(offset, span): these blocks are rows [offset, offset + len)
    of a span-block batch; their rSVD sketches are that batch's rows, so the
    result is the same as compressing the whole batch at once.
    """
    if not blocks_list:
        return True
    _OMEGA_TLS.slice = omega_slice
    try:
        with _tf32_matmul():
            return _compress_layer_blocks_gpu_inner(blocks_list, rank, manager)
    finally:
        _OMEGA_TLS.slice = None


def _batch_layer_idx(blocks_list) -> int:
    """Layer these blocks belong to, or -1 if unknown.

    `getattr(b, "layer_idx", -1) or -1` is wrong here: layer 0 is falsy, so
    every layer-0 block reported -1 and shared a shared-basis search space with
    genuinely unknown blocks. Grouping still worked, it just grouped the wrong
    set -- the kind of thing that shows up as a fidelity number nobody can
    explain.
    """
    v = getattr(blocks_list[0], "layer_idx", None) if blocks_list else None
    return -1 if v is None else int(v)


def _compress_layer_blocks_gpu_inner(blocks_list, rank: int, manager = None) -> bool:

    T_active = blocks_list[0].active_k.shape[2]
    heads = blocks_list[0].active_k.shape[1]
    head_dim = blocks_list[0].active_k.shape[3]
    feat_dim = 2 * heads * head_dim
    gpu_device = blocks_list[0].active_k.device
    N_blocks = len(blocks_list)

    # Router-owned summary, measured from the EXACT keys before the store sees
    # them (native_core/srl/key_box.py). Recorded on the slots after the pool
    # write below; a failure here only means the router falls back.
    _key_boxes = None
    try:
        from native_core.srl.key_box import boxes_recorded, exact_key_boxes
        if boxes_recorded():
            _key_boxes = exact_key_boxes(blocks_list, manager)
    except Exception as _kbe:                                    # noqa: BLE001
        _key_boxes = None
        if os.environ.get("DKV_ROUTE_BOX_VERBOSE") == "1":
            print(f"[DKV] key box failed: {_kbe}", flush=True)

    # 1. Properly concatenate K and V along feat dimension [N, T, 2*H*D]
    # Joined first, then permuted once: two copies per tensor instead of one per
    # block plus the join (the same bytes; the old per-block copies were all
    # alive at the join too, so the peak is unchanged).
    _same = all(b.active_k.shape == blocks_list[0].active_k.shape
                and b.active_v.shape == blocks_list[0].active_v.shape
                and b.anchor_kv.shape == blocks_list[0].anchor_kv.shape for b in blocks_list)
    if _same and blocks_list[0].active_k.shape[0] == 1:
        stacked_k = torch.cat([b.active_k for b in blocks_list], dim=0).permute(0, 2, 1, 3).reshape(N_blocks, T_active, -1)
        stacked_v = torch.cat([b.active_v for b in blocks_list], dim=0).permute(0, 2, 1, 3).reshape(N_blocks, T_active, -1)
    else:
        stacked_k = torch.cat([b.active_k.permute(0, 2, 1, 3).reshape(1, T_active, -1) for b in blocks_list], dim=0)
        stacked_v = torch.cat([b.active_v.permute(0, 2, 1, 3).reshape(1, T_active, -1) for b in blocks_list], dim=0)
    flat_batch = torch.cat([stacked_k, stacked_v], dim=2)
    stacked_v = None                     # dead; stacked_k is read per block below

    # 2. Compute GPU deltas
    if _same:
        stacked_anchors = torch.stack([b.anchor_kv for b in blocks_list]).reshape(N_blocks, -1)
    else:
        stacked_anchors = torch.cat([b.anchor_kv.reshape(1, -1) for b in blocks_list], dim=0)
    deltas = (flat_batch.float() - stacked_anchors.unsqueeze(1).float())
    import os as _local_os
    # A full finiteness reduction scans the entire [N, T, 2*H*D] batch and
    # adds a device-wide synchronization point.  Keep it available for
    # diagnosis; CUDA runs opt out by default, while non-CUDA paths retain the
    # defensive behavior.
    _validate_finite = _local_os.environ.get(
        "DKV_COMPRESS_VALIDATE_FINITE",
        "0" if gpu_device.type == "cuda" else "1",
    ) == "1"
    if _validate_finite and not torch.isfinite(deltas).all():
        deltas = torch.nan_to_num(deltas, nan=0.0, posinf=0.0, neginf=0.0)

    # ── V-side rebalancing for the joint K|V SVD (MLX parity: DKV_V_SCALE) ──
    # When a block's V-delta energy is much smaller than its K-delta energy, the
    # joint SVD spends its rank budget on K and under-represents V.  MLX scales V
    # up by sqrt(eK/eV) before the SVD so V competes for rank, then undoes it on
    # the V factor (mlx_dkv_wrapper.compress_deferred_prefill_blocks,
    # v_scale_on).  Ported here: keep the ORIGINAL `deltas` for residual/error/
    # storage, feed a V-scaled copy to the SVD only, and divide the factor's V
    # columns back by the same gain after the SVD (below).  Self-consistent —
    # recon from the unscaled factor is original-space, so nothing else changes.
    # Default ON to match MLX; DKV_V_SCALE=0 restores the old CUDA behavior.
    _half_d = feat_dim // 2
    _v_scale_on = _local_os.environ.get("DKV_V_SCALE", "1") != "0"
    _v_gain = None
    if _v_scale_on:
        _eK = (deltas[:, :, :_half_d] ** 2).sum(dim=(1, 2))                    # [N]
        _eV = (deltas[:, :, _half_d:] ** 2).sum(dim=(1, 2))                    # [N]
        _v_gain = torch.sqrt(_eK / _eV.clamp(min=1e-12)).clamp(1.0, 10000.0)   # [N]
        deltas_svd = torch.cat([
            deltas[:, :, :_half_d],
            deltas[:, :, _half_d:] * _v_gain.view(-1, 1, 1),
        ], dim=2)
    else:
        deltas_svd = deltas

    # ── Batch A switches (all OFF by default; nothing changes unless set) ──
    # DKV_KV_SPLIT="rK,rV": factor K and V separately, rK + rV columns stored
    #   as one U with a block-diagonal factor, so the decode kernels are
    #   unchanged and bytes equal a joint factor of rank rK + rV.
    # DKV_CHANNEL_NORM=1: normalize each feature channel to unit RMS before the
    #   factorization (outlier channels stop consuming rank); the scale is
    #   folded back into the stored factor.
    # DKV_U_COLSCALE=1: equalize U's columns before the pool's int8 quantization,
    #   moving the column scale into the 16-bit factor.
    _kv_split = _parse_kv_split(_local_os.environ.get("DKV_KV_SPLIT", ""))
    # DKV_KEY_QUANT=pc4 (hybrid store): keys are kept per-channel quantized
    # (4 bits, groups of 32 tokens -- KIVI's key layout) for EVERY row, so the
    # factorization is spent on values alone. The K half of the SVD input is
    # zeroed here; the per-block loop below writes the quantized keys.
    # Taken from the POOL, not the environment: zeroing the key factor is only
    # safe when the pool is the one storing the keys instead.
    _kq_pool = getattr(manager, "native_pool", None) if manager is not None else None
    from runtime.native_block_pool import pool_holds as _ph
    _kq_bits = _ph(_kq_pool, "keys")          # the codec holds the keys
    if _kq_bits:
        # From the ORIGINAL deltas: the V gain above has already scaled
        # deltas_svd's V half, and with the gain dropped it would not be undone.
        deltas_svd = torch.cat([torch.zeros_like(deltas[:, :, :_half_d]),
                                deltas[:, :, _half_d:]], dim=2)
        _v_gain = None
    _chan_c = None
    if _local_os.environ.get("DKV_CHANNEL_NORM", "0") == "1" and _kv_split is None:
        _chan_c = deltas_svd.pow(2).mean(dim=1).sqrt().clamp(min=1e-6)        # [N, feat]
        deltas_svd = deltas_svd / _chan_c.unsqueeze(1)

    # Token-wise Norm-Normalization (row-wise) on GPU (Phase 41).  Uses the
    # V-scaled deltas so U's per-token scaling matches the SVD input (MLX does
    # the same — token_norms is taken on the scaled batch).
    token_norms = deltas_svd.norm(dim=2)  # [N_blocks, T_active]
    token_norms = torch.clamp(token_norms, min=1e-5)
    deltas_normalized = deltas_svd / token_norms.unsqueeze(2)

    # 3. Batched Randomized SVD — O(T × rank × feat) instead of O(T² × feat)
    #    This is ~30x faster than full SVD for typical rank=8, T=256, feat=256.
    max_rank_for_batch = rank
    block_ranks = []
    for block in blocks_list:
        block_rank = _block_boost_rank(block, rank, manager)
        block_ranks.append(block_rank)
        if block_rank > max_rank_for_batch:
            max_rank_for_batch = block_rank

    # r_proj is the randomized-SVD projection width; it sets the size of every
    # cuSOLVER call below (qr on [T, r_proj], svd/eigh on [r_proj, ...]).
    #
    # ── The batched-kernel cliff (measured, A100, colab/profile_compress_stages) ──
    # cuSOLVER's genuinely batched Jacobi solvers (syevjBatched for eigh,
    # gesvdjBatched for svd) cap at 32x32.  Above that, PyTorch loops per matrix:
    #   eigh [N,r,r]:  r=32 -> 0.006 ms/call   r=33 -> 0.812 ms/call  (~130x cliff)
    #   svd  [N,r,f]:  r=32 -> 0.884 ms/call   r=33 -> 1.348 ms/call
    # With N_blocks x num_layers = 2,352 calls/prefill, keeping r_proj <= 32 takes
    # the Gram eigh from ~2.1 s to ~0.015 s — the single biggest compress lever,
    # far past the 1.9x the Gram swap gives at r_proj=53.
    #
    # BUT r_proj = max_rank + oversamples: even DKV_RANK_BOOST=off (rank 32)
    # gives 32+5 = 37, still over the cliff.  Two knobs make r_proj<=32 reachable:
    #   DKV_RSVD_OVERSAMPLES (default 5) — randomized-SVD slack.  With the two
    #     power iterations below, 0-2 is usually enough; rank 32 + 0 = 32 batches.
    #   DKV_RSVD_MAX_RPROJ (default 0=off) — hard cap on r_proj.  Blocks that
    #     wanted a higher rank are capped to it (fidelity trade — A/B recall).
    # Recommended batched recipe to A/B:
    #   DKV_COMPRESS_GRAM_SVD=1 DKV_RANK_BOOST=off DKV_RSVD_MAX_RPROJ=32
    try:
        n_oversamples = int(_local_os.environ.get("DKV_RSVD_OVERSAMPLES", "5"))
    except ValueError:
        n_oversamples = 5
    n_oversamples = max(0, n_oversamples)
    r_proj = min(max_rank_for_batch + n_oversamples, T_active, feat_dim)
    # DEFAULT ON since 2026-08-31 for configured rank <= 96 (low/mid/ultra).
    # Decided by colab/rproj_cap_decision.py + linkbench + multifact, all A/B'd
    # against the uncapped arm on this box:
    #   80 paired NIAH prompts (Qwen2.5-1.5B 16k/32k, 7B-NF4 16k), fresh 6-digit
    #     needle each -> ZERO discordant pairs, effect bounded at <=3.7% (95%).
    #   linkbench 8 seeds @29k on the DEFAULT mid preset, where this cap is a 3x
    #     truncation (pool_rank 96 -> 32) -> 4/8 both arms, IDENTICAL seed-for-
    #     seed, same wrong answers on the misses.
    #   multifact @16k -> 9/9 both arms; synthesis 33.3 -> 40.0 (not a
    #     regression on the metric that justified mid's rank=64).
    #   Cost side: -13.4% forward, -73 MB peak @32k; 370 -> 178 KB per pool slot.
    #
    # NOT applied when the configured rank exceeds 64 -- i.e. the `high` preset
    # (rank=128).  Capping that to 32 would be a 4x cut, taking the explicit
    # fidelity preset BELOW what `low` asks for, and nothing here tested it.
    # An explicit DKV_RSVD_MAX_RPROJ always wins, in both directions ("0" off).
    # See docs/audits_and_reports/RPROJ_CAP_DECISION_2026-08-31.md
    _cap_env = _local_os.environ.get("DKV_RSVD_MAX_RPROJ")
    if _cap_env is None:
        _base_rank = getattr(manager, "rank", None)
        # Threshold is 96, not 64: the 2026-08-31 rank rescale multiplied
        # every preset rank by 1.5 (mid/ultra 64 -> 96, high 128 -> 192), so
        # a 64 here would have silently stopped capping mid and ultra -- the
        # default path, and the one the evidence actually covers.
        _max_rproj = 32 if (isinstance(_base_rank, int) and _base_rank <= 96) else 0
    else:
        try:
            _max_rproj = int(_cap_env)
        except ValueError:
            _max_rproj = 0
    if _max_rproj > 0:
        r_proj = min(r_proj, _max_rproj)
    if r_proj < 1:
        return False

    # CODES STORE: no factor. The pool keeps every key AND value as codes and
    # never reads the factor (it allocates it at rank 1), so the randomized SVD
    # of the values here was prefill time spent on nothing. A zero rank-1 factor
    # leaves recon = 0, so the row errors below are the anchor-relative deltas
    # themselves; they only rank the residual POSITIONS the router scores.
    # DKV_CODES_FACTOR=1 restores the old (unread) factorization, for A/B.
    _codes_nofactor = (_kq_bits and _ph(_kq_pool, "values")
                       and _local_os.environ.get("DKV_CODES_FACTOR", "0") != "1")
    if _codes_nofactor:
        U = torch.zeros(N_blocks, T_active, 1, device=gpu_device)
        Vh = torch.zeros(N_blocks, 1, feat_dim, device=gpu_device)
        S = torch.ones(N_blocks, 1, device=gpu_device)
        token_norms = torch.ones(N_blocks, T_active, device=gpu_device)
        _v_gain = None
        r_proj = 1
        block_ranks = [1] * N_blocks

    if _kv_split is not None and not _codes_nofactor:
        # Separate K and V factors, assembled as U = [U_K | U_V] (already scaled
        # by singular values and token norms) with a block-diagonal factor. S
        # and token_norms are then ones, so the shared finalization below
        # computes U_scaled == U, and the energy truncation is skipped (both
        # halves keep their full rank: their columns are not one spectrum).
        try:
            U, Vh = _split_kv_factors(deltas, _half_d, _kv_split, n_oversamples,
                                      _max_rproj,
                                      _local_os.environ.get("DKV_CHANNEL_NORM", "0") == "1")
        except Exception as e:                                   # noqa: BLE001
            print(f"[DKV GPU-rSVD] split K/V factorization failed: {e}")
            return False
        r_proj = U.shape[2]
        S = torch.ones(N_blocks, r_proj, device=gpu_device)
        token_norms = torch.ones(N_blocks, T_active, device=gpu_device)
        _v_gain = None
        block_ranks = [r_proj] * N_blocks

    try:
        if _kv_split is not None or _codes_nofactor:
            raise _SkipJointSVD()
        Omega = _rsvd_omega(N_blocks, feat_dim, r_proj, device=gpu_device, dtype=torch.float32,
                            batch_slice=_omega_slice())
        Y = torch.matmul(deltas_normalized, Omega)                         # [N, T, r_proj]
        # Issue 3 fix: two power iterations instead of one — matches MLX rSVD (n_iter=2)
        # and the single-block CPU path.  Tighter subspace capture improves energy_retained
        # for rank 4-8 blocks (later layers) by 2-5% with negligible extra cost.
        for _ in range(2):
            Y = torch.matmul(deltas_normalized, torch.matmul(deltas_normalized.transpose(1, 2), Y))
        Q, _ = torch.linalg.qr(Y, mode="reduced")              # [N, T, r_proj]
        B = torch.matmul(Q.transpose(1, 2), deltas_normalized)            # [N, r_proj, feat_dim]

        # ── Small-matrix decomposition of B [N, r_proj, feat_dim] ────────────
        # torch.linalg.svd(B) is the dominant compress cost. B is [r_proj≈53,
        # feat=2048]; cuSOLVER's batched SVD (gesvdjBatched) only covers matrices
        # up to 32x32, so this batch of N falls back to a per-matrix loop of
        # N_blocks x num_layers = 2,352 sequential decompositions per 13K prompt.
        # Profiled on A100 (colab/profile_compress_stages.py, 2026-07-17):
        # svd = 3.9s of a 4.6s compress (84.5%), ~1.67 ms/block. The rSVD
        # MATMULS around it total ~0.04s — the cost is entirely cuSOLVER.
        #
        # DKV_COMPRESS_GRAM_SVD=1 replaces the wide SVD with an eigendecomp of
        # the small [r_proj, r_proj] Gram matrix G = B Bᵀ:
        #     G = U_b diag(S²) U_bᵀ            (eigh, ascending → flip to desc)
        #     S  = sqrt(clamp(eigvals, 0))
        #     Vh = diag(1/S) U_bᵀ B
        # This reconstructs B identically to the SVD (sign flips in U_b cancel
        # against Vh, and U = Q U_b feeds block.U while Vh feeds block.V, so the
        # product U_scaled·Vh is sign-invariant). Measured on the SAME A100:
        # 2.1s vs 3.9s → 1.9x on the SVD, compress ~4.6s → ~2.8s, prefill
        # 14.9s → ~13s. Reconstruction error 8.2e-6 vs the SVD's 8.5e-6 (equal;
        # the pool's downstream int8 U quantization is ~9.2e-3, ~1000x larger).
        # Squaring cond(B) costs the SMALLEST singular values precision — exactly
        # the tail the 99.9% energy truncation below discards.
        #
        # DEFAULT ON (A/B-validated on A100, 2026-07-20, colab/gram_eigh_decision.py
        # --gpu-ab @8k): compress 2.26s→1.51s (1.50x) with recall IDENTICAL to the
        # exact SVD baseline (both 33% at that harness's samples; dense ceiling 100%)
        # — it changes SPEED, not quality, because the factorisation is numerically
        # equivalent (Part 1 recon error ~6e-7 << the int8-U quant floor 9.2e-3).
        # Set DKV_COMPRESS_GRAM_SVD=0 to force the exact SVD. Any runtime failure
        # falls through to the exact SVD below. NOTE: the r_proj<=32 recipe
        # (DKV_RSVD_MAX_RPROJ=32) is a SEPARATE fidelity trade that DROPPED recall
        # to 0% in the same A/B — it stays OFF by default; do not enable it blindly.
        _gram_ok = False
        if _local_os.environ.get("DKV_COMPRESS_GRAM_SVD", "1") != "0":
            try:
                G = torch.matmul(B, B.transpose(1, 2))                     # [N, r, r]
                evals, evecs = torch.linalg.eigh(G)                        # ascending
                evals = evals.flip(-1).clamp(min=0.0)                      # descending S²
                U_b = evecs.flip(-1)                                       # [N, r, r]
                S = evals.sqrt()                                           # [N, r] desc
                Vh = torch.matmul(U_b.transpose(1, 2), B) / S.clamp(min=1e-8).unsqueeze(-1)
                _gram_ok = True
            except Exception as _ge:
                print(f"[DKV GPU-rSVD] Gram eigh path failed ({_ge}); using exact SVD.")
        if not _gram_ok:
            U_b, S, Vh = torch.linalg.svd(B, full_matrices=False)  # tiny matrix — fast!
        U = torch.matmul(Q, U_b)                               # [N, T, r_proj]
    except _SkipJointSVD:
        pass
    except Exception as e:
        print(f"[DKV GPU-rSVD] Batched randomized SVD failed: {e}. Falling back to CPU SVD.")
        return False

    # 4. Extract dynamic rank using S — vectorized over the whole block batch.
    # Was a per-block Python loop with a per-block .item() (N syncs even though
    # S is already on CPU here).  Equivalent batched form: keep 99.9% of the
    # energy, clamp into [4, b_rank] on the truncation branch, else keep b_rank.
    S_cpu = S.cpu()
    # Cap the per-block target rank at r_proj: U/S/Vh only have r_proj columns,
    # so a block_rank above r_proj (possible when DKV_RSVD_MAX_RPROJ caps
    # r_proj below the boosted rank) would otherwise record a dynamic_rank larger
    # than the number of factor columns actually stored, and block.U =
    # U_scaled[:, :, :k] would silently keep only r_proj of them — a rank/data
    # mismatch the decode path then trusts.  Without the cap r_proj is always
    # >= max block_rank, so this clamp is a no-op on the default path.
    block_ranks_t = torch.tensor(block_ranks, dtype=torch.long).clamp(max=r_proj)  # [N]
    S_sq = S_cpu.float() ** 2                                            # [N, r_proj]
    tot = S_sq.sum(dim=1)                                                # [N]
    cum = torch.cumsum(S_sq, dim=1)                                      # [N, r_proj]
    ge = cum >= (_svd_energy_target() * tot).unsqueeze(1)                # [N, r_proj]
    has_idx = ge.any(dim=1)                                              # [N]
    first_idx = ge.float().argmax(dim=1) + 1                             # first True col + 1
    # Truncation branch: tot > 1e-9 AND an index crossed the threshold.
    trunc = has_idx & (tot > 1e-9)
    k_trunc = torch.clamp(torch.minimum(first_idx, block_ranks_t), min=4)
    k = torch.where(trunc, k_trunc, block_ranks_t)
    k = torch.minimum(k, torch.full_like(k, int(T_active)))
    ranks = k.tolist()
    if _codes_nofactor:
        ranks = [1] * N_blocks           # the energy rule's floor of 4 > the 1 column

    # The SVD inputs are dead from here on: release them before the pool write,
    # where a compress call's memory peaks (prefill boundary, see
    # streaming_sparse_ingest._boundary_batch_cap). Nothing is recomputed.
    deltas_svd = deltas_normalized = None

    # 5. Conversion and Sanitization
    U_fp16 = U.to(torch.float16)
    if _chan_c is not None:
        # Undo the channel normalization on the factor, before the V-gain undo
        # below (the SVD input was [dK, g*dV] / c, so c comes off first).
        Vh = Vh * _chan_c.unsqueeze(1)
    Vh_fp16 = Vh.to(torch.float16)
    S_fp16 = S.to(torch.float16)

    # Undo the V-side rebalancing on the FACTOR (not the deltas): divide the V
    # columns of Vh by the same per-block gain so U @ Vh reconstructs original-
    # space V.  Everything downstream (recon, residual, block.V storage) then
    # operates in original space with no further changes.  See the DKV_V_SCALE
    # note above.
    if _v_gain is not None:
        _vg = _v_gain.view(-1, 1, 1).to(Vh_fp16.dtype)
        Vh_fp16 = torch.cat([Vh_fp16[:, :, :_half_d], Vh_fp16[:, :, _half_d:] / _vg], dim=2)

    # Match the input guard: these scans are diagnostic protection, not part
    # of the compression algorithm.  Re-enable them when validating a new
    # model/checkpoint with DKV_COMPRESS_VALIDATE_FINITE=1.
    if _validate_finite:
        if not torch.isfinite(U_fp16).all():
            U_fp16 = torch.nan_to_num(U_fp16, nan=0.0, posinf=0.0, neginf=0.0)
        if not torch.isfinite(Vh_fp16).all():
            Vh_fp16 = torch.nan_to_num(Vh_fp16, nan=0.0, posinf=0.0, neginf=0.0)

    pool = getattr(manager, "native_pool", None) if manager is not None else None

    # OPT-B: Hoist coverage-bonus statics out of the per-block loop — reading
    # the env var once is enough for the whole batch. _topk_with_coverage is
    # now module-level (shared with compress_lowrank's sync path).
    _cov_frac_batch = 0.0
    try:
        _cov_frac_batch = float(os.environ.get("DKV_RESIDUAL_COVERAGE_FRAC", "0"))
    except ValueError:
        pass

    # ── Host-sync batching ────────────────────────────────────────────────
    # The per-block finalization used to force FOUR device→host reads per
    # block (max_s .item(), n_sem .item(), median_K .item(), median_V .item()).
    # At 49 blocks × 48 layers that is ~9,400 stream stalls per 13K-token
    # prefill — measured as ~9s of "compress" wall time, i.e. comparable to
    # the entire forward pass.  Restructured into two passes:
    #   Pass 1: all GPU work enqueued asynchronously; the S-derived scalars
    #           are read from ONE tiny S16_cpu snapshot (identical fp16 bits,
    #           identical expressions → identical values), and the medians
    #           stay on-device as 0-d tensors.
    #   One batched transfer moves all medians to the host together.
    #   Pass 2: residual selection consumes the CPU scalars.  The remaining
    #           per-block syncs are the two boolean-mask compactions
    #           (fact_positions indexing), which resolve against a mostly
    #           drained stream.
    # torch.median selects an element (no arithmetic), so deferring its
    # transfer cannot change the value.
    # S_fp16 is the exact representation used by the quantization path.  A
    # CPU cast from the already-transferred FP32 S values has identical FP16
    # bits, so reuse the one D2H transfer for both rank and semantic-width
    # selection.
    S16_cpu = S_cpu.to(torch.float16)
    half_d = feat_dim // 2

    # ── Batched finalization (MLX-parity) ────────────────────────────────────
    # The old code ran TWO Python loops over blocks_list (~49 blocks × 48 layers
    # ≈ 2,352 iterations per 13K prefill), each launching a per-block recon
    # matmul, an int4 pack, norms and medians.  On discrete CUDA memory with
    # eager execution those launches — NOT the SVD — dominated "compress"
    # (~9s, ~51% of prefill; MLX keeps the equivalent batched finalization at
    # ~13% by doing it over the whole batch at once, see
    # mlx_dkv_wrapper.compress_deferred_prefill_blocks).  Here every
    # GPU-heavy step runs ONCE over the whole [N, ...] batch:
    #   • U_scaled = U·S·token_norms, columns ≥ dynamic-rank[i] zeroed per block
    #   • recon    = bmm(U_scaled, V)              (one batched matmul)
    #   • errors / rel-errors / medians            (batched reductions)
    # Zeroing columns ≥ k[i] is numerically exact vs the old per-block [:k]
    # slice (the dropped columns contribute 0 to the matmul and the singular
    # values are sorted descending), so the residual selection and pool bytes
    # are identical to the per-block path — verified by test_batched_compress_parity.
    #
    # The per-block int4 pack that used to run here was DEAD on this path:
    # compress_layer_blocks_gpu's own write_block() call (below) never forwards
    # U_sem_int4/n_semantic, so write_block re-quantizes U to int8 and
    # n_semantic stays 0 (the stratified store is only fed by the CPU compress
    # and the finalize_compressed_blocks upload).  It is dropped rather than
    # wired up: full int8 U is higher precision than int4-semantic + fp16-factual.
    ranks_t = _h2d(ranks, torch.long, gpu_device)                                # [N]
    _col_idx = torch.arange(r_proj, device=gpu_device).unsqueeze(0)             # [1, r_proj]
    rank_mask = (_col_idx < ranks_t.unsqueeze(1)).to(U_fp16.dtype)             # [N, r_proj]

    # U scaled by singular values and per-token norms (matches the old u_k).
    U_scaled = U_fp16 * S_fp16.unsqueeze(1)                # [N, T, r_proj]
    U_scaled = U_scaled * token_norms.unsqueeze(2)         # [N, T, r_proj]
    U_masked = U_scaled * rank_mask.unsqueeze(1)           # zero cols ≥ k[i]
    V_masked = Vh_fp16 * rank_mask.unsqueeze(2)            # [N, r_proj, feat]
    _u_bits = int(_local_os.environ.get("DKV_U_BITS", "8") or 8)
    if _local_os.environ.get("DKV_U_COLSCALE", "0") == "1" or _u_bits < 8:
        # The pool quantizes U to int8 with ONE scale per block, so a column
        # whose values are small (a weak direction, or the V half under
        # DKV_KV_SPLIT) keeps few levels. Equalize the columns and carry the
        # scale in the 16-bit factor instead: U @ Vh is unchanged in exact
        # arithmetic, and every column gets the full int8 range.
        _cs = U_masked.float().abs().amax(dim=1).clamp(min=1e-6)            # [N, r]
        _Ue = U_scaled.float() / _cs.unsqueeze(1)
        if _u_bits < 8:
            # DKV_U_BITS=4: put U on a symmetric 4-bit grid per column (columns
            # are now in [-1, 1]). The pool still stores int8, so this measures
            # QUALITY at 4 bits; the packed storage that realizes the bytes is
            # a separate change, made only if the quality holds.
            _ql = float(2 ** (_u_bits - 1) - 1)
            _Ue = torch.round(_Ue * _ql) / _ql
        U_scaled = _Ue.to(U_scaled.dtype)
        Vh_fp16 = (Vh_fp16.float() * _cs.unsqueeze(2)).to(torch.float16)
        U_masked = U_scaled * rank_mask.unsqueeze(1)
        V_masked = Vh_fp16 * rank_mask.unsqueeze(2)

    # ── Shared basis, assigned HERE and not at write time ────────────────────
    # Residual selection below scores `delta - recon`, and under a shared basis
    # the recon that decode rebuilds comes from the GROUP basis, not from this
    # block's own SVD factor. Assigning inside write_blocks_batched would leave
    # every residual chosen against a reconstruction that is not the one stored
    # -- the budget would be spent repairing errors that do not exist and would
    # miss the ones the shared basis actually introduced.
    #
    # So: assign, re-project, and let everything downstream (recon_all, the
    # error/tier arithmetic, residual selection, the int8-exact recompute) see
    # the real stored factorisation. The rows are handed to the pool, which then
    # only records the map.
    _basis_rows = None
    _basis_kept = None
    if pool is not None and getattr(pool, "shared_basis_active", False):
        try:
            from native_core.compression.basis_group import reproject_U
            # The group basis is as wide as the STORE (pool rank), which is not
            # the same as this batch's r_proj: r_proj is
            # min(max_rank + oversamples, T_active, feat_dim), so a short block
            # or a small rank schedule makes it NARROWER than the pool rank.
            # U' comes back with one column per basis direction, i.e. r_store
            # columns, which do not fit in an [N, T, r_proj] buffer. Rebuild at
            # the store's width instead of slicing into the old one.
            _rs = int(pool.V_KV.shape[2])
            _pr = min(_rs, r_proj)
            # Slots are normally allocated at WRITE time, ~600 lines below, so
            # every block's pool_idx is still None here. A basis claim is
            # refcounted PER SLOT, so the slot has to exist before the claim
            # does -- allocate now and let the write-time block find nothing
            # left to do. Only under shared bases: moving the allocation
            # earlier for everyone would widen the window in which a failed
            # compress leaks slots.
            _need = [b for b in blocks_list if getattr(b, "pool_idx", None) is None]
            if _need:
                for _b, _s in zip(_need, pool.allocate_blocks(len(_need))):
                    _b.pool_idx = _s
            _slots = [b.pool_idx for b in blocks_list]
            _U_in = U_masked[:, :, :_pr].float()
            _V_in = V_masked[:, :_pr, :].float()
            _basis_rows, _bases, _basis_kept = pool.assign_basis(
                _U_in, _V_in,
                layer_idx=_batch_layer_idx(blocks_list),
                pool_indices=_slots)
            U_masked = reproject_U(_U_in, _V_in, _bases.float()).to(U_masked.dtype)
            V_masked = _bases.to(V_masked.dtype)
            # U' occupies every column the group basis spans, so the per-block
            # rank truncation no longer describes it. Columns past the group's
            # own rank come out ~0 anyway (their basis rows are zero), so this
            # widens the recorded rank without storing anything new.
            ranks = [_rs] * N_blocks
            Vh_fp16 = V_masked
            U_scaled = U_masked
        except Exception as _be:                                 # noqa: BLE001
            print(f"[DKV] shared-basis assignment failed ({_be}); "
                  f"blocks keep their own bases.", flush=True)
            _basis_rows = None
            _basis_kept = None

    # One batched recon over all blocks (replaces N per-block matmuls).
    recon_all = torch.bmm(U_masked.float(), V_masked.float())   # [N, T, feat]
    delta_K_all = deltas[:, :, :half_d]
    delta_V_all = deltas[:, :, half_d:]
    recon_K_all = recon_all[:, :, :half_d]
    recon_V_all = recon_all[:, :, half_d:]

    error_K_all = (delta_K_all - recon_K_all).norm(dim=2)      # [N, T]
    error_V_all = (delta_V_all - recon_V_all).norm(dim=2)
    norm_K_all = delta_K_all.norm(dim=2).clamp(min=1e-8)
    norm_V_all = delta_V_all.norm(dim=2).clamp(min=1e-8)
    rel_error_K_all = error_K_all / norm_K_all
    rel_error_V_all = error_V_all / norm_V_all

    if T_active > 0:
        # TIER ON THE TAIL, NOT THE MEDIAN.
        #
        # The tier classifier below decides how many tokens are kept EXACT, and
        # residuals exist precisely to correct the tokens the SVD reconstructs
        # WORST. The median describes the typical token, so it answers a
        # different question -- and it gets the important case backwards.
        #
        # A block that is 95% prose filler with one ledger line of digits has a
        # LOW median: nearly every token is easy. It was therefore classified
        # "easy" and capped at 8 residuals, discarding exactly the digits that
        # needed keeping. That is not hypothetical -- it is why the residual
        # budget measured INERT four separate times (linkbench 24 and 48 seeds,
        # prose synthesis, and a digit-table benchmark): the tier capped at 8 or
        # 16 long before max_residual_tokens of 40 or 128 could bind, so the
        # "main quality dial" was not connected to anything.
        #
        # The 0.90 quantile asks "how bad are the worst tokens here", which is
        # the question the budget is answering, and it costs no VRAM to act on:
        # the slots are preallocated UNIFORMLY per block, so filling more of
        # them is free apart from the writes.
        #
        # MEASURED, AND IT CHANGES NOTHING -- so the DEFAULT STAYS THE HISTORICAL
        # MEDIAN. Digit-table benchmark, Qwen3.5-2B at 32k, 24 seeds:
        #
        #     median tiering (q=0.0)   14/24
        #     tail tiering   (q=0.90)  14/24
        #     dense                    24/24
        #
        # The reasoning above is still sound -- the median really does misfile a
        # prose block carrying a few digits -- but fixing it does not recover the
        # digits, so the tier was not what was losing them. Kept as a knob
        # because it isolates one variable cleanly, not shipped as a change,
        # since a default that alters compression for no measured gain is
        # exactly what this project keeps having to retract.
        _q = float(os.environ.get("DKV_RESIDUAL_TIER_Q", "0.0"))
        if _q >= 1.0:
            med_K_all = rel_error_K_all.max(dim=1).values
            med_V_all = rel_error_V_all.max(dim=1).values
        elif _q <= 0.0:
            # Restores the historical median behaviour, for A/B.
            med_K_all = torch.median(rel_error_K_all, dim=1).values
            med_V_all = torch.median(rel_error_V_all, dim=1).values
        else:
            med_K_all = torch.quantile(rel_error_K_all.float(), _q, dim=1)
            med_V_all = torch.quantile(rel_error_V_all.float(), _q, dim=1)
    else:
        med_K_all = torch.zeros(N_blocks, device=gpu_device)
        med_V_all = torch.zeros(N_blocks, device=gpu_device)
    # One batched device→host transfer for every block's medians (was N).
    # To the host with the joint score below (one transfer, not two).
    _meds_gpu = torch.stack((med_K_all, med_V_all), dim=1).float()      # [N, 2]
    _meds_cpu = None

    # Energy a block LOST to a shared basis, per block. This is a new error
    # source the shared-basis change introduces, and residuals are the thing
    # that repairs it, so the coupling is causal rather than a retune -- a
    # force-joined block gets the full budget back.
    _basis_loss_cpu = None
    if _basis_kept is not None:
        _basis_loss_cpu = (1.0 - _basis_kept.float()).cpu()           # [N] in [0, 1]

    # n_semantic per block (metadata parity only — dead on this path).  Computed
    # batched on the already-transferred CPU singular values: count values above
    # 5% of the per-block max.  Sorted-descending S makes this equal to the old
    # per-block "count over [:k] then min(k)".
    _maxs_cpu = S16_cpu.max(dim=1, keepdim=True).values                        # [N,1]
    _nsem_cpu = (S16_cpu > (_maxs_cpu * 0.05)).sum(dim=1).clamp(min=1)          # [N]
    _ranks_cpu = torch.tensor(ranks, dtype=_nsem_cpu.dtype)
    _nsem_cpu = torch.minimum(_nsem_cpu, _ranks_cpu).tolist()

    # Lightweight per-block attribute assignment — no GPU compute in this loop.
    for i, block in enumerate(blocks_list):
        k = ranks[i]
        block.U = U_scaled[i, :, :k].contiguous()
        block.V = Vh_fp16[i, :k, :].contiguous()
        block.n_semantic = int(_nsem_cpu[i]) if k > 0 else 0
        block.scale = 1.0
        block.dynamic_rank = k
        block.active_k = None
        block.active_v = None
        block._active_buf_k = None
        block._active_buf_v = None
        block.state = "COMPRESSED"
        block.dirty = True

    # UNBOOSTED joint error for EVERY block, transferred ONCE.
    #
    # Run-atomic selection ranks whole runs, which is host-side logic, so it
    # needs the scores on the host. Reading them per block cost a device->host
    # copy inside the finalization loop -- and a copy is a stream DRAIN, so each
    # one waited on that block's queued int8-recon matmul instead of letting the
    # pipeline run ahead. Measured with colab/bench_prefill_paired.py (A/A
    # control first, CI contained 0 at +-1.9% of a prefill): **15.9% slower
    # prefill**, +427 ms on 8k, CI [+362, +492] ms. One [N, T] transfer here is
    # ~64 KB for a full batch and one sync instead of ~900.
    # BATCHED RESIDUALS (DKV_FUSED_RESIDUALS, default on). The loop below used to
    # spend ~25 device ops and one host sync (the boolean-mask index) per block
    # rebuilding this joint score, boosting and weighting it, thresholding the
    # chosen rows and gathering their deltas -- for a [T]-row block, all launch
    # overhead. On the fast path the loop only makes the host-side decisions
    # (budgets, boosts, runs, the run-atomic order) and one pass after it does the
    # device work for the whole batch. Every step there is elementwise, a gather
    # or a scatter of distinct slots, so the pool bytes are bit-identical to the
    # per-block form (runs/kernels/ttft2/gate.sh). The per-block code stays for
    # the correction-residual mode and the probes/diagnostics that read the
    # per-block positions.
    _fast_res = (pool is not None and T_active > 0 and _exact_keys_enabled(gpu_device)
                 and os.environ.get("DKV_FUSED_RESIDUALS", "1") != "0"
                 and os.environ.get("DKV_PROBE_EXACT_SIDE", "") not in ("K", "V")
                 and not os.environ.get("DKV_DBG_RESIDUAL_TOKEN")
                 and os.environ.get("DKV_DBG_PROBE") != "1")
    _joint_all_cpu = None
    _joint_all_gpu = None
    if T_active > 0 and (_run_atomic_enabled() or _fast_res):
        _eV_bal_all = error_V_all
        if _v_gain is not None:
            _eV_bal_all = error_V_all * _v_gain.to(error_V_all.dtype).view(-1, 1)
        _joint_all_gpu = torch.sqrt(error_K_all.float() ** 2 + _eV_bal_all.float() ** 2)
    _aw_all = None                       # batched residual attention weights, lazily
    _aw_cpu_all = None                   # their host copy, one transfer (_weights_to_host)
    from runtime.native_block_pool import resid_attn_enabled as _rae
    if _fast_res and _rae():
        # On the fast path the weights are made here rather than at the first
        # ranked block, so that they reach the host in the same transfer as the
        # medians and the joint score: ONE sync for all three (was three). Same
        # call on the same keys; the loop below finds them made.
        try:
            from runtime.dkv_attention import resid_attn_weights
            _aw_all = resid_attn_weights(manager, blocks_list, stacked_k[:, :T_active])
            if _aw_all is None:
                _aw_all = False
        except Exception as _awe:                    # noqa: BLE001
            if os.environ.get("DKV_DBG_RESIDUAL_ERRORS") == "1":
                print(f"[DKV] resid-attn weights failed: {_awe}", flush=True)
            _aw_all = False
    _want_joint = _joint_all_gpu is not None and _run_atomic_enabled()
    _aw_live = ([j for j, a in enumerate(_aw_all) if a is not None]
                if isinstance(_aw_all, (list, tuple)) else [])
    _flat = torch.cat([_meds_gpu.reshape(-1)]
                      + ([_joint_all_gpu.reshape(-1)] if _want_joint else [])
                      + [_aw_all[j].float().reshape(-1) for j in _aw_live]).cpu()
    _o = _meds_gpu.numel()
    _meds_cpu = _flat[:_o].view(_meds_gpu.shape)
    if _want_joint:
        _joint_all_cpu = _flat[_o:_o + _joint_all_gpu.numel()].numpy().reshape(_joint_all_gpu.shape)
        _o += _joint_all_gpu.numel()
    if isinstance(_aw_all, (list, tuple)):           # what _weights_to_host would give
        _aw_cpu_all = [None] * len(_aw_all)
        for j in _aw_live:
            _n = _aw_all[j].numel()
            _aw_cpu_all[j] = _flat[_o:_o + _n].view(_aw_all[j].shape)
            _o += _n
    # Fast path, per block: the selected order (host int64 array; None = no
    # residual, "gpu" = decided on the device after the loop), whether the
    # threshold applies (False: store-everything), and the boost row / weight
    # that multiply the joint score.
    _f_order = [None] * N_blocks
    _f_gpu_sel = {}
    _f_filter = [True] * N_blocks
    _f_boost = [None] * N_blocks
    _f_aw = [None] * N_blocks

    # Collect per-block residual selections for one batched pool write below.
    _rk_pos, _rk_val, _rv_pos, _rv_val = [], [], [], []
    # Who reads the int8-exact reconstruction in the loop: correction residuals and telemetry only.
    _need_int8_recon = (not _exact_keys_enabled(gpu_device)
                        or os.environ.get("DKV_TELEMETRY", "0") == "1")
    # Nor does anything else in the loop on the fast path read the fp32
    # reconstruction, so it goes now rather than after the loop: [N, T, feat]
    # fp32 (~17 MB a batch on Llama-3.2-3B) not held through the residual
    # weights, where the boundary's memory peaks.
    if _fast_res and not _need_int8_recon:
        recon_all = recon_K_all = recon_V_all = None
    for i, block in enumerate(blocks_list):
        rel_error_K = rel_error_K_all[i]
        rel_error_V = rel_error_V_all[i]
        error_K = error_K_all[i]
        error_V = error_V_all[i]
        recon_K = recon_K_all[i] if recon_K_all is not None else None
        recon_V = recon_V_all[i] if recon_V_all is not None else None
        delta_K = delta_K_all[i]
        delta_V = delta_V_all[i]

        # Content-aware residual capture (C10 remediation): the same token
        # boost + owner capture + table capture the MLX wrapper and lowrank.cpp
        # apply, so the CUDA path stops selecting residuals blind. Boosts
        # multiply the rel-error ranking; under the pool's max_residual_tokens
        # truncation the boosted (value/owner/table) rows sort first and are
        # what survives. Requires the tokenizer + session ids already fetched
        # above for the block-rank heuristic; silently skipped when absent.
        # OPT-A: Adaptive residual budget — 3-tier block classifier by median reconstruction error.
        # Mirrors compress_lowrank() CPU path (lines 304-315). Easy prose blocks waste far fewer
        # residual slots; hard factual/code blocks keep the full budget.
        # (Medians read the UNBOOSTED rel errors, matching the MLX wrapper.)
        # Same MLX alignment as the per-block path: start from the POOL's real
        # budget, not int(0.15 * T_active). The comment above says "hard blocks
        # keep the full budget" -- they did not, because the starting value was
        # already capped at 38 for T_active=256 regardless of max_residual.
        _pool_max_res = getattr(pool, "max_residual_tokens", None) if pool is not None else None
        if _pool_max_res:
            n_max_residual = min(int(_pool_max_res), T_active)
        else:
            n_max_residual = int(T_active * 0.15)
        # These are the TAIL error per block now (see the quantile above), not
        # the median, so "easy" means "even the worst tokens reconstruct well"
        # rather than "most tokens do". The thresholds are unchanged, which
        # deliberately moves mixed blocks -- prose carrying a few digits -- out
        # of the 8-residual tier they were being misfiled into.
        tail_err_K = float(_meds_cpu[i, 0])
        tail_err_V = float(_meds_cpu[i, 1])
        max_tail_err = max(tail_err_K, tail_err_V)
        _full_budget = n_max_residual
        if max_tail_err < 0.05:
            # Easy block (prose filler / repeated text): cap at 8 residuals.
            n_max_residual = min(8, n_max_residual)
        elif max_tail_err < 0.15:
            # Medium complexity: cap at 16 residuals.
            n_max_residual = min(16, n_max_residual)
        # Hard block (factual / code / numbers): keep full budget unchanged.

        # Energy this block lost to a shared basis is error the tier cannot see
        # -- it was measured on a reconstruction the tier's own inputs describe
        # correctly, but the LOSS is what residuals now have to carry. A block
        # that was force-joined gets the full budget back.
        if _basis_loss_cpu is not None and float(_basis_loss_cpu[i]) > 0.02:
            n_max_residual = _full_budget

        # Content-aware residual capture (C10 remediation): the same token
        # boost + owner capture + table capture the MLX wrapper and lowrank.cpp
        # apply, so the CUDA path stops selecting residuals blind. Boosts
        # multiply the rel-error RANKING (after the tier medians above);
        # under the pool's max_residual_tokens truncation the boosted
        # (value/owner/table) rows sort first and are what survives. Budget
        # floor mirrors the other impls: boosted rows + margin, capped at
        # T_active.
        #
        # This block's own token ids — NOT the rank-boost loop's variable
        # above, which only ever held the LAST block of blocks_list by the
        # time execution reaches here (they are two separate loops over the
        # same list).  Silently applying one block's tokens to every other
        # block's residual selection was a pre-existing bug; look them up
        # fresh per block instead of relying on Python for-loop leakage.
        # Reset PER BLOCK. Assigning this only inside the boost branch would let
        # one block's multipliers leak into the next block's ranking through the
        # loop variable — the same failure already called out above for
        # block_token_ids.
        _boost_vec = None
        _boost_row_cpu = None
        # Atomic token runs for this block, in the same DELTA-row index space as
        # _boost_vec. Reset per block for the same reason _boost_vec is: leaking
        # one block's spans into the next block's selection would silently
        # protect the wrong rows.
        _runs = None

        block_token_ids = _gather_block_token_ids(block, manager)

        # ALIGN TO THE ACTIVE ROWS. _gather_block_token_ids returns
        # block.token_indices, which is [anchor, anchor+1, ... ] -- 1 + T_active
        # entries, because the anchor occupies block-local slot 0 and active_k is
        # k[..., 1:] (streaming_sparse_ingest.py:1246 vs :1216). The gate below
        # demanded len == T_active exactly, so for a FULL block it compared
        # 257 == 256 and the whole content-aware boost was skipped -- silently,
        # with no else branch, on every full block there has ever been.
        #
        # That boost is CUDA's counterpart to MLX's is_core capture
        # (mlx_dkv_wrapper.py:2711 flags digits, all-caps runs of length >= 2,
        # '-' and '_', and :2794 multiplies joint_errors by the result so those
        # tokens win the top-k). Without it the residual set is chosen on
        # reconstruction error alone, and a code like ZEBRA-4471-QUARTZ has to
        # out-error 250 tokens of prose filler to earn a slot -- in a block whose
        # low median error puts it in the "easy" tier with a budget of EIGHT.
        #
        # _boost_vec is multiplied against joint_err, which is indexed by DELTA
        # row j == active token j == token_indices[1 + j]. So the row must be
        # built from the tokens AFTER the anchor; using the raw list would also
        # shift every boost one position off even where the length matched.
        _ids_active = None
        if block_token_ids:
            if len(block_token_ids) == T_active + 1:
                _ids_active = block_token_ids[1:]      # drop the anchor
            elif len(block_token_ids) == T_active:
                _ids_active = block_token_ids          # already active-aligned
        block_token_ids = _ids_active

        if block_token_ids and getattr(manager, "tokenizer", None) is not None:
            try:
                _sid = getattr(block, "session_id", None)
                # anchor_idx is only the CACHE KEY. Reading it as block.anchor_idx
                # raised AttributeError for any block without one, and the except
                # below swallowed that -- so a missing key did not skip the
                # cache, it silently disabled the whole content-aware boost and
                # left the residual budget at the 15% default. An optimisation's
                # key must never be able to switch off the thing it optimises.
                _anchor_key = getattr(block, "anchor_idx", None)
                _cached_boost = None
                _session_boosts = None
                if _sid is not None and _anchor_key is not None:
                    _boost_cache = getattr(manager, "_res_capture_boost_rows", None)
                    if _boost_cache is None:
                        _boost_cache = manager._res_capture_boost_rows = {}
                    _session_boosts = _boost_cache.setdefault(_sid, {})
                    _cached_boost = _session_boosts.get(_anchor_key)

                if _cached_boost is not None:
                    boost_row, n_boosted, _runs = _cached_boost
                else:
                    from native_core.compression.residual_capture import compute_boost_multipliers
                    _tok = manager.tokenizer
                    _cache = getattr(manager, "_res_capture_decode_cache", None)
                    if _cache is None:
                        _cache = manager._res_capture_decode_cache = {}
                    tok_strs = []
                    for _tid in block_token_ids:
                        _s = _cache.get(_tid)
                        if _s is None:
                            _s = _cache[_tid] = _tok.decode([_tid])
                        tok_strs.append(_s)
                    _all = manager._session_token_ids.get(_sid) if getattr(
                        manager, "_session_token_ids", None) is not None else None
                    _total = int(_all.numel()) if _all is not None else len(block_token_ids)
                    _ckey = (_sid, _total)
                    _counts_cache = getattr(manager, "_res_capture_counts", None)
                    if _counts_cache is None:
                        _counts_cache = manager._res_capture_counts = {}
                    _counts = _counts_cache.get(_ckey)
                    if _counts is None and _all is not None:
                        _counts = {}
                        for _t in _all.tolist():
                            _counts[_t] = _counts.get(_t, 0) + 1
                        _counts_cache.clear()   # keep only the latest session state
                        _counts_cache[_ckey] = _counts
                    # The QUERY, pinned by the wrapper before prefill. Residual
                    # selection is otherwise blind to it -- it ranks by how badly
                    # the low-rank basis fits a token, never by whether anyone
                    # will ask for it. See the query-proximity pass in
                    # residual_capture for the measurement that motivates it.
                    # _pending_query is a DICT keyed by session id, not a list.
                    # Passing the dict itself would iterate its KEYS and match
                    # session names against token ids -- silently no-op.
                    _pq_map = getattr(manager, "_pending_query", None) or {}
                    _q_ids = _pq_map.get(_sid) if isinstance(_pq_map, dict) else None
                    boost_row, n_boosted = compute_boost_multipliers(
                        tok_strs, block_token_ids, _counts or {}, _total,
                        query_ids=_q_ids)
                    # The spans the ranking below must not cut in half. Derived
                    # from the SAME tok_strs, so it costs one more pass over a
                    # list that is already decoded and cached.
                    # Guarded SEPARATELY from the boost. Sharing the outer
                    # handler would let a fault in this new pass disable the
                    # boost as well -- and losing the boost loses the budget
                    # FLOOR with it, dropping an easy-tier block from 40 slots to
                    # 8. A new pass must not be able to take an old one down.
                    try:
                        # Gated on the flag so turning the feature OFF removes its
                        # COST as well as its effect -- otherwise an A/B of the
                        # flag times the selection and silently pays for this pass
                        # in both arms, and reports a change it never made.
                        if _run_atomic_enabled():
                            from native_core.compression.residual_capture import (
                                atomic_runs, rank_runs_by_query, usable_query,
                            )
                            _runs = atomic_runs(tok_strs)
                            # Which of those runs anyone is going to ASK for.
                            # Selection is all-or-nothing now, so the only
                            # question left is which run wins the slots -- and
                            # that is the one question reconstruction error
                            # cannot answer. Same pinned query the boost reads.
                            #
                            # `usable_query` rejects the full-prompt fallback:
                            # pinning that and treating it as a real question
                            # scores 3/12 on the 8k natural sweep, because it
                            # points everywhere and so reserves nothing.
                            _q_eff = _q_ids if usable_query(_q_ids, _total) else None
                            # Question-free by default: neither the extracted
                            # question span nor the prompt's tail orders the
                            # runs, so a compressed block serves every later
                            # question equally. DKV_RESIDUAL_QUERY=1 opts in.
                            from native_core.compression.residual_capture import (
                                residual_query_enabled as _rq_on,
                            )
                            _no_query = not _rq_on()
                            if _no_query:
                                _q_eff = None
                            if _q_eff is None and _all is not None and not _no_query:
                                # TAIL-OF-PROMPT FALLBACK. When no short
                                # question span can be pinned -- either nothing
                                # was supplied, or the request is one huge user
                                # turn ending in its instruction, which is what a
                                # summarisation prompt looks like -- the last
                                # tokens of the prompt ARE the question in both
                                # shapes, so use them as one.
                                #
                                # Without this the block has no query at all and
                                # falls back to reserving by error, which is 4f's
                                # behaviour: fine for recall, and what costs
                                # document synthesis its scattered rare-prose
                                # rows.
                                try:
                                    _tail = int(os.environ.get(
                                        "DKV_RESIDUAL_QUERY_TAIL", "64"))
                                except ValueError:
                                    _tail = 64
                                if _tail > 0 and int(_all.numel()) > _tail:
                                    _q_eff = _all[-_tail:].tolist()
                            if _runs and _q_eff:
                                _runs = rank_runs_by_query(
                                    tok_strs, block_token_ids, _q_eff, _runs)
                    except Exception:                            # noqa: BLE001
                        _runs = None
                        if os.environ.get("DKV_DBG_RESIDUAL_ERRORS") == "1":
                            import traceback
                            print("[DKV] atomic_runs FAILED (run-atomic "
                                  "selection skipped):", flush=True)
                            traceback.print_exc()
                    # Store only when there IS a key to store under; the same
                    # reasoning as the lookup above -- no key means no caching,
                    # not no boost.
                    if _session_boosts is not None:
                        _session_boosts[_anchor_key] = (boost_row, n_boosted, _runs)

                if boost_row is not None and n_boosted > 0:
                    # (rel_error_K/V * boost used to be formed here too; nothing read it.
                    # Its one effect: a row of the wrong length raised here and the
                    # boost was skipped, which this check keeps.)
                    if len(boost_row) != T_active:
                        raise ValueError(f"boost row has {len(boost_row)} entries, block {T_active}")
                    if not _fast_res:
                        _boost_vec = _h2d(boost_row, rel_error_K.dtype, rel_error_K.device)
                    _f_boost[i] = boost_row
                    _boost_row_cpu = boost_row
                    try:
                        _margin = int(os.environ.get("DKV_RESIDUAL_FLOOR_MARGIN", "4"))
                    except ValueError:
                        _margin = 4
                    n_max_residual = max(n_max_residual,
                                         min(T_active, n_boosted + _margin))
            except Exception:
                # Content-aware capture is best-effort, but swallowing SILENTLY
                # means any error here disables the boost with no trace: the
                # residual budget quietly stays at the 15% default and the tokens
                # this exists to protect lose their slots. That failure is
                # invisible in output -- it looks exactly like "the ranking chose
                # differently". DKV_DBG_RESIDUAL_ERRORS=1 surfaces it.
                if os.environ.get("DKV_DBG_RESIDUAL_ERRORS") == "1":
                    import traceback
                    print("[DKV] residual content-capture FAILED (boost skipped) "
                          f"for anchor={getattr(block, 'anchor_idx', '?')}:",
                          flush=True)
                    traceback.print_exc()

        fact_positions_K = None
        residual_K_vals = None
        fact_positions_V = None
        residual_V_vals = None

        _force_exact = bool(getattr(block, "skip_compression", False))

        # Residuals are stored as (delta - recon).  For non-exact blocks `recon`
        # is the fp16-U reconstruction (recon_K/recon_V above) and the lossy
        # residual just captures the worst-reconstructed rows.  For force_exact
        # blocks we need decode to rebuild `delta` bit-for-bit — but the pool
        # stores U as int8 (write_blocks_batched:632-638) and the Triton decode
        # reads that int8 U (the stratified fp16-U proxy is never populated on
        # this GPU compress path, n_semantic=0).  A residual computed against the
        # fp16 recon therefore leaves the int8-U quant error UNABSORBED at decode:
        # int8's single per-block scale pushes low-norm rows (a passcode embedded
        # in filler is exactly that) into a sliver of the range -> up to ~17%
        # per-token error, enough to flip marginal digit tokens ('4657'->'46577').
        # Recompute recon against the SAME int8-dequant U decode reads so the
        # residual absorbs that error and reconstruction is exact.
        recon_K_for_res, recon_V_for_res = recon_K, recon_V
        # EVERY block, not just force-exact ones. The comment above states the
        # invariant — "the residual absorbs that error and reconstruction is
        # exact" — but the `_force_exact and` gate applied it only to skip blocks.
        # For an ordinary compressed block the residual was
        #     delta - recon_fp16
        # while decode reconstructs recon_int8, so the corrected value came out
        #     recon_int8 + (delta - recon_fp16) = delta + (recon_int8 - recon_fp16)
        # i.e. the ENTIRE int8-U quantisation error survived, uncorrected, on
        # exactly the tokens residuals exist to make exact.
        #
        # The magnitude is not marginal. The `absorbed` telemetry below is that
        # same quantity, and on a Qwen3.5-2B 8k run it reports 86.4%, 90.5%,
        # 96.9% and 100.9% of the per-token delta norm — above 100% meaning the
        # int8 reconstruction differs from the fp16 one by more than the delta it
        # is approximating. Skip blocks had this corrected and passed; ordinary
        # blocks did not, which is consistent with depth 0.0 (uncompressed, below
        # short_context_threshold) and skip-rule blocks recalling the needle while
        # ordinary compressed blocks return it with the digits wrong.
        #
        # Costs one int8 quantise + [T, wr] @ [wr, feat] matmul per block at
        # prefill — the same work already paid for skip blocks, now for all.
        #
        # Only the CORRECTION residuals (DKV_RESIDUAL_EXACT_KEYS=0) and the
        # telemetry read it: with exact residuals, the default on every device,
        # the stored values are the deltas themselves (below), so this was ~12
        # GPU ops per block computed and dropped (~10k of the 32k boundary's 79k
        # on Llama-3.2-3B). Skipped then; the store is unchanged.
        if pool is not None and T_active > 0 and _need_int8_recon:
            _wr = min(U_masked.shape[2], pool.U.shape[2])          # write_rank
            _U_w = U_masked[i, :T_active, :_wr]                    # [T, wr] fp16, as written
            _V_w = V_masked[i, :_wr, :]                            # [wr, feat] fp16, as written
            _max_abs = _U_w.detach().abs().amax()
            # fp16-rounded scale, matching pool store + decode dequant exactly.
            _scale_u = torch.clamp(_max_abs / 127.0, min=1e-5).to(torch.float16).float()
            _U_q = torch.clamp(torch.round(_U_w.float() / _scale_u), -127, 127)
            _recon_exact = (_U_q * _scale_u) @ _V_w.float()       # int8-dequant recon
            recon_K_for_res = _recon_exact[:, :half_d]
            recon_V_for_res = _recon_exact[:, half_d:]
            if os.environ.get("DKV_TELEMETRY", "0") == "1":
                _dn = delta_K.norm(dim=1).clamp(min=1e-6)
                _absorbed = ((recon_K_for_res - recon_K).norm(dim=1) / _dn).max().item()
                print(f"[DKV DEBUG] int8-exact residual for skip block "
                      f"anchor={getattr(block, 'anchor_idx', '?')}: absorbed up to "
                      f"{_absorbed*100:.1f}% per-token int8-U error", flush=True)

        # Residual capacity the pool will actually keep for this block; anything
        # selected beyond it is silently dropped by write_blocks_batched.
        _res_cap = int(_pool_max_res) if _pool_max_res else T_active

        if T_active > 0 and (n_max_residual > 0 or _force_exact):
            if _force_exact and T_active <= _res_cap:
                # Every token FITS in the pool's residual budget, so store them
                # all: no ranking decision to make, nothing gets truncated.
                if _fast_res:
                    import numpy as _np_l
                    _f_order[i] = _np_l.arange(T_active, dtype=_np_l.int64)
                    _f_filter[i] = False
                else:
                    fact_positions_K = torch.arange(T_active, device=rel_error_K.device)
                    fact_positions_V = torch.arange(T_active, device=rel_error_V.device)
            else:
                # T_active EXCEEDS the budget (or this is an ordinary block), so
                # the choice of WHICH tokens get
                # an exact residual is a real decision -- and this used to make it
                # by position:
                #
                #     fact_positions_K = torch.arange(T_active)   # 0,1,2,...,255
                #
                # write_blocks_batched then keeps only the leading slice
                # (native_block_pool.py:684, `res_K_positions[:, :mr]`), so with
                # T_active=256 and max_residual=128 a skip block got exact
                # residuals for block-local offsets 0-127 and NOTHING for 128-255.
                # Those tokens fell back to the rank-32 low-rank reconstruction --
                # in a block that was flagged skip_compression precisely because it
                # holds digits the SVD must not smear.
                #
                # The old comment defended this as "earliest positions, where the
                # exact content sits". That is an assumption about where in a
                # 257-token block a code happens to land, and it is false half the
                # time. Whether a needle survived came down to
                # needle_position % 257 < 128, which is why recall has looked
                # erratic rather than monotone in depth, and why codes come back
                # TRUNCATED at a token boundary ('ZEBRA-4471-QUARTZ' ->
                # 'ZEBRA-447', -> 'ZEBRA-47-QUARTZ') -- the signature of a
                # multi-token code straddling offset 127, exact before it and
                # low-rank after.
                #
                # MLX has no positional path at all. It ALWAYS ranks:
                #     top_k = argsort(capture_scores)[:, -max_residual:][:, ::-1]
                # (mlx_dkv_wrapper.py:2852) with is_core tokens -- digits,
                # all-caps runs, '-', '_' (:2711) -- boosted so they win that
                # ranking. So the MLX-parity behaviour when the budget binds is to
                # RANK, not to slice. Fall through to the shared ranked selection
                # below with the full budget: it scores by the same joint absolute
                # V-balanced error and already applies _boost_vec, which is where
                # CUDA's equivalent of is_core lives.
                if _force_exact:
                    # A skip block keeps the FULL budget: the adaptive median
                    # tiering above may have capped it at 8 or 16, which is a
                    # policy for easy prose blocks, not for one flagged as
                    # holding verbatim content.
                    n_max_residual = _res_cap

                # ── MLX-parity residual selection ───────────────────────────
                # MLX ranks ONE joint score and takes ONE index set:
                #     errors_v_balanced = errors_v * v_gain
                #     joint_errors      = sqrt(errors_k**2 + errors_v_balanced**2)
                #     top_k_indices     = argsort(joint_errors)[-n_res:]
                # (mlx_dkv_wrapper.py:2630 and :3853, boost applied to
                # joint_errors at :2794.)
                #
                # This side ranked rel_error_K and rel_error_V SEPARATELY and kept
                # two different index sets. Two independent consequences, both
                # wrong, and both invisible in the 2k tests:
                #
                #  1. SPLIT SETS. A token could be selected for K and not for V.
                #     Its score then becomes exact while the value attended stays
                #     the lossy low-rank estimate — attention lands on the right
                #     token and reads the wrong content. That is the observed
                #     failure shape exactly: ZEBRA-447 / ZEBRA-474-QUARTZ, the
                #     needle located but its digits wrong. (compress_lowrank
                #     already forced fact_positions_V = fact_positions_K, but only
                #     under exact-keys, so the default CUDA path kept the split.)
                #
                #  2. RELATIVE vs ABSOLUTE. Dividing by each token's own norm
                #     ranks by *fractional* error, so a low-magnitude token with a
                #     small absolute error outranks a high-magnitude needle with a
                #     large one. Attention error is absolute — q·k does not care
                #     what fraction of the key was lost — so MLX ranks absolute.
                #     The relative form spends the budget on tokens that barely
                #     move the logits.
                #
                # rel_error_* stays as-is above: MLX uses it for the median tier
                # (:3822) and this path mirrors that, unchanged.
                joint_err = None
                if not _fast_res:            # fast path: _joint_all_gpu, after the loop
                    _err_V_bal = error_V
                    if _v_gain is not None:
                        _err_V_bal = error_V * _v_gain[i].to(error_V.dtype)
                    joint_err = torch.sqrt(error_K.float() ** 2 + _err_V_bal.float() ** 2)
                    if _boost_vec is not None:
                        joint_err = joint_err * _boost_vec.to(joint_err.dtype)
                # DKV_RESID_ATTN=1: weight each row's error by the attention it
                # receives from a uniform sample of the prompt's own queries, so
                # the budget repairs tokens that are read, not merely tokens the
                # factorization fits worst (tier-1: 0.69x attention-output error
                # at equal bytes). Query-agnostic, and computed per block, so
                # exact and streaming compression rank identically.
                _aw = None
                from runtime.native_block_pool import resid_attn_enabled as _rae
                if _rae():
                    # Every block's weight in one batched call, on first use
                    # (dkv_attention.resid_attn_weights: same values, two host
                    # syncs per call instead of five per block).
                    if _aw_all is None:
                        try:
                            from runtime.dkv_attention import resid_attn_weights
                            _aw_all = resid_attn_weights(manager, blocks_list,
                                                         stacked_k[:, :T_active])
                            if _aw_all is None:
                                _aw_all = False
                        except Exception as _awe:                    # noqa: BLE001
                            if os.environ.get("DKV_DBG_RESIDUAL_ERRORS") == "1":
                                print(f"[DKV] resid-attn weights failed: {_awe}", flush=True)
                            _aw_all = False
                    if _aw_all is False:
                        try:
                            from runtime.dkv_attention import resid_attn_weight
                            _aw = resid_attn_weight(manager, block, stacked_k[i, :T_active])
                        except Exception as _awe:                    # noqa: BLE001
                            if os.environ.get("DKV_DBG_RESIDUAL_ERRORS") == "1":
                                print(f"[DKV] resid-attn weight failed: {_awe}", flush=True)
                            _aw = None
                    else:
                        _aw = _aw_all[i]
                        if _aw is not None:
                            manager._qres_used = getattr(manager, "_qres_used", 0) + 1
                    if _aw is not None:
                        if _fast_res:
                            _f_aw[i] = _aw
                        else:
                            joint_err = joint_err * _aw.to(joint_err.dtype)

                # RUN-ATOMIC. `_res_cap` -- not n_max_residual -- is what the pool
                # actually keeps, and the budget FLOOR above can raise
                # n_max_residual to the full 256 whenever the content boost fires
                # on most of the block. Filling runs against the larger number
                # would push whole runs past the pool's truncation point and cut
                # them there instead, which is the same defect one layer down.
                # Host-side twin of `joint_err`: the same formula on the same
                # inputs, from the batch transfer above, boosted by the same row.
                _joint_cpu_i = None
                if _joint_all_cpu is not None:
                    import numpy as _np_l
                    _joint_cpu_i = _joint_all_cpu[i]
                    if _boost_row_cpu is not None:
                        _joint_cpu_i = _joint_cpu_i * _np_l.asarray(
                            _boost_row_cpu, dtype=_joint_cpu_i.dtype)
                    if _aw is not None:
                        # One host transfer for every block's weight (was one sync per block).
                        if _aw_cpu_all is None:
                            _aw_cpu_all = _weights_to_host(_aw_all)
                        _aw_h = _aw_cpu_all[i] if _aw_cpu_all is not False else None
                        if _aw_h is None:
                            _aw_h = _aw.float().cpu()
                        _joint_cpu_i = _joint_cpu_i * _aw_h.numpy().astype(
                            _joint_cpu_i.dtype)
                if _fast_res:
                    _f_order[i] = _select_residual_order_host(
                        T_active, n_max_residual, _cov_frac_batch, _runs, _res_cap, _joint_cpu_i)
                    if _f_order[i] is None:  # the device decides, on the batched score
                        _f_gpu_sel[i] = (n_max_residual, _runs, _res_cap, _joint_cpu_i)
                else:
                    top_k_J = _select_residual_rows(
                        joint_err, n_max_residual, _cov_frac_batch,
                        runs=_runs, res_cap=_res_cap, scores_cpu=_joint_cpu_i)

                    _err_thr = _residual_error_threshold()   # MLX: 0.0, see resolver
                    # A token qualifies if EITHER half is non-degenerate; with one
                    # shared index set, dropping it on K alone would strand its V.
                    _idx = top_k_J.indices
                    mask_J = (top_k_J.values > _err_thr) & (
                        (error_K[_idx] > 1e-4) | (error_V[_idx] > 1e-4))
                    fact_positions_K = _idx[mask_J]
                    fact_positions_V = fact_positions_K

            # Set AFTER both branches above: when the residual budget covers the
            # whole block, blocks take the store-everything branch, and logic
            # placed only in the ranking branch silently never runs (the first
            # K/V probe read KL 0.0008 for BOTH sides for exactly that reason).
            #
            # DIAGNOSTIC PROBE (DKV_PROBE_EXACT_SIDE=K|V): one side keeps a
            # residual for EVERY row (near-exact at the pool's residual
            # precision) while the other keeps its worst DKV_PROBE_OTHER_RES rows.
            # Answers which side limits real decode. Needs
            # DKV_MAX_RESIDUAL_TOKENS >= block size. Not a mode.
            _probe = os.environ.get("DKV_PROBE_EXACT_SIDE", "")
            if _probe in ("K", "V"):
                _all_rows = torch.arange(T_active, device=error_K.device)
                _je = torch.sqrt(error_K.float() ** 2 + error_V.float() ** 2)
                _other = torch.argsort(_je, descending=True)[
                    :int(os.environ.get("DKV_PROBE_OTHER_RES", "128"))]
                if _probe == "K":
                    fact_positions_K, fact_positions_V = _all_rows, _other
                else:
                    fact_positions_K, fact_positions_V = _other, _all_rows
            # Hybrid store (DKV_KEY_QUANT): keys live in the pool's per-channel
            # codes, so residual selection is unchanged -- one index set, the
            # worst joint rows, kept exact for both K and V (and read by the
            # router). The earlier measurement-only form, which wrote every key
            # as a residual, is gone with the packed store.
            if os.environ.get("DKV_DBG_PROBE") == "1" and i == 0:
                print(f"[DKV PROBE] T_active={T_active} n_max={n_max_residual} "
                      f"cap={_res_cap} force_exact={_force_exact} "
                      f"K_rows={int(fact_positions_K.numel())} "
                      f"V_rows={int(fact_positions_V.numel())}", flush=True)

            # ── DKV_DBG_RESIDUAL_TOKEN=<absolute token index> ────────────────
            # Diagnostic only. For the block that actually CONTAINS that token,
            # report whether it won a residual slot and what the surrounding rows
            # decode to. "Recall failed" cannot distinguish a token that was never
            # selected from one selected at the wrong OFFSET, and those have
            # different fixes; this prints the offset arithmetic directly.
            #
            # The row index is the arithmetic under suspicion: residual positions
            # index DELTA rows, where row j is token_indices[1 + j] because the
            # anchor occupies block-local slot 0 and active_k is k[..., 1:]. A
            # consumer that forgets that +1 loses exactly one token at the edge.
            _dbg_tok = os.environ.get("DKV_DBG_RESIDUAL_TOKEN")
            if _dbg_tok:
                try:
                    _t = int(_dbg_tok)
                    _tis = list(getattr(block, "token_indices", []) or [])
                    if _tis and _tis[0] <= _t <= _tis[-1]:
                        _row = _t - _tis[0] - 1        # delta row for that token
                        _sel = sorted(int(x) for x in fact_positions_K.tolist())
                        _tokm = getattr(manager, "tokenizer", None)
                        _dec = "?"
                        if _tokm is not None and block_token_ids:
                            _lo, _hi = max(0, _row - 3), min(len(block_token_ids), _row + 5)
                            _dec = repr([_tokm.decode([block_token_ids[z]])
                                         for z in range(_lo, _hi)])
                        print(f"[RES-TRACE] anchor={getattr(block, 'anchor_idx', '?')} "
                              f"tok={_t} row={_row} T_active={T_active} "
                              f"len(token_indices)={len(_tis)} "
                              f"n_sel={len(_sel)} row_selected={_row in _sel} "
                              f"neighbours_selected="
                              f"{[z for z in _sel if abs(z - _row) <= 4]} "
                              f"rows[-3:+5]={_dec}", flush=True)
                except Exception:                                    # noqa: BLE001
                    pass

            if _fast_res:                    # decided in the batched pass after the loop
                fact_positions_K = fact_positions_V = None
                residual_K_vals = None
            elif fact_positions_K.numel() > 0:
                # DKV_RESIDUAL_EXACT_KEYS — must match compress_lowrank's form
                # EXACTLY (see the long comment there). The decode kernel decides
                # add-vs-REPLACE from the same env var, so if this path kept the
                # correction form while that one stored the anchor-relative
                # delta, blocks compressed here would have their scores REPLACED
                # by a wrong value -- strictly worse than not enabling the mode
                # at all. That mixed-semantics state is exactly what regressed
                # when only compress_lowrank was converted.
                if _exact_keys_enabled(gpu_device):
                    residual_K_vals = delta_K[fact_positions_K].to(torch.float16).to(gpu_device)
                    # Single index set for both halves, as MLX does — see the
                    # matching note in compress_lowrank. (The diagnostic probe
                    # sets the two sets apart on purpose.)
                    if os.environ.get("DKV_PROBE_EXACT_SIDE", "") not in ("K", "V"):
                        fact_positions_V = fact_positions_K
                else:
                    residual_K_vals = (delta_K - recon_K_for_res)[fact_positions_K].to(torch.float16).to(gpu_device)
                fact_positions_K = fact_positions_K.to(torch.int16).to(gpu_device)
            else:
                fact_positions_K = None
                residual_K_vals = None
                if _exact_keys_enabled(gpu_device):
                    fact_positions_V = fact_positions_V[:0]

            if fact_positions_V is None:
                residual_V_vals = None
            elif fact_positions_V.numel() > 0:
                if _exact_keys_enabled(gpu_device):
                    residual_V_vals = delta_V[fact_positions_V].to(torch.float16).to(gpu_device)
                else:
                    residual_V_vals = (delta_V - recon_V_for_res)[fact_positions_V].to(torch.float16).to(gpu_device)
                fact_positions_V = fact_positions_V.to(torch.int16).to(gpu_device)
            else:
                fact_positions_V = None
                residual_V_vals = None

        block.residual_K_positions = fact_positions_K
        block.residual_K_values = residual_K_vals
        block.residual_V_positions = fact_positions_V
        block.residual_V_values = residual_V_vals
        _rk_pos.append(fact_positions_K); _rk_val.append(residual_K_vals)
        _rv_pos.append(fact_positions_V); _rv_val.append(residual_V_vals)

    # ── One batched pool write (replaces N per-block write_block calls) ──
    # The per-block write_block used to launch ~15 kernels each (int8 U quant,
    # V split, anchor/scale/residual writes, SRL descriptor) — ~2,352 calls per
    # 13K prefill.  Here every block in the call is scattered at once.  Reuses
    # U_masked / V_masked (already built for the recon; columns ≥ each block's
    # dynamic rank are zeroed, exactly what the per-block path leaves in the
    # slot), so the pool bytes are bit-identical — proven by
    # test_write_blocks_batched_parity + test_compress_gpu_smoke.
    # Dead from here on (the per-block residual loop above was their last
    # reader); released before the pool write, this call's memory peak.
    recon_all = recon_K_all = recon_V_all = recon_K = recon_V = None
    stacked_k = None

    if pool is not None:
        _pool_rank = pool.U.shape[2]
        _need_alloc = [b for b in blocks_list if getattr(b, 'pool_idx', None) is None]
        if _need_alloc:
            _slots = pool.allocate_blocks(len(_need_alloc))
            for _b, _s in zip(_need_alloc, _slots):
                _b.pool_idx = _s
        for _b in blocks_list:
            _b.pool = pool

        _N = len(blocks_list)
        _max_res = pool.max_residual_tokens
        if _fast_res:
            _rk_pos_pad, _rk_val_pad, _rv_val_pad = _batched_residual_rows(
                _joint_all_gpu, _f_order, _f_gpu_sel, _f_filter, _f_boost, _f_aw,
                error_K_all, error_V_all, delta_K_all, delta_V_all, _max_res,
                heads, head_dim, _cov_frac_batch, rel_error_K_all.dtype, gpu_device)
            _rv_pos_pad = _rk_pos_pad    # one index set for both halves (exact residuals)
        else:
            _rk_pos_pad = torch.full((_N, _max_res), -1, device=gpu_device, dtype=torch.int16)
            _rk_val_pad = torch.zeros((_N, _max_res, heads, head_dim), device=gpu_device, dtype=torch.float16)
            _rv_pos_pad = torch.full((_N, _max_res), -1, device=gpu_device, dtype=torch.int16)
            _rv_val_pad = torch.zeros((_N, _max_res, heads, head_dim), device=gpu_device, dtype=torch.float16)
        for _i in (range(0) if _fast_res else range(_N)):
            _fp = _rk_pos[_i]
            if _fp is not None and _fp.numel() > 0:
                _n = min(int(_fp.numel()), _max_res)
                _rk_pos_pad[_i, :_n] = _fp[:_n]
                _rk_val_pad[_i, :_n] = _rk_val[_i][:_n].view(_n, heads, head_dim)
            _fpv = _rv_pos[_i]
            if _fpv is not None and _fpv.numel() > 0:
                _n = min(int(_fpv.numel()), _max_res)
                _rv_pos_pad[_i, :_n] = _fpv[:_n]
                _rv_val_pad[_i, :_n] = _rv_val[_i][:_n].view(_n, heads, head_dim)

        # ── DKV_ROUTE_TRACE — is the ANCHOR ITSELF different this generation? ──
        #
        # The route trace showed the same logical block (same layer, same
        # anchor_idx), resolving to the SAME slot, reading back a different
        # |anchors_K| on repeat 2 of an identical prompt. tests/
        # test_pool_recycle_aliasing.py then proved the pool stores faithfully:
        # allocate/free/grow and both write paths (including batched writes into
        # LIFO-recycled non-monotonic slots) all keep each block's bytes in its
        # own slot. So storage is innocent and the value HANDED to it must
        # already differ.
        #
        # This is the last place that value exists before it becomes pool bytes.
        # Keyed on (layer_idx, anchor_idx) -- anchor_idx alone repeats across
        # layers and would compare unrelated blocks. Reports only MISMATCHES,
        # so a clean run is silent and a divergent one names the exact block.
        #
        # If this fires, the anchor is being COMPUTED differently on the second
        # generation and the defect is in prefill, not in the KV store. If it
        # stays silent while the router still reads a changed |anc|, the change
        # happens between this write and that read.
        if os.environ.get("DKV_ROUTE_TRACE", "0") == "1":
            global _ANCHOR_FP, _ANCHOR_FP_SHOWN, _ANCHOR_FP_CASE
            try:
                # THE CASE MUST BE PART OF THE KEY. The first version keyed only
                # (layer_idx, anchor_idx) and compared GLOBALLY across the whole
                # suite, so 2k@depth0.0's block at (layer 3, anchor 257) was
                # compared against 2k@depth0.5's -- a DIFFERENT PROMPT, which of
                # course has different keys at the same position. Every line it
                # printed was a false positive, and the line cap was exhausted
                # inside that burst so it never reached the within-case repeats
                # it exists to compare.
                #
                # DKV_ROUTE_TRACE_TOKEN is set by the validator once per case and
                # is identical across that case's repeats, so it is exactly the
                # discriminator needed: same value => same prompt => the anchor
                # for a given (layer, anchor_idx) MUST be identical.
                _case = os.environ.get("DKV_ROUTE_TRACE_TOKEN", "?")
                if _case != _ANCHOR_FP_CASE:
                    _ANCHOR_FP_CASE = _case
                    _ANCHOR_FP = {}          # new prompt: nothing to compare to
                    _ANCHOR_FP_SHOWN = 0     # budget is per case, not per suite
                _ak = torch.stack([b.anchor_kv[0, 0] for b in blocks_list], dim=0)
                _nrm = _ak.float().flatten(1).norm(dim=1).tolist()
                # WRITE-SIDE MAP for the block under trace, printed
                # UNCONDITIONALLY. Comparing norms alone cannot see the failure
                # actually present: at 8k@depth0.0 the needle is at token 9, so
                # its anchor is TOKEN 0, whose key is causal over a single token
                # and therefore deterministic at every layer -- yet the router
                # reads layer 7 / slot 31 as 34.1113, 32.7502 and 36.5400 on the
                # three repeats, and 36.5400 is layer 11's repeat-1 value. A
                # deterministic key cannot change, so the value written is right
                # and the SLOT it is read back from is wrong. A norm comparison
                # is silent on exactly that, because the norm it stored matches.
                #
                # So record what this side actually believes: (layer, anchor) ->
                # slot, at the moment of the write. The ROUTE TRACE prints the
                # same triple at read time. Disagreement between them is a
                # metadata/slot mapping bug; agreement with a changed |anc| means
                # the slot was overwritten after this write.
                #
                # Printing unconditionally also supplies COVERAGE: no WRITE MAP
                # line for a case means this compress path never ran there, and
                # the fingerprint's silence would have meant nothing. That
                # distinction is the one this investigation keeps paying for.
                _tt = None
                try:
                    _tt = int(_case)
                except (TypeError, ValueError):
                    pass
                for _b, _n in zip(blocks_list, _nrm):
                    _lay = getattr(_b, "layer_idx", None)
                    _a = int(_b.anchor_idx)
                    if (_tt is not None and _a <= _tt < _a + T_active + 1
                            and _ANCHOR_FP_SHOWN < 24):
                        _ANCHOR_FP_SHOWN += 1
                        print(f"[DKV] WRITE MAP case={_case} layer={_lay} "
                              f"anchor={_a} slot={_b.pool_idx} "
                              f"|anc|={_n:.4f} T={T_active}", flush=True)
                    _ANCHOR_FP[(_lay, _a)] = (_n, _b.pool_idx)
            except Exception as _fe:                             # noqa: BLE001
                if _ANCHOR_FP_SHOWN < 1:
                    _ANCHOR_FP_SHOWN += 1
                    print(f"[DKV] ANCHOR FP failed: {_fe}", flush=True)

        pool.write_blocks_batched(
            pool_indices=_h2d([b.pool_idx for b in blocks_list], torch.long, gpu_device),
            pool_indices_cpu=[b.pool_idx for b in blocks_list],
            U=U_masked[:, :, :_pool_rank].contiguous(),
            V=V_masked[:, :_pool_rank, :].contiguous(),
            anchor_K=torch.stack([b.anchor_kv[0, 0] for b in blocks_list], dim=0),
            anchor_V=torch.stack([b.anchor_kv[0, 1] for b in blocks_list], dim=0),
            scales=_h2d([float(getattr(b, 'scale', 1.0)) for b in blocks_list], torch.get_default_dtype(), gpu_device),
            seq_len=T_active,
            res_K_positions=_rk_pos_pad, res_K_values=_rk_val_pad,
            res_V_positions=_rv_pos_pad, res_V_values=_rv_val_pad,
            # Shared-basis grouping is keyed by layer: a block only searches
            # bases founded by blocks of the same layer. Cross-layer subspaces
            # are unrelated and the exact energy test would reject them anyway
            # -- this just keeps the search small. Ignored when the feature is
            # off. Every block in a compress batch belongs to one layer.
            layer_idx=_batch_layer_idx(blocks_list),
            basis_rows=_basis_rows,
            # Hybrid store: the exact anchor-relative keys of every token; the
            # pool keeps them per-channel quantized (None when the store is off).
            key_deltas=(delta_K_all.reshape(N_blocks, T_active, pool.V_KV.shape[3],
                                            pool.V_KV.shape[4])
                        if _ph(pool, "keys") else None),
            # Codes store: the exact values AS THEY ARE, not anchor-relative:
            # a per-token quantizer's range is the row's own, and subtracting
            # an outlier anchor widens every row's range to the anchor's
            # (Qwen2.5-7B: attention-output error 10x KIVI-4's). Values carry
            # no RoPE, so the anchor frame buys nothing for them.
            values=(flat_batch[:, :, half_d:].float().reshape(
                        N_blocks, T_active, pool.V_KV.shape[3], pool.V_KV.shape[4])
                    if _ph(pool, "values") else None),
        )
        if _key_boxes is not None:
            from native_core.srl.key_box import record as _kb_record
            _kb_record(pool, blocks_list, _key_boxes)
        # Clear local GPU tensors on blocks to prevent VRAM leak.
        for _b in blocks_list:
            _b.U = None
            _b.V = None
            _b.residual_K_positions = None
            _b.residual_K_values = None
            _b.residual_V_positions = None
            _b.residual_V_values = None

    if manager is not None and getattr(manager, "_streaming_mgr", None) is not None:
        for _b in blocks_list:
            manager._streaming_mgr.update_metadata_state(_b.session_id, _b.layer_idx, _b)

    return True


def reconstruct_batch_U(pool, idx: torch.Tensor) -> torch.Tensor:
    """
    Reconstruct U of shape [N, max_seq_len, rank] from stratified components:
    pool.U_sem [n_blocks, max_seq_len // 2, rank]
    pool.U_sem_scale [n_blocks, rank]
    pool.U_fact [n_blocks, max_seq_len, rank]
    pool.n_semantic [n_blocks]
    Falls back to pool.U and pool.U_scale if stratified components are not present/used.
    """
    N = idx.shape[0]
    device = pool.device
    dtype = pool.dtype
    
    max_seq_len = pool.U.shape[1]
    rank = pool.U.shape[2]
    
    U_recon = torch.zeros((N, max_seq_len, rank), device=device, dtype=dtype)
    
    idx_list = idx.tolist() if hasattr(idx, 'tolist') else list(idx)
    for i, pool_idx in enumerate(idx_list):
        n_sem = (int(pool.n_semantic[pool_idx].item())
                 if getattr(pool, "n_semantic", None) is not None else 0)
        seq_len = int(pool.seq_lens[pool_idx].item())
        
        # If stratified quantization is not used (n_sem == 0), fallback to standard pool.U
        if n_sem == 0:
            scale_val = pool.U_scale[pool_idx].to(dtype)
            U_recon[i] = pool.U[pool_idx].to(dtype) * scale_val.view(1, 1)
            continue
            
        # 1. Unpack semantic part
        half_seq = (seq_len + 1) // 2
        packed_sem = pool.U_sem[pool_idx, :half_seq, :n_sem]
        scale_sem = pool.U_sem_scale[pool_idx, :n_sem]
        U_sem = unpack_int4(packed_sem, scale_sem, seq_len).to(dtype)
        U_recon[i, :seq_len, :n_sem] = U_sem
        
        # 2. Copy factual part
        n_fact = rank - n_sem
        if n_fact > 0:
            U_fact = pool.U_fact[pool_idx, :seq_len, :n_fact]
            U_recon[i, :seq_len, n_sem:n_sem+n_fact] = U_fact.to(dtype)
            
    return U_recon


def compress_lowrank_batch(
    deltas: torch.Tensor,  # [B, n, d]
    rank: int,
):
    """
    Compress a batch of [n, feat_dim] float32 delta matrices to rank-r approximations.
    Uses batched Randomized SVD (rSVD) for maximum efficiency on CPU/GPU.
    """
    assert deltas.dim() == 3
    B, n, d = deltas.shape
    rank = min(rank, n, d)
    device = deltas.device
    
    # Perform operations on CPU if not CUDA to avoid syncs
    deltas_cpu = deltas.cpu() if device.type != "cpu" else deltas

    # ── V-side rebalancing for the joint K|V SVD (MLX parity: DKV_V_SCALE) ──
    # Same reasoning/formula as compress_lowrank and _compress_layer_blocks_gpu_inner:
    # scale V up before the SVD only (per batch item), divide the gain back out
    # of the V half of Vh afterward so the returned factors reconstruct
    # original-space V — this function's contract (raw SVD factors, no residual
    # logic) is unchanged for callers. Default ON; DKV_V_SCALE=0 to disable.
    half_d = d // 2
    v_scale_on = os.environ.get("DKV_V_SCALE", "1") != "0"
    v_gain = None
    if v_scale_on:
        eK = (deltas_cpu[:, :, :half_d].float() ** 2).sum(dim=(1, 2))  # [B]
        eV = (deltas_cpu[:, :, half_d:].float() ** 2).sum(dim=(1, 2))  # [B]
        v_gain = torch.sqrt(eK / eV.clamp(min=1e-12)).clamp(1.0, 10000.0)  # [B]
        deltas_for_svd = torch.cat([
            deltas_cpu[:, :, :half_d],
            deltas_cpu[:, :, half_d:] * v_gain.view(B, 1, 1),
        ], dim=2)
    else:
        deltas_for_svd = deltas_cpu

    # Compute scale per batch item
    scale = deltas_for_svd.abs().view(B, -1).max(dim=-1).values  # [B]
    scale = torch.clamp(scale, min=1e-9)

    x = deltas_for_svd / scale.view(B, 1, 1)
    x = torch.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
    
    # Batched Randomized SVD
    svd_success = False
    U, S, Vh = None, None, None
    
    try:
        n_oversamples = 5
        n_iter = 2
        r_proj = min(rank + n_oversamples, n, d)
        
        # 1. Generate random Gaussian projection matrix
        Omega = _rsvd_omega(d, r_proj, dtype=torch.float32, device=x.device)
        
        # 2. Form sample matrix Y with power iterations
        # x @ Omega: [B, n, d] @ [d, r_proj] -> [B, n, r_proj]
        Y = torch.matmul(x, Omega)
        for _ in range(n_iter):
            Y = torch.matmul(x, torch.matmul(x.transpose(1, 2), Y))
            
        # 3. Orthogonalize Y
        Q, _ = torch.linalg.qr(Y, mode="reduced") # [B, n, r_proj]
        
        # 4. Project original matrix onto low-rank subspace Q
        B_mat = torch.matmul(Q.transpose(1, 2), x)

        # 5. Decompose the much smaller matrix B_mat (MLX/GPU-batched-path
        # parity: DKV_COMPRESS_GRAM_SVD). Default ON, same batched Gram-eigh
        # trick as _compress_layer_blocks_gpu_inner (A/B-validated there,
        # numerically equivalent to the exact SVD). Falls through on failure.
        _gram_ok = False
        if os.environ.get("DKV_COMPRESS_GRAM_SVD", "1") != "0":
            try:
                G = torch.matmul(B_mat, B_mat.transpose(1, 2))      # [B, r, r]
                evals, evecs = torch.linalg.eigh(G)                 # ascending
                evals = evals.flip(-1).clamp(min=0.0)               # descending S^2
                U_b = evecs.flip(-1)                                # [B, r, r]
                S = evals.sqrt()                                    # [B, r] desc
                Vh = torch.matmul(U_b.transpose(1, 2), B_mat) / S.clamp(min=1e-8).unsqueeze(-1)
                _gram_ok = True
            except Exception as _ge:
                print(f"[DKV rSVD] Gram eigh path failed ({_ge}); using exact SVD.")
        if not _gram_ok:
            U_b, S, Vh = torch.linalg.svd(B_mat, full_matrices=False)
        U = torch.matmul(Q, U_b)
        svd_success = True
    except Exception:
        # Fallback to standard SVD
        pass
        
    if not svd_success:
        try:
            U, S, Vh = torch.linalg.svd(x, full_matrices=False)
        except Exception:
            # Complete failure fallback
            U = torch.zeros((B, n, rank), dtype=torch.float32, device=device)
            S = torch.zeros((B, rank), dtype=torch.float32, device=device)
            Vh = torch.zeros((B, rank, d), dtype=torch.float32, device=device)

    # Undo the V-side rebalancing on the FACTOR: divide Vh's V columns by the
    # same per-batch-item gain so downstream reconstruction (U @ Vh) is in
    # original space, matching what a caller that never knew about v_gain expects.
    if v_gain is not None:
        vg = v_gain.view(B, 1, 1).to(Vh.dtype)
        Vh = torch.cat([Vh[:, :, :half_d], Vh[:, :, half_d:] / vg], dim=2)

    return U, S, Vh, scale
