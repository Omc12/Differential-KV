"""The decode router in three Triton launches (DKV_ROUTE_FUSED, default on).

route_blocks_relevance on the default path (residual router, exact keys,
edge propagation, adaptive block count) ran ~25 small PyTorch launches per
layer per decode token plus one host sync: gather the anchors and the
residual codes of every candidate block (the codec rows of each block whole),
dequantize, fold the anchor in, rotate, two bmm's, masks and maxes, the NxN
anchor graph, the key-moment estimate (three bmm's), then select_adaptive's
softmax / topk / sort / cumsum chain. At ~23 us of host time per launch that
was ~0.6 ms per layer, ~16 ms of a 78 ms token (Qwen2.5-1.5B, 32k, RTX 4070
SUPER), while the GPU work itself is a few microseconds.

Here the same arithmetic runs as

    _route_score_kernel   one program per candidate block: anchor and residual
                          rows read straight from the key codes, folded,
                          rotated, scored against every query head (max over
                          heads and rows), and the key-moment estimate
    _route_edge_kernel    one program per block: the anchor-cosine propagation
    _route_select_kernel  one program: select_adaptive (share, floor top-k,
                          growth by estimated share, best-first order)

and one host read of the selected count (the same single sync as before).

The 16-bit roundings of the PyTorch path are reproduced: decoded residuals,
the anchor fold and every RoPE product and sum are rounded to the pool dtype
exactly where the tensors were, and the dots accumulate in fp32 from the same
rounded operands. Only the summation order differs (fp32 rounding, ~1e-7
relative), so the selected set is the same except at exact score ties.
tests/test_route_fused.py checks it against the PyTorch path.

Covered: decode (one query row), the residual router with anchor-relative
exact keys on a codes store (KIVI layout keys), full-width RoPE, "max" scores
and heads, adaptive growth with moments recorded, no top-p, no explicit
DKV_TOPK_BLOCKS. Anything else takes the PyTorch path unchanged
(eligible() says why). DKV_ROUTE_FUSED=0 restores it everywhere.
"""
from __future__ import annotations

import math
import os
from typing import Optional

import torch

try:
    import triton
    import triton.language as tl
    _HAVE_TRITON = True
except Exception:                                                # noqa: BLE001
    _HAVE_TRITON = False

_MAX_BLOCKS = 4096
_WARNED = False


def fused_routing_enabled() -> bool:
    return _HAVE_TRITON and os.environ.get("DKV_ROUTE_FUSED", "1") != "0"


if _HAVE_TRITON:
    # Rounding to the pool dtype has to be opaque to the compiler: written as
    # x.to(fp16).to(fp32), LLVM folds fptrunc(fmul(fpext a, fpext b)) into a
    # 16-bit multiply and contracts it with the following add into an FMA, so
    # the product is never rounded (1-ulp differences in ~6% of the rotated
    # values). PTX cvt / mul.rn in inline asm cannot be folded or contracted.
    @triton.jit
    def _r16(x, KT: tl.constexpr):
        if KT == tl.bfloat16:
            y = tl.inline_asm_elementwise("cvt.rn.bf16.f32 $0, $1;", "=h,f", [x],
                                          dtype=tl.bfloat16, is_pure=True, pack=1)
        else:
            y = tl.inline_asm_elementwise("cvt.rn.f16.f32 $0, $1;", "=h,f", [x],
                                          dtype=tl.float16, is_pure=True, pack=1)
        return y.to(tl.float32)

    @triton.jit
    def _mul_rn(a, b):
        """a * b rounded on its own (never contracted into an FMA)."""
        return tl.inline_asm_elementwise("mul.rn.f32 $0, $1, $2;", "=f,f,f", [a, b],
                                         dtype=tl.float32, is_pure=True, pack=1)

    @triton.jit
    def _route_score_kernel(
            Q, SLOTS, APOS, ANCH, RPOS, KQ, KS, KZ, COS, SIN,
            MN, MX, MU, VAR, LOGN, BVALID, MVALID,
            REL, EST, OK, AROT,
            scale, half_s2, N, T, R, CAP, HKV, GPK,
            s_q, s_an_s, s_an_h, s_rp_s,
            s_kq_s, s_kq_t, s_kq_h, s_ks_s, s_ks_g, s_ks_h, s_cos,
            s_bx_s, s_bx_h, s_var_s, s_var_h,
            QIDX, s_ql,
            D: tl.constexpr, HALF: tl.constexpr, RB: tl.constexpr,
            BITS: tl.constexpr, GROUP: tl.constexpr, BATCHED: tl.constexpr):
        n = tl.program_id(0)
        if BATCHED:                       # one query row per layer; QIDX names this block's
            Q = Q + tl.load(QIDX + n).to(tl.int64) * s_ql
        KT = ANCH.dtype.element_ty
        slot = tl.load(SLOTS + n).to(tl.int64)
        apos = tl.load(APOS + n).to(tl.int64)
        apos_c = tl.minimum(tl.maximum(apos, 0), T - 1)
        d = tl.arange(0, HALF)
        c1 = _r16(tl.load(COS + apos_c * s_cos + d).to(tl.float32), KT)
        c2 = _r16(tl.load(COS + apos_c * s_cos + HALF + d).to(tl.float32), KT)
        n1 = _r16(tl.load(SIN + apos_c * s_cos + d).to(tl.float32), KT)
        n2 = _r16(tl.load(SIN + apos_c * s_cos + HALF + d).to(tl.float32), KT)
        PER: tl.constexpr = 8 // BITS
        MASK: tl.constexpr = (1 << BITS) - 1
        ch1 = d
        ch2 = d + HALF
        # key boxes and moments (key_box.KeyBoxTable._idx: out-of-range -> slot 0, invalid)
        inb = slot < CAP
        sc = tl.where(inb, slot, 0)
        ok = inb & (tl.load(BVALID + sc) != 0) & (tl.load(MVALID + sc) != 0)
        lnv = tl.load(LOGN + sc).to(tl.float32)
        best = -float("inf")
        for h in range(HKV):
            a1 = tl.load(ANCH + slot * s_an_s + h * s_an_h + ch1).to(tl.float32)
            a2 = tl.load(ANCH + slot * s_an_s + h * s_an_h + ch2).to(tl.float32)
            # _rope_partial in the pool dtype: x*cos + cat(-x2, x1)*sin, each op rounded
            ar1 = _r16(_r16(a1 * c1, KT) + _r16(-a2 * n1, KT), KT)
            ar2 = _r16(_r16(a2 * c2, KT) + _r16(a1 * n2, KT), KT)
            tl.store(AROT + (n * HKV + h) * D + ch1, ar1.to(KT))
            tl.store(AROT + (n * HKV + h) * D + ch2, ar2.to(KT))
            bb = sc * s_bx_s + h * s_bx_h
            mn1 = tl.load(MN + bb + ch1).to(tl.float32)
            mn2 = tl.load(MN + bb + ch2).to(tl.float32)
            mx1 = tl.load(MX + bb + ch1).to(tl.float32)
            mx2 = tl.load(MX + bb + ch2).to(tl.float32)
            mid1 = (mx1 + mn1) * 0.5
            mid2 = (mx2 + mn2) * 0.5
            hf1 = (mx1 - mn1) * 0.5
            hf2 = (mx2 - mn2) * 0.5
            mu1 = tl.load(MU + bb + ch1).to(tl.float32)
            mu2 = tl.load(MU + bb + ch2).to(tl.float32)
            vb = sc * s_var_s + h * s_var_h
            va1 = tl.load(VAR + vb + ch1).to(tl.float32)
            va2 = tl.load(VAR + vb + ch2).to(tl.float32)
            for g in range(GPK):
                qh = h * GPK + g
                q1 = tl.load(Q + qh * s_q + ch1).to(tl.float32)
                q2 = tl.load(Q + qh * s_q + ch2).to(tl.float32)
                sa = (tl.sum(q1 * ar1, 0) + tl.sum(q2 * ar2, 0)) * scale
                best = tl.maximum(best, sa)
                ub = (tl.sum(q1 * mid1, 0) + tl.sum(q2 * mid2, 0)
                      + tl.sum(tl.abs(q1) * hf1, 0) + tl.sum(tl.abs(q2) * hf2, 0))
                lin = tl.sum(q1 * mu1, 0) + tl.sum(q2 * mu2, 0)
                quad = tl.sum(q1 * q1 * va1, 0) + tl.sum(q2 * q2 * va2, 0)
                lo = lnv + scale * lin
                est = tl.minimum(tl.maximum(lo + half_s2 * quad, lo), lnv + scale * ub)
                tl.store(EST + qh * N + n, est)
            for r0 in range(0, R, RB):
                r = r0 + tl.arange(0, RB)
                rm = r < R
                rp = tl.load(RPOS + slot * s_rp_s + r, mask=rm, other=-1).to(tl.int64)
                rv = rm & (rp >= 0)
                rpc = tl.maximum(rp, 0)
                grp = rpc // GROUP
                kb = KQ + slot * s_kq_s + rpc[:, None] * s_kq_t + h * s_kq_h
                b1 = tl.load(kb + (ch1 // PER)[None, :]).to(tl.int32)
                b2 = tl.load(kb + (ch2 // PER)[None, :]).to(tl.int32)
                q1c = ((b1 >> ((ch1 % PER) * BITS)[None, :]) & MASK).to(tl.float32)
                q2c = ((b2 >> ((ch2 % PER) * BITS)[None, :]) & MASK).to(tl.float32)
                sb = slot * s_ks_s + grp[:, None] * s_ks_g + h * s_ks_h
                v1 = _mul_rn(q1c, tl.load(KS + sb + ch1[None, :]).to(tl.float32)) \
                    + tl.load(KZ + sb + ch1[None, :]).to(tl.float32)
                v2 = _mul_rn(q2c, tl.load(KS + sb + ch2[None, :]).to(tl.float32)) \
                    + tl.load(KZ + sb + ch2[None, :]).to(tl.float32)
                v1 = tl.where(rv[:, None], _r16(v1, KT), 0.0)
                v2 = tl.where(rv[:, None], _r16(v2, KT), 0.0)
                k1 = _r16(v1 + a1[None, :], KT)                 # exact key = anchor + delta
                k2 = _r16(v2 + a2[None, :], KT)
                p = tl.minimum(tl.maximum(apos + 1 + rpc, 0), T - 1)
                cr1 = _r16(tl.load(COS + p[:, None] * s_cos + ch1[None, :]).to(tl.float32), KT)
                cr2 = _r16(tl.load(COS + p[:, None] * s_cos + ch2[None, :]).to(tl.float32), KT)
                sr1 = _r16(tl.load(SIN + p[:, None] * s_cos + ch1[None, :]).to(tl.float32), KT)
                sr2 = _r16(tl.load(SIN + p[:, None] * s_cos + ch2[None, :]).to(tl.float32), KT)
                kr1 = _r16(_r16(k1 * cr1, KT) + _r16(-k2 * sr1, KT), KT)
                kr2 = _r16(_r16(k2 * cr2, KT) + _r16(k1 * sr2, KT), KT)
                for g in range(GPK):
                    qh = h * GPK + g
                    q1 = tl.load(Q + qh * s_q + ch1).to(tl.float32)
                    q2 = tl.load(Q + qh * s_q + ch2).to(tl.float32)
                    s = (tl.sum(q1[None, :] * kr1, 1) + tl.sum(q2[None, :] * kr2, 1)) * scale
                    s = tl.where(rv, s, -float("inf"))
                    best = tl.maximum(best, tl.max(s, 0))
        tl.store(REL + n, best)
        tl.store(OK + n, ok.to(tl.int8))

    @triton.jit
    def _route_edge_kernel(AROT, REL, OUT, N, F, beta, SEGS, SEGN, SEGB,
                           BJ: tl.constexpr, BF: tl.constexpr, BATCHED: tl.constexpr):
        i = tl.program_id(0)
        st = 0
        if BATCHED:                       # this block's layer: [st, st + N), its own beta
            st = tl.load(SEGS + i)
            N = tl.load(SEGN + i)
            beta = tl.load(SEGB + i)
        f = tl.arange(0, BF)
        ni2 = 0.0
        for f0 in range(0, F, BF):
            a = tl.load(AROT + i * F + f0 + f, mask=f0 + f < F, other=0.0).to(tl.float32)
            ni2 += tl.sum(a * a, 0)
        ni = tl.sqrt(ni2) + 1e-6
        rs = 0.0
        pr = 0.0
        for j0 in range(0, N, BJ):
            jl = j0 + tl.arange(0, BJ)
            jm = jl < N
            j = st + jl
            dot = tl.zeros([BJ], dtype=tl.float32)
            nj2 = tl.zeros([BJ], dtype=tl.float32)
            for f0 in range(0, F, BF):
                fm = f0 + f < F
                a = tl.load(AROT + i * F + f0 + f, mask=fm, other=0.0).to(tl.float32)
                b = tl.load(AROT + j[:, None] * F + f0 + f[None, :],
                            mask=jm[:, None] & fm[None, :], other=0.0).to(tl.float32)
                dot += tl.sum(b * a[None, :], 1)
                nj2 += tl.sum(b * b, 1)
            c = dot / (ni * (tl.sqrt(nj2) + 1e-6))
            c = tl.where(j == i, c - 1.0, c)
            c = tl.where(jm, tl.maximum(c, 0.0), 0.0)
            rj = tl.load(REL + j, mask=jm, other=0.0)
            rs += tl.sum(c, 0)
            pr += tl.sum(c * rj, 0)
        if BATCHED:
            out = tl.where(beta > 0.0, tl.load(REL + i) + beta * (pr / (rs + 1e-6)), tl.load(REL + i))
            tl.store(OUT + i, out)
        else:
            tl.store(OUT + i, tl.load(REL + i) + beta * (pr / (rs + 1e-6)))

    @triton.jit
    def _route_select_kernel(EST, OK, REL, SLOTS, SCR, OUT, OUTPOS, NSEL, EXCL,
                             N, RQ, k_floor, kmax, P, BN: tl.constexpr, BJ: tl.constexpr,
                             HAS_EXCL: tl.constexpr,
                             OFFS, NS, KFS, KMS, ESTRIDE, BATCHED: tl.constexpr):
        off = 0
        if BATCHED:                       # program = one layer's segment [off, off + N)
            pid = tl.program_id(0)
            off = tl.load(OFFS + pid)
            N = tl.load(NS + pid)
            k_floor = tl.load(KFS + pid)
            kmax = tl.load(KMS + pid)
            EST = EST + off
            OK = OK + off
            REL = REL + off
            SLOTS = SLOTS + off
            EXCL = EXCL + off
            OUT = OUT + off
            OUTPOS = OUTPOS + off
            NSEL = NSEL + pid
            SCR = SCR + pid * 3 * BN
        else:
            ESTRIDE = N
        n = tl.arange(0, BN)
        nm = n < N
        ok = (tl.load(OK + n, mask=nm, other=0) != 0) & nm
        # share = softmax over blocks per query row (moments-less blocks -inf), mean over rows
        share = tl.zeros([BN], dtype=tl.float32)
        for r in range(RQ):
            e = tl.load(EST + r * ESTRIDE + n, mask=nm, other=-float("inf"))
            e = tl.where(ok, e, -float("inf"))
            m = tl.max(e, 0)
            ex = tl.where(ok, tl.exp(e - m), 0.0)
            ssum = tl.sum(ex, 0)
            share += tl.where(m > -float("inf"), ex / ssum, 0.0)
        share = share / RQ
        rel = tl.load(REL + n, mask=nm, other=0.0)
        isnan = rel != rel
        fin = (~isnan) & (tl.abs(rel) < float("inf"))
        forced = ((~ok) | (~fin)) & nm
        bv = tl.where(isnan, 0.0, rel)
        bv = tl.where(bv == float("inf"), 1e30, bv)
        bv = tl.where(bv == -float("inf"), -3.4028234663852886e38, bv)
        tl.store(SCR + n, bv, mask=nm)
        tl.debug_barrier()
        rank_bv = tl.zeros([BN], dtype=tl.int32)
        for j0 in range(0, N, BJ):
            j = j0 + tl.arange(0, BJ)
            jm = j < N
            bj = tl.load(SCR + j, mask=jm, other=0.0)
            before = jm[None, :] & ((bj[None, :] > bv[:, None])
                                    | ((bj[None, :] == bv[:, None]) & (j[None, :] < n[:, None])))
            rank_bv += tl.sum(before.to(tl.int32), 1)
        floor = (rank_bv < tl.minimum(k_floor, N)) & nm
        keep = floor | forced
        covered = tl.sum(tl.where(keep, share, 0.0), 0)
        rest = tl.where(keep, -1.0, share)
        tl.store(SCR + BN + n, rest, mask=nm)
        tl.debug_barrier()
        rank_r = tl.zeros([BN], dtype=tl.int32)
        cum = tl.zeros([BN], dtype=tl.float32)
        for j0 in range(0, N, BJ):
            j = j0 + tl.arange(0, BJ)
            jm = j < N
            rj = tl.load(SCR + BN + j, mask=jm, other=-2.0)
            before = jm[None, :] & ((rj[None, :] > rest[:, None])
                                    | ((rj[None, :] == rest[:, None]) & (j[None, :] < n[:, None])))
            rank_r += tl.sum(before.to(tl.int32), 1)
            cum += tl.sum(tl.where(before, tl.maximum(rj[None, :], 0.0), 0.0), 1)
        nonkeep = nm & (~keep)
        cum = covered + cum + tl.maximum(rest, 0.0)              # the sorted cumsum at n's place
        n_keep = tl.sum(keep.to(tl.int32), 0)
        n_non = tl.sum(nonkeep.to(tl.int32), 0)
        total = covered + tl.sum(tl.where(nonkeep, share, 0.0), 0)
        count_lt = tl.sum((nonkeep & (cum < P)).to(tl.int32), 0) + tl.where(total < P, n_keep, 0)
        n_add = tl.where(covered >= P, 0, count_lt + 1)
        n_add = tl.minimum(tl.minimum(n_add, tl.maximum(kmax - n_keep, 0)), n_non)
        keep = keep | (nonkeep & (rank_r < n_add))
        # best first: forced, then the floor by box rank, then additions by share
        box_rank = (N - rank_bv).to(tl.float32) / N
        score = tl.where(forced, 4.0, tl.where(floor, 2.0 + box_rank, share))
        if HAS_EXCL:
            # the same selection, minus blocks the caller already reads (its held set):
            # only the NEW blocks are written, so the caller can append them as they are
            keep = keep & (tl.load(EXCL + n, mask=nm, other=0) == 0)
        score = tl.where(keep, score, -1.0)
        tl.store(SCR + 2 * BN + n, score, mask=nm)
        tl.debug_barrier()
        pos = tl.zeros([BN], dtype=tl.int32)
        for j0 in range(0, N, BJ):
            j = j0 + tl.arange(0, BJ)
            jm = j < N
            sj = tl.load(SCR + 2 * BN + j, mask=jm, other=-2.0)
            before = jm[None, :] & ((sj[None, :] > score[:, None])
                                    | ((sj[None, :] == score[:, None]) & (j[None, :] < n[:, None])))
            pos += tl.sum(before.to(tl.int32), 1)
        slot = tl.load(SLOTS + n, mask=nm, other=0).to(tl.int32)
        tl.store(OUT + pos, slot, mask=keep)
        tl.store(OUTPOS + pos, (off + n).to(tl.int64), mask=keep)
        tl.store(NSEL, tl.sum(keep.to(tl.int32), 0))


def eligible(Q, pool, anchor_indices, cos, sin, kbt, N: int) -> Optional[str]:
    """None when the fused router covers this call, else the reason it does not."""
    if not Q.is_cuda or Q.dim() != 2:
        return "not a CUDA decode query"
    if N > _MAX_BLOCKS or N < 1:
        return f"{N} candidate blocks"
    if anchor_indices is None or cos is None or sin is None:
        return "no RoPE tables or anchors"
    D = Q.shape[-1]
    if cos.shape[-1] != D or D % 2 or (D // 2) & (D // 2 - 1):
        return "partial rotary or head_dim not a power of two"
    codec = getattr(pool, "codec", None)
    st = getattr(pool, "codec_state", None)
    if codec is None or not getattr(codec, "holds_keys", False) or st is None \
            or "kq_codes" not in st or getattr(codec, "key_bits", None) not in (2, 4, 8):
        return "keys not in KIVI-layout codes"
    if getattr(pool, "residual_K_positions", None) is None or getattr(pool, "anchors_K", None) is None:
        return "no residual positions"
    if kbt is None or kbt.mn is None or kbt.n_recorded == 0 or kbt.n_moments == 0:
        return "no key boxes / moments recorded"
    return None


def route_fused(Q, pool, block_indices, anchor_indices, cos, sin, scale: float, k_eff: int,
                kbt, edge_beta: float, P: float, kmax: int, R: int, exclude=None, async_out: bool = False):
    """-> (slots int32 [n_sel] best first, positions into the candidates [n_sel], relevance [N]).

    exclude: optional [N] bool/uint8 over the candidates; those blocks are left out of the
    output (the selection itself is unchanged). async_out: skip the host read of the count
    and return (slots [N], positions [N], count [1] on device, relevance); only the first
    count entries are valid."""
    dev = Q.device
    N = block_indices.numel()
    H, D = Q.shape
    anch = pool.anchors_K
    HKV = anch.shape[1]
    GPK = max(1, H // HKV)
    st = pool.codec_state
    kq, ks, kz = st["kq_codes"], st["kq_scale"], st["kq_zero"]
    rpos = pool.residual_K_positions
    rot = cos.shape[-1]
    cos_f = cos.reshape(-1, rot)
    sin_f = sin.reshape(-1, rot)
    if cos_f.stride(-1) != 1 or sin_f.stride() != cos_f.stride():
        cos_f, sin_f = cos_f.contiguous(), sin_f.contiguous()
    T = cos_f.shape[0]
    Qc = Q if Q.stride(-1) == 1 else Q.contiguous()
    rel = torch.empty(N, device=dev, dtype=torch.float32)
    est = torch.empty((H, N), device=dev, dtype=torch.float32)
    okb = torch.empty(N, device=dev, dtype=torch.int8)
    arot = torch.empty((N, HKV, D), device=dev, dtype=anch.dtype)
    _route_score_kernel[(N,)](
        Qc, block_indices, anchor_indices, anch, rpos, kq, ks, kz, cos_f, sin_f,
        kbt.mn, kbt.mx, kbt.mu, kbt.var, kbt.logn,
        kbt.valid.view(torch.uint8), kbt.mvalid.view(torch.uint8),
        rel, est, okb, arot,
        float(scale), 0.5 * float(scale) * float(scale), N, T, R, kbt.mn.shape[0], HKV, GPK,
        Qc.stride(0), anch.stride(0), anch.stride(1), rpos.stride(0),
        kq.stride(0), kq.stride(1), kq.stride(2), ks.stride(0), ks.stride(1), ks.stride(2),
        cos_f.stride(0), kbt.mn.stride(0), kbt.mn.stride(1), kbt.var.stride(0), kbt.var.stride(1),
        rel, 0,
        D=D, HALF=D // 2, RB=16, BITS=int(pool.codec.key_bits),
        GROUP=int(getattr(pool.codec, "kq_group", 32)), BATCHED=False, num_warps=4)
    if edge_beta > 0.0:
        rel2 = torch.empty_like(rel)
        F = HKV * D
        _route_edge_kernel[(N,)](arot, rel, rel2, N, F, float(edge_beta), rel, rel, rel,
                                 BJ=16, BF=min(256, triton.next_power_of_2(F)), BATCHED=False,
                                 num_warps=4)
        rel = rel2
    BN = max(16, triton.next_power_of_2(N))
    BJ = max(1, min(64, 16384 // BN))
    scr = torch.empty(3 * BN, device=dev, dtype=torch.float32)
    out = torch.empty(N, device=dev, dtype=torch.int32)
    # async callers gather with the whole buffer before the count is known: keep it in range
    outpos = (torch.zeros if async_out else torch.empty)(N, device=dev, dtype=torch.int64)
    nsel = torch.empty(1, device=dev, dtype=torch.int32)
    excl = exclude.to(torch.uint8) if exclude is not None else nsel
    _route_select_kernel[(1,)](est, okb, rel, block_indices, scr, out, outpos, nsel, excl,
                               N, H, int(k_eff), int(kmax), float(P),
                               BN=BN, BJ=BJ, HAS_EXCL=exclude is not None,
                               OFFS=nsel, NS=nsel, KFS=nsel, KMS=nsel, ESTRIDE=N, BATCHED=False,
                               num_warps=8 if BN >= 512 else 4)
    if async_out:
        return out, outpos, nsel, rel
    k = int(nsel.item())                                 # the one sync per routing call
    return out[:k], outpos[:k], rel


def route_fused_batched(Qs, blocks, anchors, pool, cos, sin, scale: float, k_effs, kbt,
                        betas, P: float, kmaxs, R: int, exclude_slots=None):
    """Every layer's decode route in ONE pass (three launches, no host sync).

    Qs [L, H, D] (one rotated query per layer), blocks / anchors: lists of L candidate
    tensors (pool slots and absolute anchor positions; slots are unique across layers, as
    the pool hands each slot to one layer). k_effs / betas / kmaxs: per-layer floor, edge
    beta (0 = no propagation) and cap, as route_fused would use for that layer alone.
    exclude_slots: slots to leave out of every output (the callers' held sets).

    -> (slots [NT] int32, anchors [NT], counts [L] int32 on device, offsets list):
    layer l's new blocks are slots[off_l : off_l + counts[l]], best first. Same arithmetic
    as route_fused per layer; only which blocks share a launch differs.
    """
    dev = Qs.device
    L, H, D = Qs.shape
    ns = [int(b.numel()) for b in blocks]
    offs = [0]
    for x in ns[:-1]:
        offs.append(offs[-1] + x)
    NT = offs[-1] + ns[-1]
    slots_all = torch.cat(blocks)
    anch_all = torch.cat(anchors)
    meta = torch.tensor([offs, ns, list(k_effs), list(kmaxs)], dtype=torch.int32).pin_memory().to(
        dev, non_blocking=True)
    beta_l = torch.tensor(list(betas), dtype=torch.float32).pin_memory().to(dev, non_blocking=True)
    ns_d = meta[1].long()
    lid = torch.repeat_interleave(torch.arange(L, device=dev, dtype=torch.int32), ns_d, output_size=NT)
    segs = meta[0][lid.long()]
    segn = meta[1][lid.long()]
    segb = beta_l[lid.long()]
    anch = pool.anchors_K
    HKV = anch.shape[1]
    GPK = max(1, H // HKV)
    st = pool.codec_state
    kq, ks, kz = st["kq_codes"], st["kq_scale"], st["kq_zero"]
    rpos = pool.residual_K_positions
    rot = cos.shape[-1]
    cos_f = cos.reshape(-1, rot)
    sin_f = sin.reshape(-1, rot)
    if cos_f.stride(-1) != 1 or sin_f.stride() != cos_f.stride():
        cos_f, sin_f = cos_f.contiguous(), sin_f.contiguous()
    T = cos_f.shape[0]
    Qc = Qs.reshape(L * H, D)
    if Qc.stride(-1) != 1:
        Qc = Qc.contiguous()
    rel = torch.empty(NT, device=dev, dtype=torch.float32)
    est = torch.empty((H, NT), device=dev, dtype=torch.float32)
    okb = torch.empty(NT, device=dev, dtype=torch.int8)
    arot = torch.empty((NT, HKV, D), device=dev, dtype=anch.dtype)
    _route_score_kernel[(NT,)](
        Qc, slots_all, anch_all, anch, rpos, kq, ks, kz, cos_f, sin_f,
        kbt.mn, kbt.mx, kbt.mu, kbt.var, kbt.logn,
        kbt.valid.view(torch.uint8), kbt.mvalid.view(torch.uint8),
        rel, est, okb, arot,
        float(scale), 0.5 * float(scale) * float(scale), NT, T, R, kbt.mn.shape[0], HKV, GPK,
        Qc.stride(0), anch.stride(0), anch.stride(1), rpos.stride(0),
        kq.stride(0), kq.stride(1), kq.stride(2), ks.stride(0), ks.stride(1), ks.stride(2),
        cos_f.stride(0), kbt.mn.stride(0), kbt.mn.stride(1), kbt.var.stride(0), kbt.var.stride(1),
        lid, H * Qc.stride(0),
        D=D, HALF=D // 2, RB=16, BITS=int(pool.codec.key_bits),
        GROUP=int(getattr(pool.codec, "kq_group", 32)), BATCHED=True, num_warps=4)
    if any(b > 0.0 for b in betas):
        rel2 = torch.empty_like(rel)
        F = HKV * D
        _route_edge_kernel[(NT,)](arot, rel, rel2, NT, F, 0.0, segs, segn, segb,
                                  BJ=16, BF=min(256, triton.next_power_of_2(F)), BATCHED=True,
                                  num_warps=4)
        rel = rel2
    BN = max(16, triton.next_power_of_2(max(ns)))
    BJ = max(1, min(64, 16384 // BN))
    scr = torch.empty(L * 3 * BN, device=dev, dtype=torch.float32)
    out = torch.zeros(NT, device=dev, dtype=torch.int32)
    outpos = torch.zeros(NT, device=dev, dtype=torch.int64)
    nsel = torch.zeros(L, device=dev, dtype=torch.int32)
    if exclude_slots is not None and exclude_slots.numel() > 0:
        excl = torch.isin(slots_all, exclude_slots).to(torch.uint8)
    else:
        excl = torch.zeros(NT, device=dev, dtype=torch.uint8)
    _route_select_kernel[(L,)](est, okb, rel, slots_all, scr, out, outpos, nsel, excl,
                               NT, H, 0, 0, float(P),
                               BN=BN, BJ=BJ, HAS_EXCL=True,
                               OFFS=meta[0], NS=meta[1], KFS=meta[2], KMS=meta[3], ESTRIDE=NT,
                               BATCHED=True, num_warps=8 if BN >= 512 else 4)
    return out, anch_all[outpos], nsel, offs
