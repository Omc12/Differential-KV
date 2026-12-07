"""Query and key RoPE in one Triton launch (DKV_FUSED_ROPE, default on).

runtime/dkv_attention.apply_rotary_pos_emb is HF's form, `x*cos +
rotate_half(x)*sin` then a cat with the pass-through dims: six eager ops per
tensor, twelve launches per layer per decode token (~300 per token on a 28-layer
model, ~11 us of host time each). This does both tensors in one launch with
the same result, bit for bit: each product and the sum are rounded to the
result dtype (torch.result_type(x, cos)) exactly where the eager ops round,
and the roundings are inline PTX so the compiler cannot contract them into an
FMA (see native_core/srl/route_fused._r16). tests/test_rope_fused.py checks
equality against the eager form.
"""
from __future__ import annotations

import os

import torch

try:
    import triton
    import triton.language as tl
    _HAVE_TRITON = True
except Exception:                                                # noqa: BLE001
    _HAVE_TRITON = False


def fused_rope_enabled() -> bool:
    return _HAVE_TRITON and os.environ.get("DKV_FUSED_ROPE", "1") != "0"


if _HAVE_TRITON:
    @triton.jit
    def _rnd(x, OT: tl.constexpr):
        if OT == tl.float32:
            return x
        elif OT == tl.bfloat16:
            return tl.inline_asm_elementwise("cvt.rn.bf16.f32 $0, $1;", "=h,f", [x],
                                             dtype=tl.bfloat16, is_pure=True, pack=1).to(tl.float32)
        else:
            return tl.inline_asm_elementwise("cvt.rn.f16.f32 $0, $1;", "=h,f", [x],
                                             dtype=tl.float16, is_pure=True, pack=1).to(tl.float32)

    @triton.jit
    def _mul(a, b):
        return tl.inline_asm_elementwise("mul.rn.f32 $0, $1, $2;", "=f,f,f", [a, b],
                                         dtype=tl.float32, is_pure=True, pack=1)

    @triton.jit
    def _rope_row(X, O, C, S, xoff, ooff, coff, D, ROT, HALF_R: tl.constexpr,
                  BP: tl.constexpr, OT: tl.constexpr):
        d = tl.arange(0, HALF_R)
        h = ROT // 2
        m = d < h
        x1 = tl.load(X + xoff + d, mask=m, other=0.0).to(tl.float32)
        x2 = tl.load(X + xoff + h + d, mask=m, other=0.0).to(tl.float32)
        c1 = tl.load(C + coff + d, mask=m, other=0.0).to(tl.float32)
        c2 = tl.load(C + coff + h + d, mask=m, other=0.0).to(tl.float32)
        s1 = tl.load(S + coff + d, mask=m, other=0.0).to(tl.float32)
        s2 = tl.load(S + coff + h + d, mask=m, other=0.0).to(tl.float32)
        o1 = _rnd(_rnd(_mul(x1, c1), OT) + _rnd(_mul(-x2, s1), OT), OT)
        o2 = _rnd(_rnd(_mul(x2, c2), OT) + _rnd(_mul(x1, s2), OT), OT)
        tl.store(O + ooff + d, o1.to(OT), mask=m)
        tl.store(O + ooff + h + d, o2.to(OT), mask=m)
        if BP > 0:
            p = tl.arange(0, BP)
            pm = p < D - ROT
            xp = tl.load(X + xoff + ROT + p, mask=pm, other=0.0)
            tl.store(O + ooff + ROT + p, xp.to(OT), mask=pm)

    @triton.jit
    def _rope_qk_kernel(Q, K, QO, KO, C, S,
                        HQ, HK, L, D, ROT,
                        sq_b, sq_h, sq_l, sk_b, sk_h, sk_l,
                        sc_b, sc_l,
                        HALF_R: tl.constexpr, BP: tl.constexpr, OT: tl.constexpr):
        pid = tl.program_id(0)
        b = tl.program_id(1)
        nq = HQ * L
        if pid < nq:
            hh = pid // L
            ll = pid % L
            _rope_row(Q, QO, C, S, b * sq_b + hh * sq_h + ll * sq_l,
                      ((b * HQ + hh) * L + ll) * D, b * sc_b + ll * sc_l,
                      D, ROT, HALF_R, BP, OT)
        else:
            r = pid - nq
            hh = r // L
            ll = r % L
            _rope_row(K, KO, C, S, b * sk_b + hh * sk_h + ll * sk_l,
                      ((b * HK + hh) * L + ll) * D, b * sc_b + ll * sc_l,
                      D, ROT, HALF_R, BP, OT)


_TL = {}


def rope_qk(q: torch.Tensor, k: torch.Tensor, cos4: torch.Tensor, sin4: torch.Tensor):
    """q [B, HQ, L, D], k [B, HK, L, D], cos4/sin4 [B or 1, 1, L, rot] -> (q_embed, k_embed),
    contiguous, in torch.result_type(q, cos4); None when not covered."""
    if not (q.is_cuda and k.is_cuda and cos4.is_cuda) or q.dim() != 4 or k.dim() != 4:
        return None
    B, HQ, L, D = q.shape
    Bk, HK, Lk, Dk = k.shape
    rot = cos4.shape[-1]
    if (Bk, Lk, Dk) != (B, L, D) or rot > D or rot % 2 or rot < 2 or cos4.dim() != 4 \
            or cos4.shape[1] != 1 or cos4.shape[2] != L or cos4.shape[0] not in (1, B) \
            or sin4.shape != cos4.shape or sin4.stride() != cos4.stride() \
            or q.stride(-1) != 1 or k.stride(-1) != 1 or cos4.stride(-1) != 1 \
            or q.dtype != k.dtype or cos4.dtype != sin4.dtype:
        return None
    out_dt = torch.result_type(q, cos4)
    if out_dt not in (torch.float16, torch.bfloat16, torch.float32):
        return None
    if not _TL:
        _TL.update({torch.float16: tl.float16, torch.bfloat16: tl.bfloat16, torch.float32: tl.float32})
    qo = torch.empty((B, HQ, L, D), device=q.device, dtype=out_dt)
    ko = torch.empty((B, HK, L, D), device=q.device, dtype=out_dt)
    sc_b = cos4.stride(0) if cos4.shape[0] == B and B > 1 else 0
    _rope_qk_kernel[((HQ + HK) * L, B)](
        q, k, qo, ko, cos4, sin4, HQ, HK, L, D, rot,
        q.stride(0), q.stride(1), q.stride(2), k.stride(0), k.stride(1), k.stride(2),
        sc_b, cos4.stride(2),
        HALF_R=max(16, triton.next_power_of_2(rot // 2)),
        BP=0 if rot == D else max(16, triton.next_power_of_2(D - rot)),
        OT=_TL[out_dt], num_warps=1)
    return qo, ko


if _HAVE_TRITON:
    @triton.jit
    def _rope_window_kernel(X, O, C, S, H, L, D, ROT, VLEN,
                            sx_b, sx_h, sx_l, sc_l,
                            HALF_R: tl.constexpr, BP: tl.constexpr, BD: tl.constexpr,
                            OT: tl.constexpr):
        pid = tl.program_id(0)
        ll = pid % L
        bh = pid // L
        hh = bh % H
        b = bh // H
        xoff = b * sx_b + hh * sx_h + ll * sx_l
        ooff = pid * D
        if ll < VLEN:
            _rope_row(X, O, C, S, xoff, ooff, ll * sc_l, D, ROT, HALF_R, BP, OT)
        else:
            d = tl.arange(0, BD)
            m = d < D
            tl.store(O + ooff + d, tl.load(X + xoff + d, mask=m, other=0.0), mask=m)


def rope_window_into(out: torch.Tensor, x: torch.Tensor, cos4: torch.Tensor,
                     sin4: torch.Tensor, vlen: int) -> bool:
    """out[:, :, :vlen] = RoPE(x[:, :, :vlen]) and out[:, :, vlen:] = x[:, :, vlen:]
    in one launch -- the remat path's `out.copy_(x)` then
    `out[:, :, :vlen] = _partial_rope_apply(x[:, :, :vlen], cos4, sin4)`,
    bit for bit. x/out [B, H, L, D] (out contiguous, same dtype), cos4/sin4
    [1, 1, >=vlen, rot] in x's dtype. -> False (nothing written) when not covered."""
    if not (fused_rope_enabled() and os.environ.get("DKV_FUSED_WINDOW_ROPE", "1") != "0"
            and x.is_cuda and out.is_cuda and cos4.is_cuda) \
            or x.dim() != 4 or out.shape != x.shape or out.dtype != x.dtype \
            or not out.is_contiguous() or x.stride(-1) != 1:
        return False
    B, H, L, D = x.shape
    rot = cos4.shape[-1]
    if (cos4.dim() != 4 or cos4.shape[0] != 1 or cos4.shape[1] != 1 or cos4.shape[2] < vlen
            or sin4.shape != cos4.shape or sin4.stride() != cos4.stride()
            or cos4.stride(-1) != 1 or cos4.dtype != x.dtype or sin4.dtype != x.dtype
            or rot > D or rot % 2 or rot < 2 or not (0 <= vlen <= L)
            or x.dtype not in (torch.float16, torch.bfloat16, torch.float32)):
        return False
    if B * H * L == 0:
        return True
    if not _TL:
        _TL.update({torch.float16: tl.float16, torch.bfloat16: tl.bfloat16, torch.float32: tl.float32})
    _rope_window_kernel[(B * H * L,)](
        x, out, cos4, sin4, H, L, D, rot, vlen,
        x.stride(0), x.stride(1), x.stride(2), cos4.stride(2),
        HALF_R=max(16, triton.next_power_of_2(rot // 2)),
        BP=0 if rot == D else max(16, triton.next_power_of_2(D - rot)),
        BD=max(16, triton.next_power_of_2(D)),
        OT=_TL[x.dtype], num_warps=1)
    return True
