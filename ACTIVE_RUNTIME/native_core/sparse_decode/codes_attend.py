"""Fused decode attention straight from the codes store (KIVI's 4-bit layout).

The materialise path rebuilds every routed block on a step it cannot cache:
dequantize the key codes, add the anchor, rotate every row at its absolute
position, dequantize the values, prepend the anchor row, then attend -- a dozen
separate PyTorch ops per layer with [N, 1+S, H, D] intermediates at 16 bits,
plus host syncs. That is what the remat cache exists to avoid, and the cache is
off exactly where DKV matters most: streaming prompts (it would cost the memory
the store saves) and any layer whose entry does not fit (_remat_fits).

This kernel does the whole thing in one pass per (routed block, KV head):

    row 0       anchor key, rotated at the anchor's position; anchor value
    row 1 + t   key   = anchor + (code * scale + zero)[group t // 32, channel]
                        rotated at anchor + 1 + t   (partial RoPE supported)
                value = (code * scale + zero)[token t, channel group c // 32]

scores the block's rows against the query group of that KV head, and keeps an
online softmax (max, sum, weighted values) in fp32. The block partials and the
exact recency window are merged by log-sum-exp on the host side, in one small
set of ops. It reads the 4-bit codes directly -- a quarter of the bytes of the
16-bit rows the cache would hold -- and nothing is materialised.

Dequantization, RoPE and the softmax run in fp32; the two dots (scores and
probability-weighted values) take 16-bit operands with fp32 accumulation on
the tensor cores, the same precision attend_fast uses. The materialise path
additionally rounds the rebuilt keys and their rotation to 16 bits, so this is
at least as accurate. Exact fp32 dots made the kernel compute-bound (2.1 vs
0.74 ms per layer at 16 granite blocks). tests/test_codes_attend.py checks it
against a direct fp32 reference built from the pool's own (de)quantizers.

Measured per layer, RTX 4070 SUPER, 1,024-row blocks, 1,536-row window:

    shapes                 routed  fused   rebuild + attend   cache hit
    granite  (8x4, D128)     16    0.74         4.01            0.23 ms
                             64    2.13        18.07            0.79
    Qwen3.5  (4x4, D256,     16    0.68         3.34            0.23
              RoPE on 64)    64    2.39        15.57            0.74

So it replaces the per-step REBUILD (5-8.5x), never a cache hit.
"""
from __future__ import annotations

import os
from typing import Optional

import torch

try:
    import triton
    import triton.language as tl
    HAS_TRITON = True
except Exception:                                                # noqa: BLE001
    HAS_TRITON = False


def codes_fused_enabled() -> bool:
    """DKV_CODES_FUSED: 1 (default) uses the kernel where it applies."""
    return os.environ.get("DKV_CODES_FUSED", "1") == "1"


if HAS_TRITON:
    @triton.jit
    def _codes_attend_kernel(
        Q, KC, KS, KZ, VC, VS, VZ, AKV, BIDX, APOS, SEQ, COS, SIN,
        MO, LO, AO,
        s_kc_p, s_kc_t, s_kc_h,
        s_ks_p, s_ks_g, s_ks_h,
        s_vc_p, s_vc_t, s_vc_h,
        s_vs_p, s_vs_t, s_vs_h,
        s_a_p, s_a_kv, s_a_h,
        s_cos, s_sin,
        scale, G, CH, NSPLIT,
        H: tl.constexpr, D: tl.constexpr, RD: tl.constexpr, GP: tl.constexpr,
        BT: tl.constexpr, VG: tl.constexpr, DOT_BF16: tl.constexpr,
    ):
        # One program per (block, KV head, split): split `sp` covers rows
        # [sp*CH, (sp+1)*CH) of the block, so a block's 1,024 rows are read by
        # NSPLIT programs in parallel; the anchor row belongs to split 0.
        n = tl.program_id(0)
        h = tl.program_id(1)
        sp = tl.program_id(2)
        p = tl.load(BIDX + n).to(tl.int64)
        apos = tl.load(APOS + n).to(tl.int64)
        seq = tl.load(SEQ + n).to(tl.int32)
        lo = sp * CH
        hi = tl.minimum(seq, lo + CH)

        d = tl.arange(0, D)
        gi = tl.arange(0, GP)
        HALF: tl.constexpr = RD // 2
        in_rot = d < RD
        # rotate_half within the rotary sub-range: x[d] pairs with x[d +- RD/2];
        # dims past RD pass through (sign 0, partner = itself, cos 1, sin 0).
        partner = tl.where(d < HALF, d + HALF, tl.where(in_rot, d - HALF, d))
        sgn = tl.where(d < HALF, -1.0, tl.where(in_rot, 1.0, 0.0))

        q = tl.load(Q + (h * G + gi[:, None]) * D + d[None, :],
                    mask=gi[:, None] < G, other=0.0)                       # [GP, D]

        # ── anchor row ─────────────────────────────────────────────────────
        a_base = AKV + p * s_a_p + h * s_a_h
        ak = tl.load(a_base + d).to(tl.float32)
        akp = tl.load(a_base + partner).to(tl.float32)
        av = tl.load(a_base + s_a_kv + d).to(tl.float32)
        ca = tl.load(COS + apos * s_cos + d, mask=in_rot, other=1.0).to(tl.float32)
        sa = tl.load(SIN + apos * s_sin + d, mask=in_rot, other=0.0).to(tl.float32)
        akr = ak * ca + sgn * akp * sa
        first = sp == 0
        m_i = tl.where(first, tl.sum(q * akr[None, :], axis=1) * scale,
                       float("-inf"))                                       # [GP]
        l_i = tl.where(first, 1.0, 0.0) + tl.zeros([GP], tl.float32)
        acc = tl.where(first, 1.0, 0.0) * (tl.zeros([GP, D], tl.float32) + av[None, :])

        t = tl.arange(0, BT)
        byte_d = d // 2
        shift_d = (d % 2) * 4
        byte_p = partner // 2
        shift_p = (partner % 2) * 4
        kc_base = KC + p * s_kc_p + h * s_kc_h
        vc_base = VC + p * s_vc_p + h * s_vc_h
        ks_base = KS + p * s_ks_p + h * s_ks_h
        kz_base = KZ + p * s_ks_p + h * s_ks_h
        vs_base = VS + p * s_vs_p + h * s_vs_h
        vz_base = VZ + p * s_vs_p + h * s_vs_h

        # Only tiles that start before `seq`, so every tile run has a valid row
        # and the running max is finite after the first one.
        for t0 in range(lo, hi, BT):
            j = t0 + t
            valid = j < seq
            jj = tl.where(valid, j, 0)
            grp = t0 // BT                       # BT is the key group (32)
            ks = tl.load(ks_base + grp * s_ks_g + d).to(tl.float32)
            kz = tl.load(kz_base + grp * s_ks_g + d).to(tl.float32)
            ksp = tl.load(ks_base + grp * s_ks_g + partner).to(tl.float32)
            kzp = tl.load(kz_base + grp * s_ks_g + partner).to(tl.float32)
            row = jj[:, None] * s_kc_t
            c = ((tl.load(kc_base + row + byte_d[None, :]).to(tl.int32)
                  >> shift_d[None, :]) & 15).to(tl.float32)
            cp = ((tl.load(kc_base + row + byte_p[None, :]).to(tl.int32)
                   >> shift_p[None, :]) & 15).to(tl.float32)
            k = ak[None, :] + c * ks[None, :] + kz[None, :]
            kp = akp[None, :] + cp * ksp[None, :] + kzp[None, :]
            pos = apos + 1 + jj
            cs = tl.load(COS + pos[:, None] * s_cos + d[None, :],
                         mask=in_rot[None, :], other=1.0).to(tl.float32)
            sn = tl.load(SIN + pos[:, None] * s_sin + d[None, :],
                         mask=in_rot[None, :], other=0.0).to(tl.float32)
            kr = k * cs + sgn[None, :] * kp * sn                              # [BT, D]

            # 16-bit operands, fp32 accumulation, on the tensor cores: the same
            # precision attend_fast uses (it casts q and the rows to the pool
            # dtype); exact fp32 dots made this kernel compute-bound.
            if DOT_BF16:
                s = tl.dot(q.to(tl.bfloat16), tl.trans(kr.to(tl.bfloat16))) * scale
            else:
                s = tl.dot(q.to(tl.float16), tl.trans(kr.to(tl.float16))) * scale
            s = tl.where(valid[None, :], s, float("-inf"))
            m_new = tl.maximum(m_i, tl.max(s, axis=1))
            alpha = tl.exp(m_i - m_new)
            pe = tl.exp(s - m_new[:, None])
            l_i = l_i * alpha + tl.sum(pe, axis=1)

            vrow = jj[:, None] * s_vc_t
            vcode = ((tl.load(vc_base + vrow + byte_d[None, :]).to(tl.int32)
                      >> shift_d[None, :]) & 15).to(tl.float32)
            vg = d // VG
            vs = tl.load(vs_base + jj[:, None] * s_vs_t + vg[None, :]).to(tl.float32)
            vz = tl.load(vz_base + jj[:, None] * s_vs_t + vg[None, :]).to(tl.float32)
            v = tl.where(valid[:, None], vcode * vs + vz, 0.0)               # [BT, D]
            if DOT_BF16:
                pv = tl.dot(pe.to(tl.bfloat16), v.to(tl.bfloat16))
            else:
                pv = tl.dot(pe.to(tl.float16), v.to(tl.float16))
            acc = acc * alpha[:, None] + pv
            m_i = m_new

        o = ((n * NSPLIT + sp) * H + h) * G
        gmask = gi < G
        tl.store(MO + o + gi, m_i, mask=gmask)
        tl.store(LO + o + gi, l_i, mask=gmask)
        tl.store(AO + (o + gi[:, None]) * D + d[None, :], acc, mask=gmask[:, None])


_SM = {}


def _sm_count(dev) -> int:
    i = dev.index if dev.index is not None else torch.cuda.current_device()
    if i not in _SM:
        _SM[i] = torch.cuda.get_device_properties(i).multi_processor_count
    return _SM[i]


def _base_pool(pool):
    try:
        return object.__getattribute__(pool, "_pool")
    except AttributeError:
        return pool


def applies(pool) -> Optional[str]:
    """None if the kernel can serve this pool, else why not."""
    if not HAS_TRITON:
        return "no triton"
    p = _base_pool(pool)
    codec = getattr(p, "codec", None)
    if codec is None or getattr(codec, "name", "") != "codes":
        return "not the codes store"
    if getattr(codec, "key_bits", 0) != 4 or getattr(codec, "value_bits", 0) != 4:
        return "only 4-bit codes"
    if getattr(codec, "kq_group", 0) != 32 or getattr(codec, "vq_group", 0) != 32:
        return "only groups of 32"
    st = getattr(p, "codec_state", None) or {}
    for k in ("kq_codes", "kq_scale", "kq_zero", "vq_codes", "vq_scale", "vq_zero"):
        t = st.get(k)
        if t is None or not t.is_cuda or t.stride(-1) != 1:
            return f"{k} not a CUDA tensor with a contiguous last dim"
    akv = getattr(p, "anchors_KV", None)
    if akv is None or not akv.is_cuda or akv.stride(-1) != 1:
        return "anchors not on CUDA"
    D = int(p.head_dim)
    if D & (D - 1) or D < 16:
        return "head_dim not a power of two"
    return None


def codes_block_partials(q_g: torch.Tensor, pool, block_indices: torch.Tensor,
                         anchor_indices: torch.Tensor, seq_lens: torch.Tensor,
                         cos: torch.Tensor, sin: torch.Tensor, scale: float):
    """Per routed block split and KV head: (m, l, acc) of the online softmax.

    q_g [H_kv, G, D] fp32 (already rotated), block_indices / anchor_indices /
    seq_lens [N], cos / sin [P_max, RD]. Returns m, l [N*S, H_kv, G] and
    acc [N*S, H_kv, G, D], all fp32, scores already scaled, where S splits
    each block's rows across programs (a split with no rows has m = -inf,
    l = 0, acc = 0, which the merge weighs to nothing).
    """
    p = _base_pool(pool)
    st = p.codec_state
    H, G, D = q_g.shape
    N = int(block_indices.numel())
    RD = int(cos.shape[-1])
    dev = q_g.device
    kc, ks, kz = st["kq_codes"], st["kq_scale"], st["kq_zero"]
    T = int(kc.shape[1])
    # Enough programs to fill the card: ~4 per SM, at most 8 splits.
    target = 4 * _sm_count(dev)
    S = 1
    while S < 8 and N * H * S < target and (T // (2 * S)) >= 32:
        S *= 2
    CH = ((T + S - 1) // S + 31) // 32 * 32
    MO = torch.empty((N * S, H, G), device=dev, dtype=torch.float32)
    LO = torch.empty_like(MO)
    AO = torch.empty((N * S, H, G, D), device=dev, dtype=torch.float32)
    if N == 0:
        return MO, LO, AO
    vc, vs, vz = st["vq_codes"], st["vq_scale"], st["vq_zero"]
    akv = p.anchors_KV
    GP = max(16, triton.next_power_of_2(G))
    _codes_attend_kernel[(N, H, S)](
        q_g.contiguous(), kc, ks, kz, vc, vs, vz, akv,
        block_indices.contiguous(), anchor_indices.contiguous(), seq_lens.contiguous(),
        cos, sin, MO, LO, AO,
        kc.stride(0), kc.stride(1), kc.stride(2),
        ks.stride(0), ks.stride(1), ks.stride(2),
        vc.stride(0), vc.stride(1), vc.stride(2),
        vs.stride(0), vs.stride(1), vs.stride(2),
        akv.stride(0), akv.stride(1), akv.stride(2),
        cos.stride(0), sin.stride(0),
        float(scale), G, CH, S,
        H=H, D=D, RD=RD, GP=GP, BT=32, VG=32,
        DOT_BF16=(akv.dtype == torch.bfloat16),
        # No software pipelining: the loop's loads are gathers, and staging
        # them overflows shared memory at head_dim 256 (182 KB > 101 KB).
        num_warps=4 if D <= 128 else 8, num_stages=1,
    )
    return MO, LO, AO


def merge_with_window(MO, LO, AO, q_g, dense_k, dense_v, dense_len, scale,
                      curr_kv=None):
    """Log-sum-exp merge of the block partials with the exact window (and the
    current token when given): softmax over every row at once."""
    H, G, D = q_g.shape
    ms, ls, accs = [], [], []
    if MO.shape[0]:
        M = MO.amax(dim=0)                                               # [H, G]
        w = torch.exp(MO - M)
        ms.append(M)
        ls.append((w * LO).sum(dim=0))
        accs.append((w.unsqueeze(-1) * AO).sum(dim=0))
    segs = []
    if dense_k is not None and dense_len and dense_len > 0:
        segs.append((dense_k[0, :, :dense_len], dense_v[0, :, :dense_len]))
    if curr_kv is not None:
        segs.append((curr_kv[0][0], curr_kv[1][0]))
    for k, v in segs:
        s = torch.bmm(q_g, k.float().transpose(1, 2)) * scale           # [H, G, L]
        m = s.amax(dim=-1)
        pe = torch.exp(s - m.unsqueeze(-1))
        ms.append(m)
        ls.append(pe.sum(dim=-1))
        accs.append(torch.bmm(pe, v.float()))
    M = ms[0]
    for m in ms[1:]:
        M = torch.maximum(M, m)
    num = None
    den = None
    for m, l, a in zip(ms, ls, accs):
        w = torch.exp(m - M)
        num = w.unsqueeze(-1) * a if num is None else num + w.unsqueeze(-1) * a
        den = w * l if den is None else den + w * l
    return num / den.unsqueeze(-1)                                       # [H, G, D]


def codes_fused_attend(q: torch.Tensor, pool, block_indices: torch.Tensor,
                       anchor_indices: torch.Tensor, cos_all: torch.Tensor,
                       sin_all: torch.Tensor, dense_k, dense_v, dense_len: int,
                       num_key_value_groups: int, attn_scale: Optional[float],
                       curr_kv=None) -> torch.Tensor:
    """Attention of one decode query over [routed codes blocks | window].

    q [1, H_q, 1, D] (rotated, query heads kv-major) -> [1, H_q, 1, D].
    """
    p = _base_pool(pool)
    H_q, D = q.shape[1], q.shape[-1]
    G = max(1, int(num_key_value_groups))
    H = H_q // G
    scale = attn_scale if attn_scale is not None else 1.0 / (D ** 0.5)
    q_g = q.reshape(H, G, D).float()
    cos = cos_all.reshape(-1, cos_all.shape[-1])
    sin = sin_all.reshape(-1, sin_all.shape[-1])
    bi = block_indices.long()
    seq = p.seq_lens[bi].to(torch.int32)
    MO, LO, AO = codes_block_partials(q_g, p, bi, anchor_indices.long(), seq,
                                      cos, sin, scale)
    out = merge_with_window(MO, LO, AO, q_g, dense_k, dense_v, dense_len, scale,
                            curr_kv=curr_kv)
    return out.to(q.dtype).reshape(1, H_q, 1, D)


def reference_attend(q, pool, block_indices, anchor_indices, cos_all, sin_all,
                     dense_k, dense_v, dense_len, num_key_value_groups, attn_scale):
    """Direct fp32 reference: rebuild every row, rotate, one softmax."""
    from runtime.native_block_pool import (dequantize_keys_per_channel,
                                           dequantize_values_per_token)
    p = _base_pool(pool)
    st = p.codec_state
    bi = block_indices.long()
    H_q, D = q.shape[1], q.shape[-1]
    G = max(1, int(num_key_value_groups))
    H = H_q // G
    scale = attn_scale if attn_scale is not None else 1.0 / (D ** 0.5)
    cos = cos_all.reshape(-1, cos_all.shape[-1]).float()
    sin = sin_all.reshape(-1, sin_all.shape[-1]).float()
    RD = cos.shape[-1]
    kd = dequantize_keys_per_channel(st["kq_codes"][bi], st["kq_scale"][bi],
                                     st["kq_zero"][bi], 4, 32, torch.float32)
    vv = dequantize_values_per_token(st["vq_codes"][bi], st["vq_scale"][bi],
                                     st["vq_zero"][bi], 4, 32, torch.float32)
    ak = p.anchors_KV[bi, 0].float()
    av = p.anchors_KV[bi, 1].float()
    K = torch.cat([ak.unsqueeze(1), kd + ak.unsqueeze(1)], dim=1)          # [N, 1+S, H, D]
    V = torch.cat([av.unsqueeze(1), vv], dim=1)
    S1 = K.shape[1]
    pos = anchor_indices.long().unsqueeze(1) + torch.arange(S1, device=K.device)
    c = cos[pos.clamp(max=cos.shape[0] - 1)].unsqueeze(2)
    s = sin[pos.clamp(max=sin.shape[0] - 1)].unsqueeze(2)
    kr, kp = K[..., :RD], K[..., RD:]
    rh = torch.cat([-kr[..., RD // 2:], kr[..., :RD // 2]], dim=-1)
    K = torch.cat([kr * c + rh * s, kp], dim=-1)
    seq = p.seq_lens[bi].long()
    valid = torch.arange(S1, device=K.device).unsqueeze(0) < (seq.unsqueeze(1) + 1)
    Kr = K.permute(2, 0, 1, 3).reshape(H, -1, D)
    Vr = V.permute(2, 0, 1, 3).reshape(H, -1, D)
    vm = valid.reshape(-1)
    if dense_k is not None and dense_len:
        Kr = torch.cat([Kr, dense_k[0, :, :dense_len].float()], dim=1)
        Vr = torch.cat([Vr, dense_v[0, :, :dense_len].float()], dim=1)
        vm = torch.cat([vm, torch.ones(dense_len, dtype=torch.bool, device=vm.device)])
    qg = q.reshape(H, G, D).float()
    sc = torch.bmm(qg, Kr.transpose(1, 2)) * scale
    sc = sc.masked_fill(~vm, float("-inf"))
    out = torch.bmm(torch.softmax(sc, dim=-1), Vr)
    return out.reshape(1, H_q, 1, D)
