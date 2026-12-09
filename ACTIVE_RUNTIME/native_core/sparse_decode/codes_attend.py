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

Measured per layer (wall, window + current token included), RTX 4070 SUPER,
1,024-row blocks, 1,536-row window:

    shapes                 routed  v1 + torch merge   v2 + merge kernel   cache hit
    granite  (8x4, D128)     16        0.70               0.11             0.22 ms
                             64        2.05               0.39             0.83
    Qwen3.5  (4x4, D256,     16        0.73               0.28             0.22
              RoPE on 64)    64        2.39               0.76             0.72
    (the per-step 16-bit rebuild it replaces: 4.0 / 18.1 / 3.3 / 15.6 ms)

v1 was latency-bound, not bandwidth-bound (~20 MB per granite layer at 16
blocks is ~0.04 ms of DRAM time): every head re-read fp32 cos/sin rows at full
width, every code byte was loaded twice (its channel and its rotate_half
partner), value scales were loaded once per channel, and the window merge was
~18 small torch launches (0.07 ms of GPU work, ~0.3 ms of host time). v2
(_codes_attend_kernel_v2) splits the rotary dims into halves so no partner
gather is needed, reads cos/sin at half width, unpacks each byte once, loads
value scales once per group; _merge_window_kernel folds partials, window and
current token in one launch. Same arithmetic, so the same answers (old vs new
within output rounding; error against the fp32 reference unchanged). Since v2
beats or matches a cache hit, the caller keeps no 16-bit copy where it serves
(dkv_attention: DKV_CODES_NOCACHE). DKV_CODES_KERNEL=1 restores v1 + torch merge.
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

    @triton.jit
    def _codes_attend_kernel_v2(
        Q, KC, KS, KZ, VC, VS, VZ, AKV, BIDX, APOS, SEQ, COS, SIN,
        MO, LO, AO,
        s_kc_p, s_kc_t, s_kc_h,
        s_ks_p, s_ks_g, s_ks_h,
        s_vc_p, s_vc_t, s_vc_h,
        s_vs_p, s_vs_t, s_vs_h,
        s_a_p, s_a_kv, s_a_h,
        s_cos, s_sin,
        scale, G, CH, NSPLIT, NCNT,
        H: tl.constexpr, D: tl.constexpr, RD: tl.constexpr, GP: tl.constexpr,
        BT: tl.constexpr, VG: tl.constexpr, DOT_BF16: tl.constexpr,
        HAS_PASS: tl.constexpr, SEQ_BY_POOL: tl.constexpr, KG: tl.constexpr,
        ROPE_ADD: tl.constexpr, HAS_CNT: tl.constexpr = False,
    ):
        # Same arithmetic as _codes_attend_kernel, fewer and narrower loads.
        # The rotary dims are handled as two halves a = [0, RD/2), b = [RD/2, RD):
        #     rot(k)_a = k_a cos - k_b sin,   rot(k)_b = k_b cos + k_a sin
        # which needs no partner gather of codes or scales, and reads cos/sin at
        # half width (the caller checked the table's two halves are equal, which
        # rotate_half tables are by construction). Each byte of codes is loaded
        # once and split into its two nibbles; value scales are loaded once per
        # 32-channel group and broadcast. Dims past RD (partial RoPE) are a third,
        # unrotated term.
        n = tl.program_id(0)
        h = tl.program_id(1)
        sp = tl.program_id(2)
        p = tl.load(BIDX + n).to(tl.int64)
        apos = tl.load(APOS + n).to(tl.int64)
        if HAS_CNT:
            # A dead slot (past the count, or a cleared -1) must not index the
            # tables: p = -1 read AKV[-1] and SEQ[-1], before the buffers --
            # an illegal address on the Dec 9 H100/A100 retest pods at 32k+.
            # It reads block 0 instead and is weighed to nothing below.
            live = (n < tl.load(NCNT)) & (p >= 0)
            p = tl.where(live, p, 0)
            apos = tl.where(live, apos, 0)
        else:
            live = n >= 0
        if SEQ_BY_POOL:
            seq = tl.load(SEQ + p).to(tl.int32)
        else:
            seq = tl.load(SEQ + n).to(tl.int32)
        lo = sp * CH
        hi = tl.minimum(seq, lo + CH)
        # HAS_CNT (the CUDA-graph decode): the grid is the routed-slot buffer's
        # capacity and the live count is read here, so routing can change the set
        # between replays. A slot past the count attends no rows and no anchor:
        # m = -inf, l = 0, acc = 0, which every merge weighs to nothing.
        if HAS_CNT:
            hi = tl.where(live, hi, lo)

        HALF: tl.constexpr = RD // 2
        QB: tl.constexpr = HALF // 2
        DB: tl.constexpr = D // 2
        NVG: tl.constexpr = D // VG
        ia = tl.arange(0, HALF)
        ib = ia + HALF
        dd = tl.arange(0, D)
        gi = tl.arange(0, GP)
        t = tl.arange(0, BT)
        gmask = gi < G
        f32 = tl.float32

        qrow = Q + (h * G + gi[:, None]) * D
        qa = tl.load(qrow + ia[None, :], mask=gmask[:, None], other=0.0).to(f32)
        qb = tl.load(qrow + ib[None, :], mask=gmask[:, None], other=0.0).to(f32)
        if DOT_BF16:
            qa16 = qa.to(tl.bfloat16)
            qb16 = qb.to(tl.bfloat16)
        else:
            qa16 = qa.to(tl.float16)
            qb16 = qb.to(tl.float16)

        # ── anchor row ─────────────────────────────────────────────────────
        a_base = AKV + p * s_a_p + h * s_a_h
        aka = tl.load(a_base + ia).to(f32)
        akb = tl.load(a_base + ib).to(f32)
        av = tl.load(a_base + s_a_kv + dd).to(f32)
        ca = tl.load(COS + apos * s_cos + ia).to(f32)
        sa = tl.load(SIN + apos * s_sin + ia).to(f32)
        s0 = (tl.sum(qa * (aka * ca - akb * sa)[None, :], axis=1)
              + tl.sum(qb * (akb * ca + aka * sa)[None, :], axis=1))
        if HAS_PASS:
            pmask = dd >= RD
            qp = tl.load(qrow + dd[None, :], mask=gmask[:, None] & pmask[None, :],
                         other=0.0).to(f32)
            if DOT_BF16:
                qp16 = qp.to(tl.bfloat16)
            else:
                qp16 = qp.to(tl.float16)
            akp = tl.load(a_base + dd, mask=pmask, other=0.0).to(f32)
            s0 += tl.sum(qp * akp[None, :], axis=1)
        first = (sp == 0) & live
        m_i = tl.where(first, s0 * scale, float("-inf"))
        l_i = tl.where(first, 1.0, 0.0) + tl.zeros([GP], f32)
        acc = tl.where(first, 1.0, 0.0) * (tl.zeros([GP, D], f32) + av[None, :])

        if ROPE_ADD:
            # Row t of the block sits at apos + 1 + t. Instead of reading the
            # table at every absolute position (a fresh 2 x HALF fp32 row per
            # key row, DRAM-cold at long context: ~20% of this kernel at
            # 128k-512k), rotate the table's own rows 0..T-1 (shared by every
            # block, so L2-resident) by the angle at apos + 1:
            #   cos(a + t) = cos a cos t - sin a sin t,  sin(a + t) = sin a cos t + cos a sin t
            # A table scaled by an attention factor m (YaRN: cos * m) has
            # cos[0] = m, and the product carries m twice: divide once.
            c1 = tl.load(COS + (apos + 1) * s_cos + ia).to(f32)
            s1 = tl.load(SIN + (apos + 1) * s_sin + ia).to(f32)
            inv_m = 1.0 / tl.load(COS).to(f32)
        kc_base = KC + p * s_kc_p + h * s_kc_h
        vc_base = VC + p * s_vc_p + h * s_vc_h
        ks_base = KS + p * s_ks_p + h * s_ks_h
        kz_base = KZ + p * s_ks_p + h * s_ks_h
        vs_base = VS + p * s_vs_p + h * s_vs_h
        vz_base = VZ + p * s_vs_p + h * s_vs_h
        qbyte = tl.arange(0, QB)
        dbyte = tl.arange(0, DB)
        gv = tl.arange(0, NVG)

        for t0 in range(lo, hi, BT):
            j = t0 + t
            valid = j < seq
            jj = tl.where(valid, j, 0)
            grp = t0 // KG                       # key group (32); BT divides it
            kgs = ks_base + grp * s_ks_g
            kgz = kz_base + grp * s_ks_g
            row = kc_base + jj[:, None] * s_kc_t
            ba = tl.load(row + qbyte[None, :]).to(tl.int32)               # [BT, QB]
            bb = tl.load(row + QB + qbyte[None, :]).to(tl.int32)
            ca_ = tl.reshape(tl.join(ba & 15, (ba >> 4) & 15), [BT, HALF]).to(f32)
            cb_ = tl.reshape(tl.join(bb & 15, (bb >> 4) & 15), [BT, HALF]).to(f32)
            ka = aka[None, :] + ca_ * tl.load(kgs + ia).to(f32)[None, :] \
                + tl.load(kgz + ia).to(f32)[None, :]
            kb = akb[None, :] + cb_ * tl.load(kgs + ib).to(f32)[None, :] \
                + tl.load(kgz + ib).to(f32)[None, :]
            if ROPE_ADD:
                ct = tl.load(COS + jj[:, None] * s_cos + ia[None, :]).to(f32)   # [BT, HALF]
                st = tl.load(SIN + jj[:, None] * s_sin + ia[None, :]).to(f32)
                cs = (c1[None, :] * ct - s1[None, :] * st) * inv_m
                sn = (s1[None, :] * ct + c1[None, :] * st) * inv_m
            else:
                pos = apos + 1 + jj
                cs = tl.load(COS + pos[:, None] * s_cos + ia[None, :]).to(f32)  # [BT, HALF]
                sn = tl.load(SIN + pos[:, None] * s_sin + ia[None, :]).to(f32)
            kra = ka * cs - kb * sn
            krb = kb * cs + ka * sn
            if DOT_BF16:
                s = (tl.dot(qa16, tl.trans(kra.to(tl.bfloat16)))
                     + tl.dot(qb16, tl.trans(krb.to(tl.bfloat16))))
            else:
                s = (tl.dot(qa16, tl.trans(kra.to(tl.float16)))
                     + tl.dot(qb16, tl.trans(krb.to(tl.float16))))
            if HAS_PASS:
                bp = tl.load(row + dbyte[None, :]).to(tl.int32)           # [BT, DB]
                cp_ = tl.reshape(tl.join(bp & 15, (bp >> 4) & 15), [BT, D]).to(f32)
                kp = akp[None, :] + cp_ * tl.load(kgs + dd).to(f32)[None, :] \
                    + tl.load(kgz + dd).to(f32)[None, :]
                kp = tl.where(pmask[None, :], kp, 0.0)
                if DOT_BF16:
                    s += tl.dot(qp16, tl.trans(kp.to(tl.bfloat16)))
                else:
                    s += tl.dot(qp16, tl.trans(kp.to(tl.float16)))
            s = s * scale
            s = tl.where(valid[None, :], s, float("-inf"))
            m_new = tl.maximum(m_i, tl.max(s, axis=1))
            alpha = tl.exp(m_i - m_new)
            pe = tl.exp(s - m_new[:, None])
            l_i = l_i * alpha + tl.sum(pe, axis=1)

            vb = tl.load(vc_base + jj[:, None] * s_vc_t + dbyte[None, :]).to(tl.int32)
            vcode = tl.reshape(tl.join(vb & 15, (vb >> 4) & 15), [BT, D]).to(f32)
            vsr = tl.load(vs_base + jj[:, None] * s_vs_t + gv[None, :]).to(f32)  # [BT, NVG]
            vzr = tl.load(vz_base + jj[:, None] * s_vs_t + gv[None, :]).to(f32)
            vs = tl.reshape(tl.broadcast_to(vsr[:, :, None], [BT, NVG, VG]), [BT, D])
            vz = tl.reshape(tl.broadcast_to(vzr[:, :, None], [BT, NVG, VG]), [BT, D])
            v = tl.where(valid[:, None], vcode * vs + vz, 0.0)               # [BT, D]
            if DOT_BF16:
                pv = tl.dot(pe.to(tl.bfloat16), v.to(tl.bfloat16))
            else:
                pv = tl.dot(pe.to(tl.float16), v.to(tl.float16))
            acc = acc * alpha[:, None] + pv
            m_i = m_new

        o = ((n * NSPLIT + sp) * H + h) * G
        tl.store(MO + o + gi, m_i, mask=gmask)
        tl.store(LO + o + gi, l_i, mask=gmask)
        tl.store(AO + (o + gi[:, None]) * D + dd[None, :], acc, mask=gmask[:, None])

    @triton.jit
    def _merge_window_kernel(
        Q, MO, LO, AO, DK, DV, CK, CV, OUT,
        s_dk_h, s_dk_t, s_dv_h, s_dv_t, s_ck_h, s_cv_h,
        scale, G, NS, L,
        H: tl.constexpr, D: tl.constexpr, GP: tl.constexpr, BL: tl.constexpr,
        HAS_WIN: tl.constexpr, HAS_CURR: tl.constexpr, PREC: tl.constexpr,
    ):
        # One program per KV head: fold the block partials (m, l, acc) together,
        # attend the exact window rows and the current token, normalise, and
        # write the output in the query's dtype. Replaces ~18 small torch ops.
        # The window dots run fp32; PREC follows torch's own matmul setting
        # ("tf32" when torch.backends.cuda.matmul.allow_tf32, which the runtime
        # turns on by default, else "ieee"), so they round as the torch merge's
        # fp32 bmm did.
        h = tl.program_id(0)
        gi = tl.arange(0, GP)
        dd = tl.arange(0, D)
        gmask = gi < G
        f32 = tl.float32
        q = tl.load(Q + (h * G + gi[:, None]) * D + dd[None, :],
                    mask=gmask[:, None], other=0.0).to(f32)                   # [GP, D]
        # Finite start, so an all -inf prefix never forms (-inf) - (-inf).
        m = tl.zeros([GP], f32) - 1.0e30
        l = tl.zeros([GP], f32)
        acc = tl.zeros([GP, D], f32)
        for i in range(0, NS):
            o = (i * H + h) * G
            mi = tl.load(MO + o + gi, mask=gmask, other=float("-inf"))
            li = tl.load(LO + o + gi, mask=gmask, other=0.0)
            ai = tl.load(AO + (o + gi[:, None]) * D + dd[None, :], mask=gmask[:, None],
                         other=0.0)
            mn = tl.maximum(m, mi)
            al = tl.exp(m - mn)
            be = tl.exp(mi - mn)
            l = l * al + li * be
            acc = acc * al[:, None] + ai * be[:, None]
            m = mn
        if HAS_WIN:
            r = tl.arange(0, BL)
            for r0 in range(0, L, BL):
                rr = r0 + r
                rv = rr < L
                k = tl.load(DK + h * s_dk_h + rr[:, None] * s_dk_t + dd[None, :],
                            mask=rv[:, None], other=0.0).to(f32)              # [BL, D]
                s = tl.dot(q, tl.trans(k), input_precision=PREC) * scale    # [GP, BL]
                s = tl.where(rv[None, :], s, float("-inf"))
                mn = tl.maximum(m, tl.max(s, axis=1))
                al = tl.exp(m - mn)
                pe = tl.exp(s - mn[:, None])
                v = tl.load(DV + h * s_dv_h + rr[:, None] * s_dv_t + dd[None, :],
                            mask=rv[:, None], other=0.0).to(f32)
                l = l * al + tl.sum(pe, axis=1)
                acc = acc * al[:, None] + tl.dot(pe, v, input_precision=PREC)
                m = mn
        if HAS_CURR:
            ck = tl.load(CK + h * s_ck_h + dd).to(f32)
            cv = tl.load(CV + h * s_cv_h + dd).to(f32)
            s = tl.sum(q * ck[None, :], axis=1) * scale
            mn = tl.maximum(m, s)
            al = tl.exp(m - mn)
            be = tl.exp(s - mn)
            l = l * al + be
            acc = acc * al[:, None] + be[:, None] * cv[None, :]
            m = mn
        out = acc / l[:, None]
        tl.store(OUT + (h * G + gi[:, None]) * D + dd[None, :],
                 out.to(OUT.dtype.element_ty), mask=gmask[:, None])

    @triton.jit
    def _reduce_partials_kernel(
        MO, LO, AO, M2, L2, A2, NS, RCH, G,
        H: tl.constexpr, D: tl.constexpr, GP: tl.constexpr,
    ):
        # One program per (KV head, chunk of RCH partials): fold them into one
        # (m, l, acc). The merge kernel then folds a few dozen chunks instead of
        # every split of every block one after another on H programs, which was
        # 0.3-0.7 ms per layer at 32k-512k (RTX 4070 SUPER, Dec 2026).
        h = tl.program_id(0)
        c = tl.program_id(1)
        gi = tl.arange(0, GP)
        dd = tl.arange(0, D)
        gmask = gi < G
        f32 = tl.float32
        m = tl.zeros([GP], f32) - 1.0e30
        l = tl.zeros([GP], f32)
        acc = tl.zeros([GP, D], f32)
        i1 = tl.minimum(NS, (c + 1) * RCH)
        for i in range(c * RCH, i1):
            o = (i * H + h) * G
            mi = tl.load(MO + o + gi, mask=gmask, other=float("-inf"))
            li = tl.load(LO + o + gi, mask=gmask, other=0.0)
            ai = tl.load(AO + (o + gi[:, None]) * D + dd[None, :], mask=gmask[:, None],
                         other=0.0)
            mn = tl.maximum(m, mi)
            al = tl.exp(m - mn)
            be = tl.exp(mi - mn)
            l = l * al + li * be
            acc = acc * al[:, None] + ai * be[:, None]
            m = mn
        o2 = (c * H + h) * G
        tl.store(M2 + o2 + gi, m, mask=gmask)
        tl.store(L2 + o2 + gi, l, mask=gmask)
        tl.store(A2 + (o2 + gi[:, None]) * D + dd[None, :], acc, mask=gmask[:, None])

    @triton.jit
    def _window_partials_kernel(
        Q, DK, DV, M2, L2, A2,
        s_dk_h, s_dk_t, s_dv_h, s_dv_t,
        scale, G, L, WCH, OFF, LPTR,
        H: tl.constexpr, D: tl.constexpr, GP: tl.constexpr, BL: tl.constexpr,
        PREC: tl.constexpr, HAS_LPTR: tl.constexpr = False,
    ):
        # The exact window as partials, WCH rows per program, written after the
        # block chunks (slot OFF + c): the same arithmetic as the merge kernel's
        # window loop, spread over the GPU instead of H programs.
        h = tl.program_id(0)
        c = tl.program_id(1)
        gi = tl.arange(0, GP)
        dd = tl.arange(0, D)
        r = tl.arange(0, BL)
        gmask = gi < G
        f32 = tl.float32
        q = tl.load(Q + (h * G + gi[:, None]) * D + dd[None, :],
                    mask=gmask[:, None], other=0.0).to(f32)
        m = tl.zeros([GP], f32) - 1.0e30
        l = tl.zeros([GP], f32)
        acc = tl.zeros([GP, D], f32)
        if HAS_LPTR:            # the CUDA-graph decode: the window length lives on the device
            L = tl.load(LPTR)
        r1 = tl.minimum(L, (c + 1) * WCH)
        for r0 in range(c * WCH, r1, BL):
            rr = r0 + r
            rv = rr < r1
            k = tl.load(DK + h * s_dk_h + rr[:, None] * s_dk_t + dd[None, :],
                        mask=rv[:, None], other=0.0).to(f32)
            s = tl.dot(q, tl.trans(k), input_precision=PREC) * scale
            s = tl.where(rv[None, :], s, float("-inf"))
            mn = tl.maximum(m, tl.max(s, axis=1))
            al = tl.exp(m - mn)
            pe = tl.exp(s - mn[:, None])
            v = tl.load(DV + h * s_dv_h + rr[:, None] * s_dv_t + dd[None, :],
                        mask=rv[:, None], other=0.0).to(f32)
            l = l * al + tl.sum(pe, axis=1)
            acc = acc * al[:, None] + tl.dot(pe, v, input_precision=PREC)
            m = mn
        o2 = ((OFF + c) * H + h) * G
        tl.store(M2 + o2 + gi, m, mask=gmask)
        tl.store(L2 + o2 + gi, l, mask=gmask)
        tl.store(A2 + (o2 + gi[:, None]) * D + dd[None, :], acc, mask=gmask[:, None])


_SM = {}


def _sm_count(dev) -> int:
    i = dev.index if dev.index is not None else torch.cuda.current_device()
    if i not in _SM:
        _SM[i] = torch.cuda.get_device_properties(i).multi_processor_count
    return _SM[i]


_CAP = {}


def _capability(dev) -> tuple:
    i = dev.index if dev.index is not None else torch.cuda.current_device()
    if i not in _CAP:
        _CAP[i] = tuple(torch.cuda.get_device_capability(i))
    return _CAP[i]


# -- Launch configurations, discovered per GPU instead of fixed ---------------
# Tile sizes and warp counts are tried in order of preference and the first one
# this GPU compiles and launches is remembered per (kernel, device, shape). A
# configuration can fail on one card and not another -- shared memory per block
# is 64 KB on a T4, ~100 KB on consumer Ampere/Ada, 164-227 KB on A100/H100 --
# so nothing here is sized to one card. If no configuration runs, the caller
# falls back to the PyTorch merge, or declines the step (partials), which the
# materialise path then serves.
_CFG = {}
_NONE = object()
_CFG_WARNED = set()


def _first_that_runs(key, configs, launch) -> bool:
    c = _CFG.get(key)
    if c is _NONE:
        return False
    if c is not None:
        launch(c)
        return True
    errs = []
    for cfg in configs:
        try:
            launch(cfg)
        except Exception as e:                                   # noqa: BLE001
            # Compile/launch-time refusals (OutOfResources, an unsupported
            # dtype on this architecture) raise before the kernel runs, so
            # nothing was written; try the next configuration.
            errs.append(f"{cfg}: {type(e).__name__}: {str(e)[:160]}")
            continue
        _CFG[key] = cfg
        return True
    _CFG[key] = _NONE
    if key[0] not in _CFG_WARNED:
        _CFG_WARNED.add(key[0])
        import sys as _sys
        print(f"[DKV] codes_attend: no {key[0]} configuration runs on this GPU "
              f"({key}); using the fallback path. Tried: " + " | ".join(errs),
              file=_sys.stderr, flush=True)
    return False


def _warp_order(D: int):
    return (4, 8) if D <= 128 else (8, 4)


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
    if akv.dtype == torch.bfloat16 and _capability(akv.device) < (8, 0):
        return "bf16 tensor-core dots need sm_80 or newer"
    return None


_HALVES_OK = {}


def _halves_ok(cos: torch.Tensor, sin: torch.Tensor) -> bool:
    """Whether the v2 kernel's half-width cos/sin read is exact for this table.

    rotate_half tables are cat([f, f]) by construction (HF's rotary, partial
    rotary included), so the two halves are equal. Checked, not assumed: once
    per table, keyed on its storage (decode slices the session's cached table,
    so this is one check per session). An unequal table keeps the original
    kernel, which reads both halves.
    """
    RD = int(cos.shape[-1])
    if RD % 2 or RD // 2 < 16 or (RD // 2) & (RD // 2 - 1):
        return False
    key = (cos.data_ptr(), sin.data_ptr(), RD, cos.stride(0))
    ok = _HALVES_OK.get(key)
    if ok is None:
        h = RD // 2
        ok = bool(torch.equal(cos[:, :h], cos[:, h:]) and torch.equal(sin[:, :h], sin[:, h:]))
        if len(_HALVES_OK) > 256:
            _HALVES_OK.clear()
        _HALVES_OK[key] = ok
    return ok


def _splits(N: int, H: int, T: int, dev) -> int:
    """Row splits per block: about DKV_CODES_ROWS (default 64) rows per program,
    at most 16 splits; DKV_CODES_ROWS=0 restores the old rule (about 4 programs
    per SM, at most 8 splits).

    Dec 2026, RTX 4070 SUPER, 8 KV heads x D128, 1,024-row blocks, every block
    read: the kernel is latency-bound (gathers, one stage), so more and shorter
    programs keep more loads in flight. The old rule gave one split from ~28
    blocks up: 1.87 ms at 128k (126 blocks) vs 0.98-1.01 ms at 8-16 splits,
    7.0 vs 3.8 ms at 512k. Tiles stay 32 rows, so a split is at least one."""
    rows = int(os.environ.get("DKV_CODES_ROWS", "64"))
    S = 1
    if rows <= 0:
        target = 4 * _sm_count(dev)
        while S < 8 and N * H * S < target and (T // (2 * S)) >= 32:
            S *= 2
        return S
    while S < 16 and -(-T // S) > rows and (T // (2 * S)) >= 32:
        S *= 2
    return S


def _partials_warps(D: int):
    """Warps for the block-partials kernel, preferred first: 2 at D <= 128
    (best at every size measured above), 4 then 8 at D = 256."""
    return (2, 4, 8) if D <= 128 else (4, 8)


def _launch_partials(q_g, p, bi, ai, seq, cos, sin, scale, seq_by_pool: bool, ncnt=None):
    """Run the block-partials kernel: v2 when the table allows it, else v1.

    Returns (MO, LO, AO, S), or None when neither kernel has a configuration
    that runs on this GPU (the caller then declines the step).
    """
    st = p.codec_state
    H, G, D = q_g.shape
    N = int(bi.numel())
    RD = int(cos.shape[-1])
    dev = q_g.device
    kc, ks, kz = st["kq_codes"], st["kq_scale"], st["kq_zero"]
    T = int(kc.shape[1])
    S = _splits(N, H, T, dev)
    CH = ((T + S - 1) // S + 31) // 32 * 32
    MO = torch.empty((N * S, H, G), device=dev, dtype=torch.float32)
    LO = torch.empty_like(MO)
    AO = torch.empty((N * S, H, G, D), device=dev, dtype=torch.float32)
    if N == 0:
        return MO, LO, AO, S
    if ncnt is not None and not (os.environ.get("DKV_CODES_KERNEL", "2") == "2" and _halves_ok(cos, sin)):
        return None             # the live count is read by the v2 kernel only
    vc, vs, vz = st["vq_codes"], st["vq_scale"], st["vq_zero"]
    akv = p.anchors_KV
    GP = max(16, triton.next_power_of_2(G))
    strides = (kc.stride(0), kc.stride(1), kc.stride(2),
               ks.stride(0), ks.stride(1), ks.stride(2),
               vc.stride(0), vc.stride(1), vc.stride(2),
               vs.stride(0), vs.stride(1), vs.stride(2),
               akv.stride(0), akv.stride(1), akv.stride(2),
               cos.stride(0), sin.stride(0))
    dot_bf16 = akv.dtype == torch.bfloat16
    v2 = os.environ.get("DKV_CODES_KERNEL", "2") == "2" and _halves_ok(cos, sin)
    # DKV_CODES_ROPE_ADD=1 (OFF by default): rotate by angle addition from the
    # table's first T rows (see the kernel). Dec 2026, RTX 4070 SUPER: 0-11%
    # faster (most at 512k, every block read), but it rounds differently from
    # the table: at positions near 1M the output moves 0.01-0.027 from the
    # table's reference (0.002 with the table). Not worth it by default.
    rope_add = os.environ.get("DKV_CODES_ROPE_ADD", "0") == "1" and cos.shape[0] >= T
    v1_args = {}

    def launch(cfg):
        kern, warps = cfg
        # BT stays 32 (one key-scale group per tile; a 16-row v2 tile gave
        # wrong results under Triton 3.6). num_stages=1: the loop's loads are
        # gathers, and staging them only costs shared memory.
        if kern == "v2":
            _codes_attend_kernel_v2[(N, H, S)](
                q_g, kc, ks, kz, vc, vs, vz, akv, bi, ai, seq, cos, sin, MO, LO, AO,
                *strides, float(scale), G, CH, S, ncnt if ncnt is not None else bi,
                H=H, D=D, RD=RD, GP=GP, BT=32, VG=32, KG=32, HAS_CNT=ncnt is not None,
                DOT_BF16=dot_bf16, HAS_PASS=RD < D, SEQ_BY_POOL=seq_by_pool,
                ROPE_ADD=rope_add,
                num_warps=warps, num_stages=1,
            )
        else:
            if not v1_args:
                v1_args["q"] = q_g.float().contiguous()
                v1_args["seq"] = (seq[bi] if seq_by_pool else seq).to(torch.int32).contiguous()
            _codes_attend_kernel[(N, H, S)](
                v1_args["q"], kc, ks, kz, vc, vs, vz, akv, bi, ai, v1_args["seq"],
                cos, sin, MO, LO, AO, *strides, float(scale), G, CH, S,
                H=H, D=D, RD=RD, GP=GP, BT=32, VG=32, DOT_BF16=dot_bf16,
                num_warps=warps, num_stages=1,
            )

    configs = ([("v2", w) for w in _partials_warps(D)] if v2 else []) + \
        [("v1", w) for w in _warp_order(D)]
    if ncnt is not None:
        configs = [c for c in configs if c[0] == "v2"]
    key = ("partials", dev.index, H, G, D, RD, str(akv.dtype), str(q_g.dtype), v2,
           seq_by_pool, rope_add, ncnt is not None)
    if not _first_that_runs(key, configs, launch):
        return None
    return MO, LO, AO, S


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
    r = _launch_partials(q_g.contiguous(), p, block_indices.contiguous(),
                         anchor_indices.contiguous(), seq_lens.contiguous(),
                         cos, sin, scale, seq_by_pool=False)
    if r is None:
        raise RuntimeError("codes_attend: no kernel configuration runs on this GPU")
    return r[0], r[1], r[2]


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
                       curr_kv=None) -> Optional[torch.Tensor]:
    """Attention of one decode query over [routed codes blocks | window].

    q [1, H_q, 1, D] (rotated, query heads kv-major) -> [1, H_q, 1, D], or None
    when no kernel configuration runs on this GPU (the caller serves the step
    another way).
    """
    p = _base_pool(pool)
    H_q, D = q.shape[1], q.shape[-1]
    G = max(1, int(num_key_value_groups))
    H = H_q // G
    scale = attn_scale if attn_scale is not None else 1.0 / (D ** 0.5)
    cos = cos_all.reshape(-1, cos_all.shape[-1])
    sin = sin_all.reshape(-1, sin_all.shape[-1])
    # Indices as given (int32 or int64): both kernels widen them on load, so no
    # cast launch per layer.
    bi = block_indices if block_indices.is_contiguous() else block_indices.contiguous()
    ai = anchor_indices if anchor_indices.is_contiguous() else anchor_indices.contiguous()
    win = bool(dense_k is not None and dense_len and dense_len > 0)
    ck = cv = None
    if curr_kv is not None:
        ck, cv = curr_kv[0][0], curr_kv[1][0]                          # [H, 1, D]
    q_g = q.reshape(H, G, D)
    if not q_g.is_contiguous():
        q_g = q_g.contiguous()
    # Block partials: reads seq_lens through the block index (no host gather).
    r = _launch_partials(q_g, p, bi, ai, p.seq_lens, cos, sin, scale, seq_by_pool=True)
    if r is None:
        return None
    MO, LO, AO, S = r
    fused_merge = (os.environ.get("DKV_CODES_KERNEL", "2") == "2"
                   and (not win or (dense_k.stride(-1) == 1 and dense_v.stride(-1) == 1))
                   and (ck is None or (ck.stride(-1) == 1 and cv.stride(-1) == 1)))
    if fused_merge:
        # One launch for partials + window + current token, output in q's dtype.
        out = torch.empty((H, G, D), device=q.device, dtype=q.dtype)
        GP = max(16, triton.next_power_of_2(G))
        dk = dense_k[0] if win else MO
        dv = dense_v[0] if win else MO
        # The window dots follow torch's fp32-matmul setting, and TF32 exists
        # only from sm_80; older GPUs get exact fp32 dots, as cuBLAS gives them.
        prec = ("tf32" if torch.backends.cuda.matmul.allow_tf32
                and _capability(q.device) >= (8, 0) else "ieee")

        # Parallel merge (DKV_CODES_PAR_MERGE=1, default): fold the block
        # partials in chunks and the window in row ranges, each on its own
        # programs, so the final merge kernel folds a few dozen slots. The old
        # single merge (=0) runs H programs through every partial and every
        # window row in sequence.
        par = os.environ.get("DKV_CODES_PAR_MERGE", "1") == "1"
        src = (MO, LO, AO, int(MO.shape[0]))

        def reduce_into(bl, warps):
            NS = int(MO.shape[0])
            RCH = max(8, -(-NS // 48)) if NS else 1
            C1 = -(-NS // RCH) if NS else 0
            WCH = 256
            C2 = -(-int(dense_len) // WCH) if win else 0
            M2 = torch.empty((C1 + C2, H, G), device=q.device, dtype=torch.float32)
            L2 = torch.empty_like(M2)
            A2 = torch.empty((C1 + C2, H, G, D), device=q.device, dtype=torch.float32)
            if C1:
                _reduce_partials_kernel[(H, C1)](MO, LO, AO, M2, L2, A2, NS, RCH, G,
                                                 H=H, D=D, GP=GP, num_warps=4)
            if C2:
                _window_partials_kernel[(H, C2)](
                    q_g, dk, dv, M2, L2, A2, dk.stride(0), dk.stride(1), dv.stride(0),
                    dv.stride(1), float(scale), G, int(dense_len), WCH, C1, dk,
                    H=H, D=D, GP=GP, BL=bl, PREC=prec, num_warps=warps)
            return M2, L2, A2, C1 + C2

        def launch(cfg):
            bl, warps = cfg
            if par:
                mo, lo, ao, ns = reduce_into(bl, warps)
                w_ = False
            else:
                mo, lo, ao, ns = src
                w_ = win
            _merge_window_kernel[(H,)](
                q_g, mo, lo, ao, dk, dv,
                ck if ck is not None else mo, cv if cv is not None else mo, out,
                dk.stride(0) if w_ else 0, dk.stride(1) if w_ else 0,
                dv.stride(0) if w_ else 0, dv.stride(1) if w_ else 0,
                ck.stride(0) if ck is not None else 0, cv.stride(0) if cv is not None else 0,
                float(scale), G, ns, int(dense_len) if w_ else 0,
                H=H, D=D, GP=GP, BL=bl, HAS_WIN=w_, HAS_CURR=ck is not None, PREC=prec,
                num_warps=warps,
            )

        # Largest window tile first; at head_dim 256 a 32-row fp32 tile needs
        # ~117 KB of shared memory, which some GPUs have and some do not.
        configs = [(bl, w) for bl in (32, 16) for w in _warp_order(D)]
        key = ("merge", q.device.index, H, G, D, str(q.dtype), str(dk.dtype), win,
               ck is not None, prec, par)
        if _first_that_runs(key, configs, launch):
            return out.reshape(1, H_q, 1, D)
    out = merge_with_window(MO, LO, AO, q_g.float(), dense_k, dense_v, dense_len, scale,
                            curr_kv=curr_kv)
    return out.to(q.dtype).reshape(1, H_q, 1, D)


def codes_static_attend(q: torch.Tensor, pool, slots: torch.Tensor, anchors: torch.Tensor,
                        count: torch.Tensor, cos_all: torch.Tensor, sin_all: torch.Tensor,
                        win_k: torch.Tensor, win_v: torch.Tensor, win_len: torch.Tensor,
                        num_key_value_groups: int,
                        attn_scale: Optional[float]) -> Optional[torch.Tensor]:
    """codes_fused_attend with every size fixed, for the CUDA-graph decode.

    slots / anchors [CAP] (int32): the routed-slot buffer, of which the first
    count[0] entries are live; win_k / win_v [H_kv, W, D]: the rotated window
    ring, of which the first win_len[0] rows are live (the current token
    included). Launch sizes depend only on CAP and W, never on the live counts,
    and nothing syncs, so a captured graph stays right as routing and the window
    change between replays. Same arithmetic as codes_fused_attend's parallel
    merge. Returns [1, H_q, 1, D] in q's dtype, or None when no kernel
    configuration runs on this GPU (the caller keeps the eager path).
    """
    p = _base_pool(pool)
    H_q, D = q.shape[1], q.shape[-1]
    G = max(1, int(num_key_value_groups))
    H = H_q // G
    scale = attn_scale if attn_scale is not None else 1.0 / (D ** 0.5)
    cos = cos_all.reshape(-1, cos_all.shape[-1])
    sin = sin_all.reshape(-1, sin_all.shape[-1])
    q_g = q.reshape(H, G, D)
    if not q_g.is_contiguous():
        q_g = q_g.contiguous()
    r = _launch_partials(q_g, p, slots, anchors, p.seq_lens, cos, sin, scale,
                         seq_by_pool=True, ncnt=count)
    if r is None:
        return None
    MO, LO, AO, S = r
    out = torch.empty((H, G, D), device=q.device, dtype=q.dtype)
    GP = max(16, triton.next_power_of_2(G))
    prec = ("tf32" if torch.backends.cuda.matmul.allow_tf32
            and _capability(q.device) >= (8, 0) else "ieee")
    NS = int(MO.shape[0])
    RCH = max(8, -(-NS // 48))
    C1 = -(-NS // RCH)
    WCH = 256
    C2 = -(-int(win_k.shape[1]) // WCH)
    M2 = torch.empty((C1 + C2, H, G), device=q.device, dtype=torch.float32)
    L2 = torch.empty_like(M2)
    A2 = torch.empty((C1 + C2, H, G, D), device=q.device, dtype=torch.float32)

    def launch(cfg):
        bl, warps = cfg
        _reduce_partials_kernel[(H, C1)](MO, LO, AO, M2, L2, A2, NS, RCH, G,
                                         H=H, D=D, GP=GP, num_warps=4)
        _window_partials_kernel[(H, C2)](
            q_g, win_k, win_v, M2, L2, A2, win_k.stride(0), win_k.stride(1),
            win_v.stride(0), win_v.stride(1), float(scale), G, 0, WCH, C1, win_len,
            H=H, D=D, GP=GP, BL=bl, PREC=prec, HAS_LPTR=True, num_warps=warps)
        _merge_window_kernel[(H,)](
            q_g, M2, L2, A2, win_k, win_v, M2, M2, out, 0, 0, 0, 0, 0, 0,
            float(scale), G, C1 + C2, 0,
            H=H, D=D, GP=GP, BL=bl, HAS_WIN=False, HAS_CURR=False, PREC=prec,
            num_warps=warps)

    configs = [(bl, w) for bl in (32, 16) for w in _warp_order(D)]
    key = ("static", q.device.index, H, G, D, str(q.dtype), str(win_k.dtype), prec)
    if _first_that_runs(key, configs, launch):
        return out.reshape(1, H_q, 1, D)
    return None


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
