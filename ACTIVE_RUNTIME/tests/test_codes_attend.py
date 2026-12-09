"""The fused codes-store decode kernel against a direct fp32 reference.

The reference rebuilds every routed row from the pool's own (de)quantizers,
rotates it at its absolute position and runs one softmax over
[routed rows | window]; the kernel must agree to fp32 rounding.
"""
import os
import sys
import types

import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


def _rope_tables(n_pos, rd, base=10000.0, device="cuda"):
    inv = 1.0 / (base ** (torch.arange(0, rd, 2, device=device).float() / rd))
    f = torch.outer(torch.arange(n_pos, device=device).float(), inv)
    emb = torch.cat([f, f], dim=-1)
    return emb.cos(), emb.sin()


def _make_pool(P, T, H, D, seq, anchors_pos, dtype=torch.float16, seed=0):
    from runtime.native_block_pool import (quantize_keys_per_channel,
                                           quantize_values_per_token)
    g = torch.Generator(device="cuda").manual_seed(seed)
    dev = "cuda"
    # Key deltas with per-channel structure (outlier channels), values per token.
    chan = torch.randn(1, 1, H, D, device=dev, generator=g) * 3
    kd = torch.randn(P, T, H, D, device=dev, generator=g) * 0.5 + chan
    vv = torch.randn(P, T, H, D, device=dev, generator=g)
    kc, ks, kz = quantize_keys_per_channel(kd, 4, 32)
    vc, vs, vz = quantize_values_per_token(vv, 4, 32)
    akv = torch.randn(P, 2, H, D, device=dev, generator=g).to(dtype)
    st = {"kq_codes": kc, "kq_scale": ks, "kq_zero": kz,
          "vq_codes": vc, "vq_scale": vs, "vq_zero": vz}
    codec = types.SimpleNamespace(name="codes", key_bits=4, value_bits=4,
                                  kq_group=32, vq_group=32)
    return types.SimpleNamespace(codec=codec, codec_state=st, anchors_KV=akv,
                                 seq_lens=seq.to(dev), head_dim=D, num_kv_heads=H)


@pytest.mark.parametrize("H,G,D,RD", [(8, 4, 128, 128), (4, 4, 256, 64), (2, 6, 128, 128)])
@pytest.mark.parametrize("window", [True, False])
def test_kernel_matches_reference(H, G, D, RD, window):
    from native_core.sparse_decode.codes_attend import (applies, codes_fused_attend,
                                                        reference_attend)
    P, T, N = 24, 1024, 12
    seq = torch.randint(1, T + 1, (P,))
    seq[3] = 17          # partial first tile
    seq[5] = T           # full block
    seq[7] = 0           # anchor only
    seq[9] = 33          # one row into the second tile
    anc = torch.arange(P) * (T + 1) + 5
    pool = _make_pool(P, T, H, D, seq, anc)
    assert applies(pool) is None
    bi = torch.tensor([3, 5, 7, 9, 0, 1, 2, 11, 13, 17, 20, 23], device="cuda")[:N]
    ai = anc.to("cuda")[bi]
    cos, sin = _rope_tables(P * (T + 1) + 64, RD)
    q = torch.randn(1, H * G, 1, D, device="cuda", dtype=torch.bfloat16)
    L = 300
    dk = torch.randn(1, H, 512, D, device="cuda", dtype=torch.float16) if window else None
    dv = torch.randn(1, H, 512, D, device="cuda", dtype=torch.float16) if window else None
    scale = 0.0078125 if D == 128 else None        # a non-default scale too
    out = codes_fused_attend(q, pool, bi, ai, cos.unsqueeze(0), sin.unsqueeze(0),
                             dk, dv, L if window else 0, G, scale)
    ref = reference_attend(q, pool, bi, ai, cos.unsqueeze(0), sin.unsqueeze(0),
                           dk, dv, L if window else 0, G, scale)
    err = (out.float() - ref.float()).abs().max().item()
    assert out.shape == (1, H * G, 1, D)
    assert torch.isfinite(out).all()
    assert err < 2e-2, err                 # bf16 output rounding; fp32 inside


def test_fp32_merge_is_close_to_fp32_reference():
    # Compare before any output cast. Dequant, RoPE and the softmax are fp32;
    # the two dots take 16-bit operands with fp32 accumulation (as attend_fast
    # does), so agreement is to fp16 operand rounding, not to fp32.
    from native_core.sparse_decode.codes_attend import (codes_block_partials,
                                                        merge_with_window,
                                                        reference_attend)
    H, G, D, RD, P, T = 4, 4, 256, 64, 10, 1024
    seq = torch.randint(1, T + 1, (P,))
    anc = torch.arange(P) * (T + 1)
    pool = _make_pool(P, T, H, D, seq, anc, seed=3)
    bi = torch.arange(P, device="cuda")
    ai = anc.to("cuda")
    cos, sin = _rope_tables(P * (T + 1) + 8, RD)
    q = torch.randn(1, H * G, 1, D, device="cuda", dtype=torch.float32)
    qg = q.reshape(H, G, D)
    sc = 1.0 / D ** 0.5
    MO, LO, AO = codes_block_partials(qg, pool, bi, ai, pool.seq_lens.to(torch.int32),
                                      cos, sin, sc)
    out = merge_with_window(MO, LO, AO, qg, None, None, 0, sc)
    ref = reference_attend(q, pool, bi, ai, cos, sin, None, None, 0, G, None)
    assert (out.reshape(-1) - ref.reshape(-1)).abs().max().item() < 1e-3


def test_curr_kv_is_one_more_row():
    from native_core.sparse_decode.codes_attend import codes_fused_attend, reference_attend
    H, G, D, P, T = 2, 2, 128, 6, 1024
    seq = torch.full((P,), 100)
    anc = torch.arange(P) * (T + 1)
    pool = _make_pool(P, T, H, D, seq, anc, seed=5)
    bi = torch.arange(P, device="cuda")
    cos, sin = _rope_tables(P * (T + 1) + 8, D)
    q = torch.randn(1, H * G, 1, D, device="cuda")
    ck = torch.randn(1, H, 1, D, device="cuda")
    cv = torch.randn(1, H, 1, D, device="cuda")
    out = codes_fused_attend(q, pool, bi, anc.cuda(), cos, sin, None, None, 0, G, None,
                             curr_kv=(ck, cv))
    ref = reference_attend(q, pool, bi, anc.cuda(), cos, sin, ck, cv, 1, G, None)
    assert (out - ref).abs().max().item() < 3e-3      # fp16 dot operands


def test_applies_refuses_other_stores():
    from native_core.sparse_decode.codes_attend import applies
    pool = types.SimpleNamespace(codec=types.SimpleNamespace(name="lowrank"))
    assert applies(pool) == "not the codes store"


def test_unequal_table_halves_use_the_original_kernel():
    # The v2 kernel reads cos/sin at half width, which is exact only when the
    # table's two halves are equal (rotate_half tables). A table that is not
    # must fall back to the original kernel and still match the reference.
    from native_core.sparse_decode import codes_attend as ca
    H, G, D, P, T = 2, 4, 128, 6, 1024
    seq = torch.randint(1, T + 1, (P,))
    anc = torch.arange(P) * (T + 1)
    pool = _make_pool(P, T, H, D, seq, anc, seed=7)
    bi = torch.arange(P, device="cuda")
    cos, sin = _rope_tables(P * (T + 1) + 8, D)
    cos = cos.clone()
    sin = sin.clone()
    cos[:, D // 2:] = torch.roll(cos[:, D // 2:], 1, dims=-1)   # halves differ
    assert not ca._halves_ok(cos, sin)
    q = torch.randn(1, H * G, 1, D, device="cuda")
    out = ca.codes_fused_attend(q, pool, bi, anc.cuda(), cos, sin, None, None, 0, G, None)
    ref = ca.reference_attend(q, pool, bi, anc.cuda(), cos, sin, None, None, 0, G, None)
    assert (out - ref).abs().max().item() < 3e-3


def test_int32_block_indices():
    from native_core.sparse_decode.codes_attend import codes_fused_attend, reference_attend
    H, G, D, P, T = 4, 2, 128, 8, 1024
    seq = torch.randint(1, T + 1, (P,))
    anc = torch.arange(P) * (T + 1)
    pool = _make_pool(P, T, H, D, seq, anc, seed=9)
    bi = torch.tensor([6, 1, 3], device="cuda", dtype=torch.int32)
    ai = anc.cuda()[bi.long()].to(torch.int32)
    cos, sin = _rope_tables(P * (T + 1) + 8, D)
    q = torch.randn(1, H * G, 1, D, device="cuda")
    out = codes_fused_attend(q, pool, bi, ai, cos, sin, None, None, 0, G, None)
    ref = reference_attend(q, pool, bi.long(), ai.long(), cos, sin, None, None, 0, G, None)
    assert (out - ref).abs().max().item() < 3e-3


def _window_mgr(H, D, cap):
    from native_core.kv_runtime_manager import KVRuntimeManager
    m = KVRuntimeManager.__new__(KVRuntimeManager)
    m.decode_workspace = {}
    m.kv_heads, m.head_dim, m.max_dense_len = H, D, cap
    m.device = torch.device("cuda")
    m._dense_trim_warned = True
    return m


def test_window_append_equals_full_repack(monkeypatch):
    # Appending decode rows to the newest block copies only the new rows; the
    # assembled window must equal a full repack exactly, step after step.
    from native_core.kv_runtime_manager import KVRuntimeManager
    H, D, cap = 2, 64, 256
    g = torch.Generator(device="cuda").manual_seed(0)

    def blk(anchor, n, ring=None):
        b = types.SimpleNamespace(anchor_idx=anchor, dirty=True)
        b.anchor_kv = torch.randn(1, 2, H, D, device="cuda", generator=g, dtype=torch.float16)
        if ring is None:
            b.active_k = torch.randn(1, H, n, D, device="cuda", generator=g, dtype=torch.float16)
            b.active_v = torch.randn(1, H, n, D, device="cuda", generator=g, dtype=torch.float16)
        else:
            b._rk, b._rv = ring
            b.active_k, b.active_v = b._rk[:, :, :n], b._rv[:, :, :n]
            b._active_fill = n
        return b

    ring = (torch.randn(1, H, 128, D, device="cuda", generator=g, dtype=torch.float16),
            torch.randn(1, H, 128, D, device="cuda", generator=g, dtype=torch.float16))
    blocks = [blk(0, 40), blk(41, 50), blk(92, 10, ring)]
    inc, full = _window_mgr(H, D, cap), _window_mgr(H, D, cap)
    for step in range(6):
        monkeypatch.setenv("DKV_DENSE_APPEND", "1")
        ki, vi, li = KVRuntimeManager.assemble_dense_window_kv(inc, "s", 0, blocks, torch.float16)[:3]
        for b in blocks:
            b.dirty = True                      # the full repack rewrites everything
        monkeypatch.setenv("DKV_DENSE_APPEND", "0")
        kf, vf, lf = KVRuntimeManager.assemble_dense_window_kv(full, "s", 0, blocks, torch.float16)[:3]
        assert li == lf
        assert torch.equal(ki[:, :, :li], kf[:, :, :lf])
        assert torch.equal(vi[:, :, :li], vf[:, :, :lf])
        # one decode step: append a row in place, as the ingest fast path does
        last = blocks[-1]
        n = last._active_fill + 1
        last.active_k, last.active_v = last._rk[:, :, :n], last._rv[:, :, :n]
        last._active_fill = n
        last.dirty = True


def test_configs_fall_back_when_a_gpu_refuses_them(monkeypatch, capsys):
    # Tile and warp choices are discovered per GPU: a configuration this GPU
    # refuses (shared memory, dtype support) moves on to the next, then to the
    # original kernel, then to the torch merge -- and None when no partials
    # kernel runs at all, so the caller can serve the step another way.
    from native_core.sparse_decode import codes_attend as ca
    H, G, D, P, T = 2, 4, 128, 6, 1024
    seq = torch.randint(1, T + 1, (P,))
    anc = torch.arange(P) * (T + 1)
    pool = _make_pool(P, T, H, D, seq, anc, seed=11)
    bi = torch.arange(P, device="cuda")
    cos, sin = _rope_tables(P * (T + 1) + 8, D)
    q = torch.randn(1, H * G, 1, D, device="cuda")
    dk = torch.randn(1, H, 200, D, device="cuda", dtype=torch.float16)
    dv = torch.randn(1, H, 200, D, device="cuda", dtype=torch.float16)
    ref = ca.reference_attend(q, pool, bi, anc.cuda(), cos, sin, dk, dv, 150, G, None)

    class Refuses:
        def __getitem__(self, grid):
            def run(*a, **k):
                raise RuntimeError("out of resource: shared memory (simulated)")
            return run

    def go():
        ca._CFG.clear()
        return ca.codes_fused_attend(q, pool, bi, anc.cuda(), cos, sin, dk, dv, 150, G, None)

    monkeypatch.setattr(ca, "_codes_attend_kernel_v2", Refuses())     # v2 refused -> v1
    assert (go() - ref).abs().max().item() < 3e-3
    monkeypatch.setattr(ca, "_merge_window_kernel", Refuses())        # merge -> torch
    assert (go() - ref).abs().max().item() < 3e-3
    monkeypatch.setattr(ca, "_codes_attend_kernel", Refuses())        # nothing runs
    assert go() is None
    ca._CFG.clear()


@pytest.mark.parametrize("par,rows", [("0", "0"), ("1", "64"), ("1", "128")])
def test_parallel_merge_and_splits_match_reference(monkeypatch, par, rows):
    # Dec 2026 launch changes: more row splits per block (DKV_CODES_ROWS) and
    # the parallel merge (DKV_CODES_PAR_MERGE) only move work between programs;
    # the answer must not change. Many blocks, so the merge folds several chunks,
    # and a window longer than one window chunk (256 rows).
    from native_core.sparse_decode.codes_attend import codes_fused_attend, reference_attend
    monkeypatch.setenv("DKV_CODES_PAR_MERGE", par)
    monkeypatch.setenv("DKV_CODES_ROWS", rows)
    H, G, D, P, T = 8, 4, 128, 64, 1024
    seq = torch.full((P,), T)
    seq[5] = 17
    anc = torch.arange(P) * (T + 1)
    pool = _make_pool(P, T, H, D, seq, anc, seed=7)
    bi = torch.arange(P, device="cuda")
    cos, sin = _rope_tables(P * (T + 1) + 64, D)
    q = torch.randn(1, H * G, 1, D, device="cuda", dtype=torch.bfloat16)
    dk = torch.randn(1, H, 1000, D, device="cuda", dtype=torch.float16)
    dv = torch.randn(1, H, 1000, D, device="cuda", dtype=torch.float16)
    out = codes_fused_attend(q, pool, bi, anc.cuda(), cos, sin, dk, dv, 900, G, None)
    ref = reference_attend(q, pool, bi, anc.cuda(), cos, sin, dk, dv, 900, G, None)
    assert (out.float() - ref.float()).abs().max().item() < 2e-2


@pytest.mark.parametrize("start", [0, 1_000_000])
def test_rope_by_angle_addition(monkeypatch, start):
    # DKV_CODES_ROPE_ADD=1 (off by default): the same rotation from the table's
    # first T rows. At small positions it agrees with the table as the table
    # path does; near 1M it rounds differently (measured 0.01-0.027), hence the
    # looser bound there and the default off. A scaled (YaRN-style) table too.
    from native_core.sparse_decode.codes_attend import codes_fused_attend, reference_attend
    monkeypatch.setenv("DKV_CODES_ROPE_ADD", "1")
    H, G, D, P, T = 8, 4, 128, 12, 1024
    seq = torch.full((P,), T)
    anc = start + torch.arange(P) * (T + 1)
    pool = _make_pool(P, T, H, D, seq, anc, seed=1)
    cos, sin = _rope_tables(start + P * (T + 1) + 64, D, base=500000.0)
    cos, sin = cos * 1.2, sin * 1.2
    q = torch.randn(1, H * G, 1, D, device="cuda", dtype=torch.bfloat16)
    bi = torch.arange(P, device="cuda")
    out = codes_fused_attend(q, pool, bi, anc.cuda(), cos, sin, None, None, 0, G, None)
    ref = reference_attend(q, pool, bi, anc.cuda(), cos, sin, None, None, 0, G, None)
    assert (out.float() - ref.float()).abs().max().item() < (2e-2 if start == 0 else 5e-2)


@pytest.mark.parametrize("H,G,D,RD", [(8, 3, 128, 128), (2, 6, 128, 64)])
def test_static_attend_matches_fused_and_replays(H, G, D, RD):
    """codes_static_attend (fixed-capacity buffers, live counts on the device)
    equals codes_fused_attend on the live prefix, and a CUDA graph captured once
    stays right when the routed count, the slots and the window length change."""
    from native_core.sparse_decode.codes_attend import codes_fused_attend, codes_static_attend
    P, T, CAP, W = 40, 1024, 32, 700
    seq = torch.randint(1, T + 1, (P,))
    seq[4] = 0
    anc = torch.arange(P) * (T + 1) + 3
    pool = _make_pool(P, T, H, D, seq, anc, seed=11)
    cos, sin = _rope_tables(P * (T + 1) + 64, RD)
    cos, sin = cos.unsqueeze(0), sin.unsqueeze(0)
    g = torch.Generator(device="cuda").manual_seed(5)
    q_buf = torch.randn(1, H * G, 1, D, device="cuda", dtype=torch.bfloat16)
    wk = torch.randn(H, W, D, device="cuda", dtype=torch.bfloat16, generator=g)
    wv = torch.randn(H, W, D, device="cuda", dtype=torch.bfloat16, generator=g)
    slots = torch.zeros(CAP, dtype=torch.int32, device="cuda")
    anchors = torch.zeros(CAP, dtype=torch.int32, device="cuda")
    count = torch.zeros(1, dtype=torch.int32, device="cuda")
    wlen = torch.zeros(1, dtype=torch.int32, device="cuda")

    def setup(n, L, seed):
        gg = torch.Generator().manual_seed(seed)
        bi = torch.randperm(P, generator=gg)[:n].to(torch.int32).cuda()
        slots.fill_(P - 1)                       # stale entries past the count
        anchors.fill_(0)
        slots[:n] = bi
        anchors[:n] = anc.cuda()[bi.long()].to(torch.int32)
        count.fill_(n)
        wlen.fill_(L)
        q_buf.copy_(torch.randn(1, H * G, 1, D, generator=gg).to(q_buf))
        return bi

    def ref(bi, L):
        return codes_fused_attend(q_buf, pool, bi, anc.cuda()[bi.long()], cos, sin,
                                  wk.unsqueeze(0), wv.unsqueeze(0), L, G, None)

    bi = setup(9, 300, 0)
    out = codes_static_attend(q_buf, pool, slots, anchors, count, cos, sin, wk, wv, wlen, G, None)
    assert (out.float() - ref(bi, 300).float()).abs().max().item() < 2e-2
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        gout = codes_static_attend(q_buf, pool, slots, anchors, count, cos, sin, wk, wv,
                                   wlen, G, None)
    for n, L, seed in ((1, 1, 1), (17, 450, 2), (CAP, W, 3), (5, 256, 4)):
        bi = setup(n, L, seed)
        graph.replay()
        torch.cuda.synchronize()
        err = (gout.float() - ref(bi, L).float()).abs().max().item()
        assert err < 2e-2, (n, L, err)


@pytest.mark.parametrize("H,G,D,RD", [(8, 3, 128, 128), (2, 6, 128, 64)])
def test_static_attend_dead_slots_read_nothing(H, G, D, RD):
    """Slots past the live count hold -1 (lean_decode's cleared entries). The
    kernel must not read through them: the retest pods (Dec 9, H100 and A100)
    faulted with an illegal address at 32k+ wherever routing left dead slots,
    from the anchor row at AKV[-1] and SEQ[-1]. Here the row and entry just
    before the pool's tables are NaN / huge, so any such read poisons the
    output."""
    from native_core.sparse_decode.codes_attend import codes_fused_attend, codes_static_attend
    P, T, CAP, W = 24, 256, 16, 64
    seq = torch.randint(1, T + 1, (P,))
    anc = torch.arange(P) * (T + 1) + 3
    pool = _make_pool(P, T, H, D, seq, anc, seed=3)
    big = torch.full((P + 1, *pool.anchors_KV.shape[1:]), float("nan"),
                     device="cuda", dtype=pool.anchors_KV.dtype)
    big[1:] = pool.anchors_KV
    pool.anchors_KV = big[1:]
    sbig = torch.full((P + 1,), 1 << 30, dtype=pool.seq_lens.dtype, device="cuda")
    sbig[1:] = pool.seq_lens
    pool.seq_lens = sbig[1:]
    cos, sin = _rope_tables(P * (T + 1) + 64, RD)
    cos, sin = cos.unsqueeze(0), sin.unsqueeze(0)
    g = torch.Generator(device="cuda").manual_seed(7)
    q = torch.randn(1, H * G, 1, D, device="cuda", dtype=torch.bfloat16, generator=g)
    wk = torch.randn(H, W, D, device="cuda", dtype=torch.bfloat16, generator=g)
    wv = torch.randn(H, W, D, device="cuda", dtype=torch.bfloat16, generator=g)
    n, L = 5, 40
    bi = torch.randperm(P, generator=torch.Generator().manual_seed(1))[:n].to(torch.int32).cuda()
    slots = torch.full((CAP,), -1, dtype=torch.int32, device="cuda")
    anchors = torch.zeros(CAP, dtype=torch.int32, device="cuda")
    slots[:n] = bi
    anchors[:n] = anc.cuda()[bi.long()].to(torch.int32)
    count = torch.full((1,), n, dtype=torch.int32, device="cuda")
    wlen = torch.full((1,), L, dtype=torch.int32, device="cuda")
    out = codes_static_attend(q, pool, slots, anchors, count, cos, sin, wk, wv, wlen, G, None)
    ref = codes_fused_attend(q, pool, bi, anc.cuda()[bi.long()], cos, sin,
                             wk.unsqueeze(0), wv.unsqueeze(0), L, G, None)
    assert torch.isfinite(out.float()).all()
    assert (out.float() - ref.float()).abs().max().item() < 2e-2
