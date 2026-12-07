"""The fused router (DKV_ROUTE_FUSED) against route_blocks_relevance's PyTorch path.

Same pool, same query, both paths: the selected slots (set and best-first order)
and the relevance after edge propagation must agree.
"""
import math
import os
import sys
import types

import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


@pytest.fixture(autouse=True)
def _exact_fp32_matmul(monkeypatch):
    """The reference is the PyTorch path in exact fp32. The DKV wrapper turns TF32
    on process-wide (an earlier test that loads it leaves it on), which puts
    ~2e-5 relative noise into the reference's bmm's, not into the fused kernel."""
    prec = torch.get_float32_matmul_precision()
    monkeypatch.setattr(torch.backends.cuda.matmul, "allow_tf32", False)
    torch.set_float32_matmul_precision("highest")
    yield
    torch.set_float32_matmul_precision(prec)


def _rope_tables(n_pos, rd, base=500000.0, device="cuda"):
    inv = 1.0 / (base ** (torch.arange(0, rd, 2, device=device).float() / rd))
    f = torch.outer(torch.arange(n_pos, device=device).float(), inv)
    emb = torch.cat([f, f], dim=-1)
    return emb.cos(), emb.sin()


def _make_pool(S, T, HKV, D, MAXRES, seed, dtype=torch.float16, no_moments=()):
    from runtime.kv_codecs import KiviCodec
    from runtime.native_block_pool import NativeBlockPool, quantize_keys_per_channel
    from native_core.srl.key_box import KeyBoxTable
    dev = "cuda"
    g = torch.Generator(device=dev).manual_seed(seed)
    chan = torch.randn(1, 1, HKV, D, device=dev, generator=g) * 2
    kd = torch.randn(S, T, HKV, D, device=dev, generator=g) * 0.5 + chan
    kc, ks, kz = quantize_keys_per_channel(kd, 4, 32)
    codec = KiviCodec(T, HKV, D, dev, dtype)
    st = {"kq_codes": kc, "kq_scale": ks, "kq_zero": kz}
    rpos = torch.randint(0, T, (S, MAXRES), device=dev, generator=g).to(torch.int16)
    rpos[:, MAXRES - 5:] = -1                         # unused residual rows
    rpos[2, :] = -1                                   # a block with no residuals
    anc = (torch.randn(S, HKV, D, device=dev, generator=g) * 1.5).to(dtype)
    kbt = KeyBoxTable(dev)
    K = kd[:, :256].float() + anc.float().unsqueeze(1)
    mom = (K.mean(1), K.var(1, unbiased=False), torch.full((S,), math.log(T), device=dev))
    kbt.set(list(range(S)), K.amin(1), K.amax(1), mom)
    if no_moments:
        kbt.set(list(no_moments), K.amin(1)[list(no_moments)], K.amax(1)[list(no_moments)], None)
    pool = types.SimpleNamespace(
        codec=codec, codec_state=st, anchors_K=anc, residual_K_positions=rpos,
        residual_quant="int4", comp_res_k_q=None, dtype=dtype, key_box_table=kbt,
        routing_topk_default=16, observed_block_span=T)
    pool.codec_rows = lambda idx: {k: v[idx] for k, v in st.items()}
    pool.get_residual_k = lambda idx=None: NativeBlockPool._residual_k_from_codes(pool, idx)
    return pool


def _route(monkeypatch, fused, **kw):
    import native_core.srl.query_router as qr
    import native_core.srl.route_fused as rf
    seen = {"calls": 0}
    real = rf.route_fused

    def counting(*a, **k):
        seen["calls"] += 1
        return real(*a, **k)
    monkeypatch.setattr(rf, "route_fused", counting)
    monkeypatch.setattr(qr, "_FUSED_WARNED", True)              # fail loudly, not quietly
    monkeypatch.setenv("DKV_ROUTE_FUSED", "1" if fused else "0")
    monkeypatch.setattr(qr, "_ROUTE_DIST_HOOK", lambda rel, layer: seen.setdefault("rel", rel.clone()))
    out = qr.route_blocks_relevance(**kw)
    torch.cuda.synchronize()
    assert seen["calls"] == (1 if fused else 0)
    return out, seen["rel"]


@pytest.mark.parametrize("H,HKV,N,seed", [(12, 2, 31, 0), (12, 2, 31, 1), (32, 8, 128, 2),
                                          (32, 8, 600, 3), (14, 2, 20, 4), (12, 2, 300, 5)])
@pytest.mark.parametrize("no_mom", [False, True])
def test_fused_router_selects_the_same_blocks(monkeypatch, H, HKV, N, seed, no_mom):
    for k in ("DKV_TOPK_BLOCKS", "DKV_ROUTE_BOX", "DKV_ROUTE_ADAPTIVE", "DKV_ROUTE_TOPP"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("DKV_ROTATED_POOL", "0")        # the `mid` preset: unrotated pool, router rotates
    D, T, MAXRES = 128, 1024, 128
    S = N + 8
    pool = _make_pool(S, T, HKV, D, MAXRES, seed, no_moments=(5, 9) if no_mom else ())
    g = torch.Generator(device="cuda").manual_seed(100 + seed)
    perm = torch.randperm(S, device="cuda", generator=g)[:N]
    bi = perm.to(torch.int32)
    ai = (perm.long() * (T + 1)).to(torch.int32)
    cos, sin = _rope_tables(S * (T + 1) + 8, D)
    q = (torch.randn(H, D, device="cuda", generator=g) * 2).to(torch.float16)
    kw = dict(Q=q, pool=pool, block_indices=bi, anchor_indices=ai, scale=D ** -0.5,
              cos=cos.unsqueeze(0), sin=sin.unsqueeze(0), layer_idx=0)
    ref, rel_ref = _route(monkeypatch, False, **kw)
    out, rel = _route(monkeypatch, True, **kw)
    assert torch.allclose(rel, rel_ref, rtol=1e-5, atol=1e-4), (rel - rel_ref).abs().max()
    assert out.dtype == torch.int32
    assert sorted(out.tolist()) == sorted(ref.tolist())
    print(f"N={N} k_floor=16 selected={out.numel()}")
    # Best first: the order may differ only among exact score ties (forced blocks).
    if not no_mom:
        assert out.tolist() == ref.tolist()


def test_fused_router_falls_back_when_not_covered(monkeypatch):
    """DKV_ROUTE_SCORE=lse is not covered: the PyTorch path answers."""
    import native_core.srl.query_router as qr
    import native_core.srl.route_fused as rf
    monkeypatch.setattr(qr, "_ROUTE_SCORE_MODE", "lse")
    monkeypatch.setenv("DKV_ROTATED_POOL", "0")
    called = []
    monkeypatch.setattr(rf, "route_fused", lambda *a, **k: called.append(1))
    pool = _make_pool(40, 1024, 2, 128, 64, 0)
    q = torch.randn(12, 128, device="cuda").to(torch.float16)
    cos, sin = _rope_tables(40 * 1025 + 8, 128)
    bi = torch.arange(31, device="cuda", dtype=torch.int32)
    out = qr.route_blocks_relevance(Q=q, pool=pool, block_indices=bi,
                                    anchor_indices=(bi.long() * 1025).to(torch.int32),
                                    scale=128 ** -0.5, cos=cos.unsqueeze(0), sin=sin.unsqueeze(0))
    assert not called and out.numel() >= 16


def test_fused_router_bf16_pool(monkeypatch):
    for k in ("DKV_TOPK_BLOCKS", "DKV_ROUTE_BOX", "DKV_ROUTE_ADAPTIVE", "DKV_ROUTE_TOPP"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("DKV_ROTATED_POOL", "0")
    N, S, T, D = 64, 72, 1024, 128
    pool = _make_pool(S, T, 4, D, 128, 7, dtype=torch.bfloat16)
    g = torch.Generator(device="cuda").manual_seed(7)
    perm = torch.randperm(S, device="cuda", generator=g)[:N]
    cos, sin = _rope_tables(S * (T + 1) + 8, D)
    kw = dict(Q=(torch.randn(16, D, device="cuda", generator=g) * 2).to(torch.bfloat16), pool=pool,
              block_indices=perm.to(torch.int32), anchor_indices=(perm.long() * (T + 1)).to(torch.int32),
              scale=D ** -0.5, cos=cos.unsqueeze(0), sin=sin.unsqueeze(0), layer_idx=0)
    ref, rel_ref = _route(monkeypatch, False, **kw)
    out, rel = _route(monkeypatch, True, **kw)
    assert torch.allclose(rel, rel_ref, rtol=1e-5, atol=1e-4), (rel - rel_ref).abs().max()
    assert out.tolist() == ref.tolist()
