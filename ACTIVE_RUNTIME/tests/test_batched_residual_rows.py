"""lowrank._batched_residual_rows against the per-block residual tail it replaced (Dec 2026).

The reference below is the old per-block code of _compress_layer_blocks_gpu_inner, step for
step: score = joint * boost * attention weight, the chosen order (host run-atomic order or a
device top-k), the threshold / degenerate-row mask, the boolean compaction, int16 positions and
fp16 deltas padded to the pool's residual capacity. The batched pass must give the same bytes.
"""
import numpy as np
import pytest
import torch

from native_core.compression import lowrank as L

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


def _reference(joint, orders, gpu_sel, filt, boosts, aws, eK, eV, dK, dV, max_res, heads, hd, cov):
    N, T = joint.shape
    dev = joint.device
    pos = torch.full((N, max_res), -1, device=dev, dtype=torch.int16)
    vk = torch.zeros((N, max_res, heads, hd), device=dev, dtype=torch.float16)
    vv = torch.zeros_like(vk)
    for i in range(N):
        s = joint[i]
        if boosts[i] is not None:
            s = s * L._h2d(boosts[i], torch.float32, dev).to(s.dtype)
        if aws[i] is not None:
            s = s * aws[i].to(s.dtype)
        if i in gpu_sel:
            n_res, runs, cap, s_cpu = gpu_sel[i]
            top = L._select_residual_rows(s, n_res, cov, runs=runs, res_cap=cap, scores_cpu=s_cpu)
            idx = top.indices
            m = (top.values > L._residual_error_threshold()) & ((eK[i][idx] > 1e-4) | (eV[i][idx] > 1e-4))
            fp = idx[m]
        elif orders[i] is None:
            continue
        elif not filt[i]:
            fp = torch.arange(T, device=dev)
        else:
            idx = torch.from_numpy(orders[i]).to(dev)
            m = (s[idx] > L._residual_error_threshold()) & ((eK[i][idx] > 1e-4) | (eV[i][idx] > 1e-4))
            fp = idx[m]
        if fp.numel() == 0:
            continue
        n = min(int(fp.numel()), max_res)
        pos[i, :n] = fp.to(torch.int16)[:n]
        vk[i, :n] = dK[i][fp].to(torch.float16)[:n].view(n, heads, hd)
        vv[i, :n] = dV[i][fp].to(torch.float16)[:n].view(n, heads, hd)
    return pos, vk, vv


@pytest.mark.parametrize("seed,max_res,thr", [(0, 40, "0.0"), (1, 300, "0.0"), (2, 16, "0.5"), (3, 0, "0.0")])
def test_batched_matches_per_block(seed, max_res, thr, monkeypatch):
    monkeypatch.setenv("DKV_RESIDUAL_ERR_THRESHOLD", thr)
    g = torch.Generator(device="cuda").manual_seed(seed)
    rng = np.random.default_rng(seed)
    N, T, heads, hd = 9, 256, 4, 32
    dev = "cuda"
    deltas = torch.randn(N, T, 2 * heads * hd, device=dev, generator=g)
    dK, dV = deltas[:, :, :heads * hd], deltas[:, :, heads * hd:]          # strided views, as in lowrank
    eK = torch.rand(N, T, device=dev, generator=g)
    eV = torch.rand(N, T, device=dev, generator=g)
    eK[:, ::7] = 1e-5                                                       # degenerate rows on both halves
    eV[:, ::7] = 1e-5
    eK[:, 3::11] = 1e-5                                                     # one half only: still kept
    joint = torch.sqrt(eK ** 2 + eV ** 2)
    orders, gpu_sel = [None] * N, {}
    filt, boosts, aws = [True] * N, [None] * N, [None] * N
    for i in range(N):
        kind = i % 5
        if kind == 0:                                                       # host run-atomic order
            orders[i] = rng.permutation(T)[: int(rng.integers(1, T))].astype(np.int64)
        elif kind == 1:                                                     # device top-k (no runs)
            gpu_sel[i] = (int(rng.integers(1, T)), None, max_res, None)
        elif kind == 2:                                                     # store-everything block
            orders[i] = np.arange(T, dtype=np.int64)
            filt[i] = False
        elif kind == 3:                                                     # no residual
            pass
        else:
            orders[i] = rng.permutation(T)[:T].astype(np.int64)
        if i % 2 == 0:
            boosts[i] = list(rng.uniform(0.5, 3.0, T))
        if i % 3 == 0:
            aws[i] = torch.rand(T, device=dev, generator=g).half()
    ref = _reference(joint, orders, gpu_sel, filt, boosts, aws, eK, eV, dK, dV, max_res, heads, hd, 0.0)
    got = L._batched_residual_rows(joint, orders, gpu_sel, filt, boosts, aws, eK, eV, dK, dV, max_res,
                                   heads, hd, 0.0, torch.float32, torch.device(dev))
    assert torch.equal(got[0], ref[0])
    for a, b in zip(got[1:], ref[1:]):
        assert torch.equal(a.view(torch.int16), b.view(torch.int16))


def test_host_order_matches_select_rows():
    """_select_residual_rows' run-atomic branch and the host helper give one order."""
    rng = np.random.default_rng(5)
    T = 256
    s = rng.random(T).astype(np.float32)
    runs = [(10, 14), (40, 43), (200, 230)]
    order = L._select_residual_order_host(T, 64, 0.0, runs, 40, s)
    top = L._select_residual_rows(torch.from_numpy(s), 64, 0.0, runs=runs, res_cap=40, scores_cpu=s)
    if order is None:
        pytest.skip("no whole run fits for these scores")
    assert order.tolist() == top.indices.tolist()
