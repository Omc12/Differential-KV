"""lean_decode's routed-set update (apply_route) against a Python model of it.

The kernel runs inside the lean CUDA-graph decode on every layer of every token:
flag=1 (the interval route) replaces the set with the route's blocks, flag=0
appends the current query's new blocks after the live count (the fresh union),
capped at the buffer size. Entries past the count must be -1 after a replace so
the next step's exclusion compare never matches a stale slot.
"""
import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


def _model(slots, anchors, count, out, outpos, cand_anc, k, flag):
    slots, anchors = list(slots), list(anchors)
    cap = len(slots)
    if flag:
        base = 0
    else:
        base = count
    for j in range(k):
        i = base + j
        if i >= cap:
            break
        slots[i] = out[j]
        anchors[i] = cand_anc[outpos[j]]
    if flag:
        for i in range(k, cap):
            slots[i] = -1
    return slots, anchors, min(base + k, cap)


@pytest.mark.parametrize("flag,count,k,cap", [
    (1, 5, 3, 16), (1, 0, 0, 16), (1, 9, 16, 16), (0, 4, 3, 16),
    (0, 14, 5, 16), (0, 0, 7, 40), (0, 40, 2, 40)])
def test_apply_route_matches_model(flag, count, k, cap):
    from native_core.graph_runtime.lean_decode import apply_route
    dev = "cuda"
    g = torch.Generator().manual_seed(cap * 100 + k * 10 + count)
    N = 64
    cand_anc = torch.randint(0, 10_000, (N,), generator=g, dtype=torch.int32)
    outpos = torch.randperm(N, generator=g)[:max(k, 1)].to(torch.int64)
    out = (outpos * 7 + 3).to(torch.int32)
    slots0 = torch.randint(0, 500, (cap,), generator=g, dtype=torch.int32)
    slots0[count:] = -1
    anchors0 = torch.randint(0, 500, (cap,), generator=g, dtype=torch.int32)

    s, a = slots0.clone().to(dev), anchors0.clone().to(dev)
    c = torch.tensor([count], dtype=torch.int32, device=dev)
    # the router's buffers are N long; entries past k are garbage
    out_d = torch.full((N,), 12345, dtype=torch.int32, device=dev)
    out_d[:k] = out[:k].to(dev)
    pos_d = torch.zeros(N, dtype=torch.int64, device=dev)
    pos_d[:k] = outpos[:k].to(dev)
    nsel = torch.tensor([k], dtype=torch.int32, device=dev)
    fl = torch.tensor([flag], dtype=torch.int32, device=dev)
    apply_route(out_d, pos_d, cand_anc.to(dev), nsel, s, a, c, fl)

    es, ea, ec = _model(slots0.tolist(), anchors0.tolist(), count, out.tolist(),
                        outpos.tolist(), cand_anc.tolist(), k, flag)
    assert int(c.item()) == ec
    assert s.cpu().tolist()[:ec] == es[:ec]
    assert a.cpu().tolist()[:ec] == ea[:ec]
    if flag:
        assert all(x == -1 for x in s.cpu().tolist()[ec:])
