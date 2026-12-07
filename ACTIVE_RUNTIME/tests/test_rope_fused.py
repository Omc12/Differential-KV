"""Fused q/k RoPE (DKV_FUSED_ROPE) is bit-identical to the eager apply_rotary_pos_emb."""
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


def _tables(B, L, rot, dtype, start=0):
    inv = 1.0 / (500000.0 ** (torch.arange(0, rot, 2, device="cuda").float() / rot))
    pos = torch.arange(start, start + L, device="cuda").float()
    f = torch.outer(pos, inv)
    emb = torch.cat([f, f], -1)
    return emb.cos().to(dtype).expand(B, L, rot), emb.sin().to(dtype).expand(B, L, rot)


@pytest.mark.parametrize("dt,cdt", [(torch.float16, torch.float16), (torch.bfloat16, torch.bfloat16),
                                    (torch.float16, torch.float32), (torch.float32, torch.float32)])
@pytest.mark.parametrize("B,HQ,HK,L,D,rot", [(1, 12, 2, 1, 128, 128), (2, 32, 8, 1, 128, 128),
                                             (1, 8, 2, 37, 256, 64), (1, 16, 4, 1, 96, 96)])
def test_fused_rope_matches_eager_bit_for_bit(monkeypatch, dt, cdt, B, HQ, HK, L, D, rot):
    import runtime.dkv_attention as da
    g = torch.Generator(device="cuda").manual_seed(0)
    # projection-shaped views: [B, L, H, D] transposed, as the attention forward has them
    q = (torch.randn(B, L, HQ, D, device="cuda", generator=g) * 3).to(dt).transpose(1, 2)
    k = (torch.randn(B, L, HK, D, device="cuda", generator=g) * 3).to(dt).transpose(1, 2)
    cos, sin = _tables(B, L, rot, cdt, start=123456)
    monkeypatch.setenv("DKV_FUSED_ROPE", "0")
    qe, ke = da.apply_rotary_pos_emb(q, k, cos, sin)
    monkeypatch.setenv("DKV_FUSED_ROPE", "1")
    from native_core.sparse_decode.rope_fused import rope_qk
    assert rope_qk(q, k, cos.unsqueeze(1), sin.unsqueeze(1)) is not None     # the fused path ran
    qf, kf = da.apply_rotary_pos_emb(q, k, cos, sin)
    assert qf.dtype == qe.dtype and kf.dtype == ke.dtype and qf.shape == qe.shape
    assert torch.equal(qf, qe) and torch.equal(kf, ke)


@pytest.mark.parametrize("dt", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("B,H,L,cap,vlen,D,rot", [(1, 2, 300, 320, 300, 128, 128),
                                                  (1, 8, 64, 64, 50, 128, 128),
                                                  (2, 4, 33, 40, 0, 256, 64),
                                                  (1, 2, 17, 17, 17, 96, 96)])
def test_window_rope_matches_remat_eager(dt, B, H, L, cap, vlen, D, rot):
    """The remat path's dense-window rotation: copy, then rotate the first vlen rows."""
    from native_core.sparse_decode.rope_fused import rope_window_into
    from native_core.sparse_decode.triton_fused_decode import _partial_rope_apply
    g = torch.Generator(device="cuda").manual_seed(2)
    buf = (torch.randn(B, H, cap, D, device="cuda", generator=g) * 3).to(dt)
    x = buf[:, :, :L]                                    # a view into a capacity buffer
    cos, sin = _tables(1, max(vlen, 1), rot, dt, start=4321)
    perm = torch.randperm(max(vlen, 1), device="cuda", generator=g)
    c4, s4 = cos[0, perm].unsqueeze(0).unsqueeze(1), sin[0, perm].unsqueeze(0).unsqueeze(1)
    ref = torch.empty_like(x)
    ref.copy_(x)
    ref[:, :, :vlen] = _partial_rope_apply(x[:, :, :vlen], c4[:, :, :vlen], s4[:, :, :vlen])
    got = torch.full_like(x, float("nan"))
    assert rope_window_into(got, x, c4, s4, vlen)
    assert torch.equal(got, ref)
