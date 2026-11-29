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
