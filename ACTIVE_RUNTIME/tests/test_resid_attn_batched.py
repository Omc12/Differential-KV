"""resid_attn_weights (one call per compress batch) gives resid_attn_weight's
per-block weights: bit for bit in its default loop form, to float rounding in
the opt-in vectorised form (DKV_RESID_ATTN_BATCHED=vec; sums in another order)."""
import os
import sys
from types import SimpleNamespace

import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


def _setup(N=9, T=255, Hq=12, Hkv=2, D=128, M=96, seed=0):
    from transformers import Qwen2Config
    from transformers.models.qwen2.modeling_qwen2 import Qwen2RotaryEmbedding
    cfg = Qwen2Config(hidden_size=Hq * D, num_attention_heads=Hq, num_key_value_heads=Hkv,
                      max_position_embeddings=65536, rope_theta=1e6)
    g = torch.Generator(device="cuda").manual_seed(seed)
    Q = (torch.randn(M, Hq, D, device="cuda", generator=g) * 2).half()
    P = torch.randint(0, (N + 2) * (T + 1), (M,), device="cuda", generator=g)
    mgr = SimpleNamespace(_qres={"s": {5: (Q, P, None, D ** -0.5, 3)}},
                          _qres_rotary=Qwen2RotaryEmbedding(cfg).cuda())
    blocks = []
    for i in range(N):
        a = i * (T + 1)
        blocks.append(SimpleNamespace(session_id="s", layer_idx=5,
                                      token_indices=list(range(a, a + T + 1))))
    blocks[3].token_indices = blocks[3].token_indices[:10]           # unusable: weight None
    k = (torch.randn(N, T + 7, Hkv * D, device="cuda", generator=g) * 2).half()
    return mgr, blocks, k


@pytest.mark.parametrize("mode", ["loop", "vec"])
@pytest.mark.parametrize("seed", [0, 1])
def test_batched_weights_match_per_block(seed, mode, monkeypatch):
    from runtime.dkv_attention import resid_attn_weight, resid_attn_weights
    monkeypatch.setenv("DKV_RESID_ATTN_BATCHED", "1" if mode == "loop" else "vec")
    mgr, blocks, k = _setup(seed=seed)
    T = 255
    got = resid_attn_weights(mgr, blocks, k[:, :T])
    ref = [resid_attn_weight(mgr, b, k[i, :T]) for i, b in enumerate(blocks)]
    assert got is not None and len(got) == len(ref)
    assert got[3] is None and ref[3] is None
    n_live = 0
    for a, b in zip(got, ref):
        assert (a is None) == (b is None)
        if a is not None:
            n_live += 1
            if mode == "loop":
                assert torch.equal(a, b)
            else:
                assert torch.allclose(a, b, rtol=1e-4, atol=1e-6), (a - b).abs().max()
    assert n_live >= 3                       # late blocks are seen by no sampled query
    assert getattr(mgr, "_qres_used", 0) == n_live      # only the per-block calls counted


def test_mixed_layers_fall_back():
    from runtime.dkv_attention import resid_attn_weights
    mgr, blocks, k = _setup()
    blocks[1].layer_idx = 6
    assert resid_attn_weights(mgr, blocks, k[:, :255]) is None
