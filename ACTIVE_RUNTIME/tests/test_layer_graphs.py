"""Piecewise decode graphs (DKV_LAYER_GRAPHS) give the eager decoder layer's output, bit for bit."""
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


def _layers(n=3, dtype=torch.float16):
    from transformers import Qwen2Config
    from transformers.models.qwen2.modeling_qwen2 import Qwen2DecoderLayer, Qwen2RotaryEmbedding
    cfg = Qwen2Config(hidden_size=256, intermediate_size=704, num_attention_heads=4,
                      num_key_value_heads=2, num_hidden_layers=n, max_position_embeddings=4096)
    torch.manual_seed(0)
    layers = [Qwen2DecoderLayer(cfg, i).cuda().to(dtype).eval() for i in range(n)]
    return cfg, layers, Qwen2RotaryEmbedding(cfg).cuda()


def _run(layers, rope, steps, dtype):
    outs = []
    g = torch.Generator(device="cuda").manual_seed(1)
    with torch.inference_mode():
        for t in range(steps):
            h = torch.randn(1, 1, 256, device="cuda", generator=g).to(dtype)
            pos = torch.tensor([[100 + t]], device="cuda")
            pe = rope(h, pos)
            for layer in layers:
                h = layer(h, attention_mask=None, position_ids=pos, position_embeddings=pe)
            outs.append(h.clone())
    return outs


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_graphed_layers_match_eager(dtype):
    from native_core.graph_runtime.layer_graphs import install
    cfg, layers, rope = _layers(dtype=dtype)
    ref = _run(layers, rope, 5, dtype)
    assert install(None, layers) == 3
    got = _run(layers, rope, 5, dtype)
    for a, b in zip(ref, got):
        assert torch.equal(a, b)
    assert all(g.graph is not None for layer in layers for g in layer.forward._dkv_graphs)
    # prefill (more than one token) takes the original forward
    with torch.inference_mode():
        h = torch.randn(1, 7, 256, device="cuda").to(dtype)
        pos = torch.arange(7, device="cuda").unsqueeze(0)
        out = layers[0](h, attention_mask=None, position_ids=pos, position_embeddings=rope(h, pos))
    assert out.shape == (1, 7, 256)


def test_unknown_layer_shape_is_left_alone():
    from native_core.graph_runtime.layer_graphs import install

    class Odd(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.self_attn = torch.nn.Linear(4, 4)
            self.mlp = torch.nn.Linear(4, 4)
            self.extra_norm = torch.nn.LayerNorm(4)
    m = Odd().cuda()
    assert install(None, [m]) == 0 and not hasattr(m, "_dkv_layer_graphs")


def test_graph_memory_is_fixed_not_per_layer():
    """VRAM is the KV budget: the graphs may cost a fixed few tens of MB (one capture
    stream's cuBLAS workspace + one shared pool), never a segment per graph."""
    from native_core.graph_runtime.layer_graphs import install
    grew = {}
    for n in (2, 12):
        cfg, layers, rope = _layers(n=n)
        _run(layers, rope, 1, torch.float16)
        torch.cuda.synchronize()
        a0 = torch.cuda.memory_allocated()
        install(None, layers)
        _run(layers, rope, 3, torch.float16)
        torch.cuda.synchronize()
        grew[n] = torch.cuda.memory_allocated() - a0
        del layers
    assert grew[12] <= 32 * 2**20, grew
    assert grew[12] - grew[2] <= 2 * 2**20, grew        # 20 more graphs: no per-graph cost
