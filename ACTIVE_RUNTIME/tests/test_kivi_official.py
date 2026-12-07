"""benchmarks/kivi_official.py: the systems-table runner for KIVI's official code and FlashAttention dense.
KIVI's kernels do not build here, so this checks the runner itself on a tiny random Llama: every arm decodes
the count asked for, timestamps are per token, and the cache is measured (KIVI's 9-tuples included)."""
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "benchmarks"))
transformers = pytest.importorskip("transformers")


def _tiny(device):
    from transformers import LlamaConfig, LlamaForCausalLM
    torch.manual_seed(0)
    cfg = LlamaConfig(vocab_size=128, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=512,
                      eos_token_id=1, bos_token_id=0)
    return LlamaForCausalLM(cfg).to(device).eval()


@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
def test_call_counts_times_and_measures_the_cache(device):
    import kivi_official as KO
    m = _tiny(device)
    ids = list(range(2, 66))
    r = KO.make_call(m, ids)(9)
    assert r["gen_tokens"] == 9 and len(r["first_tokens"]) == 9
    assert r["ttft_s"] > 0 and r["decode_tps"] > 0
    per_tok = 2 * 2 * 2 * 16 * 4                                  # K+V, layers, kv heads, head dim, fp32
    # the unquantized cache holds the prompt and every generated token but the last
    assert r["kv_dense_equiv_gb"] == pytest.approx(per_tok * (64 + 8) / 1e9)
    assert r["kv_physical_gb"] == pytest.approx(r["kv_dense_equiv_gb"])
    if device == "cuda":
        assert r["peak_gb"] > 0 and r["peak_reserved_gb"] >= r["peak_gb"]


def test_cache_bytes_reads_kivi_tuples():
    import kivi_official as KO
    t = torch.zeros(4, 8, dtype=torch.float16)                    # 64 bytes
    q = torch.zeros(4, 2, dtype=torch.int32)                      # 32 bytes
    layer = (q, t, t, t, q, t, t, t, 1234)                        # KIVI's 9-tuple; kv_seq_len is an int
    assert KO._cache_bytes((layer, layer)) == 2 * (2 * 32 + 6 * 64)
