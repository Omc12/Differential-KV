"""Follow-up turns must keep the state of the layers DKV does not own.

On a hybrid model (Qwen3.5: gated delta-net layers between the attention
layers) the recurrent state lives in the transformers cache, not in DKV's pool.
A follow-up turn that reuses DKV's history with a fresh cache reads the
question through layers that have forgotten the document. Measured on
Qwen3.5-4B at 8k (benchmarks/bench_multiturn_cuda.py, 6 conversations x 4
follow-ups): 41.7% served against 87.5% for the same transcript prefilled
fresh, the lossless codec failing on the same turns; 95.8% = 95.8% with 24/24
identical answers after the fix.

These tests pin the pieces that decide reuse, without a GPU or a model.
"""
import os
import sys
import types

import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


def _holds_state():
    from serving.hf_dkv_wrapper import _hf_cache_holds_state
    return _hf_cache_holds_state


def test_empty_attention_cache_holds_no_state():
    from transformers import Qwen2Config
    from transformers.cache_utils import DynamicCache
    cfg = Qwen2Config(num_hidden_layers=2, hidden_size=64, num_attention_heads=4,
                      num_key_value_heads=2, intermediate_size=128, vocab_size=100)
    assert _holds_state()(DynamicCache(config=cfg)) is False


def test_written_attention_cache_holds_state():
    # An attention layer DKV did not patch writes its keys here: that is state.
    from transformers import Qwen2Config
    from transformers.cache_utils import DynamicCache
    cfg = Qwen2Config(num_hidden_layers=2, hidden_size=64, num_attention_heads=4,
                      num_key_value_heads=2, intermediate_size=128, vocab_size=100)
    c = DynamicCache(config=cfg)
    k = torch.zeros(1, 2, 3, 16)
    c.update(k, k, 0)
    assert _holds_state()(c) is True


def test_recurrent_state_in_dicts_is_found():
    # LinearAttentionLayer keeps conv/recurrent state in dicts of tensors.
    layer = types.SimpleNamespace(conv_states={0: torch.zeros(1, 4, 3)},
                                  recurrent_states={}, has_previous_state={0: True})
    cache = types.SimpleNamespace(layers=[layer])
    assert _holds_state()(cache) is True
    empty = types.SimpleNamespace(layers=[types.SimpleNamespace(conv_states={},
                                                                 recurrent_states={})])
    assert _holds_state()(empty) is False


def test_uninspectable_cache_counts_as_stateful():
    assert _holds_state()(object()) is True


class _Mgr:
    def __init__(self):
        self.rolled = []

    def rollback_session(self, sid, n, clear_srl=False):
        self.rolled.append((sid, n))

    def clear_session(self, sid):
        pass


def _bare_wrapper():
    from serving.hf_dkv_wrapper import DKVHFWrapper
    w = DKVHFWrapper.__new__(DKVHFWrapper)
    w.manager = _Mgr()
    w._session_hf_cache = {}
    return w


def test_rollback_drops_a_stateful_cache():
    w = _bare_wrapper()
    stateful = types.SimpleNamespace(layers=[types.SimpleNamespace(
        recurrent_states={0: torch.ones(1, 2)})])
    w._session_hf_cache["s"] = (stateful, 100)
    w.rollback_session("s", 60)
    assert "s" not in w._session_hf_cache


def test_rollback_keeps_an_empty_cache_at_the_new_length():
    w = _bare_wrapper()
    empty = types.SimpleNamespace(layers=[types.SimpleNamespace(keys=None, values=None)])
    w._session_hf_cache["s"] = (empty, 100)
    w.rollback_session("s", 60)
    assert w._session_hf_cache["s"] == (empty, 60)


def test_clear_session_drops_the_cache():
    w = _bare_wrapper()
    w._session_hf_cache["s"] = (object(), 10)
    w.clear_session("s")
    assert "s" not in w._session_hf_cache


def test_batch_engine_detects_hybrid_layers():
    from serving.batch_engine import ContinuousBatchEngine as BatchEngine
    from transformers.cache_utils import DynamicCache  # noqa: F401
    eng = BatchEngine.__new__(BatchEngine)

    from transformers import Qwen2Config
    cfg = Qwen2Config(num_hidden_layers=2, hidden_size=64, num_attention_heads=4,
                      num_key_value_heads=2, intermediate_size=128, vocab_size=100)
    eng.wrapper = types.SimpleNamespace(model=types.SimpleNamespace(config=cfg))
    assert eng._model_keeps_layer_state() is False

    eng2 = BatchEngine.__new__(BatchEngine)
    eng2.wrapper = types.SimpleNamespace(model=types.SimpleNamespace(config=None))
    assert eng2._model_keeps_layer_state() is True   # unknown layout: stateful
