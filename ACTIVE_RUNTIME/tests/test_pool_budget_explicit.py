"""DKV_POOL_BUDGET_GB is the pool's budget, in both directions.

It used to be only a ceiling on the manager's own estimate (32k tokens x 6 sessions), so it could lower
max_blocks but never raise it: bench_concurrency --dkv-pool-gb 60 on an 80 GB A100 stopped at 2 sessions of
128k ("reached its absolute maximum limit of 8937 blocks") with most of the card free. Unset, sizing is unchanged.
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from native_core.kv_runtime_manager import KVRuntimeManager  # noqa: E402


def _max_blocks(monkeypatch, budget):
    if budget is None:
        monkeypatch.delenv("DKV_POOL_BUDGET_GB", raising=False)
    else:
        monkeypatch.setenv("DKV_POOL_BUDGET_GB", str(budget))
    # Llama-3.1-8B's attention shape; the pool is lazy, so nothing is allocated here
    m = KVRuntimeManager(num_layers=32, heads=32, head_dim=128, kv_heads=8, device="cpu",
                         async_compression=False, serving_mode="long-context")
    try:
        return m.max_blocks
    finally:
        if hasattr(m, "shutdown"):
            m.shutdown()


def test_explicit_budget_raises_and_lowers_the_cap(monkeypatch):
    base = _max_blocks(monkeypatch, None)
    big = _max_blocks(monkeypatch, 60)
    small = _max_blocks(monkeypatch, 0.5)
    assert big > 3 * base, (base, big)          # 60 GB holds far more than the 32k x 6 estimate
    assert small <= base, (base, small)         # and an explicit budget still lowers it


def test_invalid_budget_falls_back_to_the_estimate(monkeypatch):
    assert _max_blocks(monkeypatch, "not-a-number") == _max_blocks(monkeypatch, None)
