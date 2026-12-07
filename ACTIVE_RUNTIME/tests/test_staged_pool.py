"""Staged pool allocation at the prefill boundary (DKV_STAGED_POOL): growing a
layer at a time must hand out the same slots, end at the same size and keep
every written row, exactly as one allocation of the final size would."""
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from runtime.native_block_pool import NativeBlockPool  # noqa: E402


def _pool():
    return NativeBlockPool(max_blocks=4096, num_kv_heads=2, head_dim=64, rank=16,
                           max_seq_len=256, device="cpu", dtype=torch.float16,
                           num_layers=4, lazy=True, max_residual_tokens=8,
                           residual_quant="int8")


def _run(staged, per_layer, layers, extra=0):
    pool = _pool()
    n_tok = per_layer * 256
    pool.ensure_allocated(n_tok, staged=staged)
    slots = []
    for lay in range(layers):
        if staged:
            pool.stage_reserve(per_layer)
        got = pool.allocate_blocks(per_layer)
        for s in got:                     # a write each layer, carried by later grows
            pool.anchors_KV[s] = float(s % 97)
            for t in pool.codec_state.values():
                t[s] = (s % 7) + 1
        slots += got
    if staged:
        pool.stage_finish()
    slots += pool.allocate_blocks(extra)  # past the target: normal growth
    return pool, slots


def test_same_slots_size_and_rows():
    for per_layer, extra in ((5, 0), (5, 9), (3, 40)):
        a, sa = _run(False, per_layer, 4, extra)
        b, sb = _run(True, per_layer, 4, extra)
        assert sa == sb
        assert a.current_blocks == b.current_blocks
        assert a._free_indices == b._free_indices
        assert torch.equal(a.anchors_KV, b.anchors_KV)
        assert a.codec_state.keys() == b.codec_state.keys()
        for k in a.codec_state:
            assert torch.equal(a.codec_state[k], b.codec_state[k]), k
        assert b._stage_target is None


def test_stage_reserve_never_passes_target():
    pool = _pool()
    pool.ensure_allocated(5 * 256, staged=True)
    target = pool._stage_target
    pool.stage_reserve(10 * target)
    assert pool.current_blocks == target
    pool.stage_finish()
    assert pool.current_blocks == target


def test_whole_allocation_untouched():
    pool = _pool()
    pool.ensure_allocated(5 * 256)
    assert getattr(pool, "_stage_target", None) is None
    n = pool.current_blocks
    pool.stage_reserve(1000)              # no-op outside staging
    pool.stage_finish()
    assert pool.current_blocks == n


# ── Idle release (DKV_RELEASE_IDLE_POOL): clear_session gives the pool back ──
def _mgr(pool, **kw):
    import types
    from native_core.kv_runtime_manager import KVRuntimeManager
    m = types.SimpleNamespace(native_pool=pool, session_blocks={}, _streaming_mgr=None, **kw)
    m._release_idle_pool = types.MethodType(KVRuntimeManager._release_idle_pool, m)
    return m


def test_idle_release_then_staged_again(monkeypatch):
    monkeypatch.delenv("DKV_RELEASE_IDLE_POOL", raising=False)
    first, s1 = _run(True, 5, 4)
    for s in s1:
        first.free_block(s)
    _mgr(first)._release_idle_pool()
    assert first._allocated is False and first.current_blocks == 0
    assert first.codec_state == {}
    # the next prompt allocates again, a layer at a time, with the same slots
    first.ensure_allocated(5 * 256, staged=True)
    got = []
    for _ in range(4):
        first.stage_reserve(5)
        got += first.allocate_blocks(5)
    first.stage_finish()
    assert got == s1 and first.current_blocks == _run(False, 5, 4)[0].current_blocks


def test_idle_release_keeps_pool_in_use(monkeypatch):
    monkeypatch.delenv("DKV_RELEASE_IDLE_POOL", raising=False)
    pool, slots = _run(True, 5, 4)
    _mgr(pool)._release_idle_pool()                      # slots still held
    assert pool._allocated and pool.current_blocks > 0
    for s in slots:
        pool.free_block(s)
    _mgr(pool, _session_checkpoints={"c": {}})._release_idle_pool()
    assert pool._allocated                               # a checkpoint exists
    m = _mgr(pool)
    m.session_blocks = {"other": {}}
    m._release_idle_pool()
    assert pool._allocated                               # another session exists
    monkeypatch.setenv("DKV_RELEASE_IDLE_POOL", "0")
    _mgr(pool)._release_idle_pool()
    assert pool._allocated                               # switched off
    monkeypatch.delenv("DKV_RELEASE_IDLE_POOL")
    _mgr(pool)._release_idle_pool()
    assert not pool._allocated
