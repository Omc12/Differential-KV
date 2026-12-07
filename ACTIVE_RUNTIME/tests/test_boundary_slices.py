"""The prefill boundary compresses each batch in slices (DKV_BOUNDARY_BATCH);
a slice must get the rSVD sketch rows the whole batch would give its blocks."""
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


def test_slice_takes_the_whole_batch_rows(monkeypatch):
    monkeypatch.setenv("DKV_RSVD_SEED", "1234")
    from native_core.compression import lowrank as lr
    span, f, r = 58, 512, 33
    whole = lr._rsvd_omega(span, f, r)
    for off, n in ((0, 16), (16, 16), (48, 10), (5, 1)):
        got = lr._rsvd_omega(n, f, r, batch_slice=(off, span))
        assert torch.equal(got, whole[off:off + n])
    # no slice: the draw a batch of n makes on its own, as before
    assert torch.equal(lr._rsvd_omega(16, f, r), whole[:16])


def test_slice_is_scoped_to_the_call(monkeypatch):
    from native_core.compression import lowrank as lr
    seen = []
    monkeypatch.setattr(lr, "_compress_layer_blocks_gpu_inner",
                        lambda b, r, m: seen.append(lr._omega_slice()) or True)
    assert lr.compress_layer_blocks_gpu([object()], 8, omega_slice=(16, 64))
    assert seen == [(16, 64)] and lr._omega_slice() is None
    assert lr.compress_layer_blocks_gpu([object()], 8)
    assert seen[-1] is None
