"""DKV_PREFILL_FORWARD_CHUNKS: a prefill forward spanning k chunks draws the
residual query sample chunk by chunk (_qres_sample), so the sample -- and the
residual rows it weights -- is the one a chunk-at-a-time prefill draws."""
import os
import sys
from types import SimpleNamespace

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


def _sample(q, pos, piece, chunks):
    from runtime.dkv_attention import _qres_sample
    mgr = SimpleNamespace(_qres={}, _qres_rotary=False, _prefill_piece=piece)
    for s, e in chunks:
        _qres_sample(mgr, None, ["s"], 3, q[:, :, s:e], pos[:, s:e], 0.1, keep=96)
    return mgr._qres["s"][3]


def test_forward_of_k_chunks_samples_like_chunk_by_chunk():
    g = torch.Generator().manual_seed(0)
    piece, k = 100, 4
    L = piece * k + 37                        # a ragged last chunk too
    q = torch.randn(1, 4, L, 16, generator=g)
    pos = torch.arange(L).unsqueeze(0)
    ref = _sample(q, pos, None, [(s, min(s + piece, L)) for s in range(0, L, piece)])
    got = _sample(q, pos, piece, [(0, piece * k), (piece * k, L)])
    for a, b in zip(ref[:4], got[:4]):
        if torch.is_tensor(a):
            assert torch.equal(a, b)
        else:
            assert a == b
