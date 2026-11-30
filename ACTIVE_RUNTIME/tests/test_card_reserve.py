"""Memory-gate headroom scales with the card (2026-11-30).

The two gates (decode cache fit, streaming elastic window) reserved a fixed
2.5 / 3.5 GB. They now reserve a share of the card that reproduces those
numbers on the 12.878 GB card they were measured on.
"""

import pytest

from native_core import streaming_sparse_ingest as ssi

CARD12 = 12.878e9


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    for v in ("DKV_STREAM_ELASTIC_RESERVE_GB", "DKV_STREAM_ELASTIC_RESERVE_FRAC",
              "DKV_REMAT_RESERVE_GB", "DKV_REMAT_RESERVE_FRAC"):
        monkeypatch.delenv(v, raising=False)


def _remat(total):
    return ssi.card_reserve_bytes(total, "DKV_REMAT_RESERVE_GB",
                                  "DKV_REMAT_RESERVE_FRAC", 0.195)


def test_measured_card_keeps_at_least_its_validated_headroom():
    # Never less than what the spill measurements validated, and within 0.02 GB.
    assert 3.5e9 <= ssi._elastic_reserve(CARD12) < 3.52e9
    assert 2.5e9 <= _remat(CARD12) < 2.52e9


def test_scales_with_the_card():
    for total in (8e9, 24e9, 80e9):
        assert ssi._elastic_reserve(total) == pytest.approx(0.272 * total)
        assert _remat(total) == pytest.approx(0.195 * total)
    assert ssi._elastic_reserve(80e9) > ssi._elastic_reserve(8e9)


def test_absolute_gb_override_wins(monkeypatch):
    # The cloud card12 profiles place the line in GB; that must stay exact.
    monkeypatch.setenv("DKV_STREAM_ELASTIC_RESERVE_GB", "71.795")
    monkeypatch.setenv("DKV_STREAM_ELASTIC_RESERVE_FRAC", "0.5")
    assert ssi._elastic_reserve(80e9) == pytest.approx(71.795e9)
    monkeypatch.setenv("DKV_REMAT_RESERVE_GB", "30")
    assert _remat(12e9) == pytest.approx(30e9)


def test_fraction_override_and_bad_values(monkeypatch):
    monkeypatch.setenv("DKV_STREAM_ELASTIC_RESERVE_FRAC", "0.1")
    assert ssi._elastic_reserve(40e9) == pytest.approx(4e9)
    monkeypatch.setenv("DKV_STREAM_ELASTIC_RESERVE_FRAC", "nonsense")
    assert ssi._elastic_reserve(40e9) == pytest.approx(0.272 * 40e9)
    monkeypatch.setenv("DKV_STREAM_ELASTIC_RESERVE_GB", "")
    monkeypatch.setenv("DKV_STREAM_ELASTIC_RESERVE_FRAC", "5")
    assert ssi._elastic_reserve(40e9) == pytest.approx(0.9 * 40e9)
