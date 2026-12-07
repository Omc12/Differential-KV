"""native_core/fast_env: cached os.environ reads return what os.environ would."""
import os
import subprocess
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from native_core import fast_env  # noqa: E402


def test_reads_follow_every_write(monkeypatch):
    assert fast_env.install()
    try:
        monkeypatch.delenv("DKV_FE_T", raising=False)
        assert os.environ.get("DKV_FE_T", "d") == "d"
        assert "DKV_FE_T" not in os.environ
        monkeypatch.setenv("DKV_FE_T", "1")             # a cached absence is dropped
        assert os.environ.get("DKV_FE_T") == "1" and os.environ["DKV_FE_T"] == "1"
        os.environ["DKV_FE_T"] = "2"
        assert os.environ.get("DKV_FE_T") == "2"
        os.environ.update({"DKV_FE_T": "3"})
        assert os.environ.get("DKV_FE_T") == "3"
        assert os.environ.pop("DKV_FE_T") == "3"
        assert os.environ.get("DKV_FE_T") is None
        os.environ.setdefault("DKV_FE_T", "4")
        assert os.environ["DKV_FE_T"] == "4"
        del os.environ["DKV_FE_T"]
        try:
            os.environ["DKV_FE_T"]
            raise AssertionError("KeyError expected")
        except KeyError:
            pass
        os.environ["DKV_FE_T"] = "5"                   # child processes see writes
        out = subprocess.run([sys.executable, "-c", "import os; print(os.environ['DKV_FE_T'])"],
                             capture_output=True, text=True).stdout.strip()
        assert out == "5"
        del os.environ["DKV_FE_T"]
    finally:
        fast_env.uninstall()
    assert type(os.environ).__name__ == "_Environ"


def test_disabled_by_flag(monkeypatch):
    monkeypatch.setenv("DKV_FAST_ENV", "0")
    assert not fast_env.install()
    assert type(os.environ).__name__ == "_Environ"
