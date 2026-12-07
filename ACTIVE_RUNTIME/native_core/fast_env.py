"""Cached os.environ reads (DKV_FAST_ENV, default on): same answers, ~10x cheaper.

DKV reads its flags at call time on purpose -- tests and A/B scripts flip them
between calls -- so the decode path does ~1,000 os.environ.get calls per token
(Qwen2.5-1.5B, 28 layers; ~36 per layer). Each costs ~0.2 us for a set variable
and ~0.6 us for an unset one (os._Environ encodes the key and, when it is
absent, raises and catches a KeyError), ~0.5 ms of host time per token.

install() swaps os.environ's class for a subclass that memoises lookups --
present and absent alike -- and drops the memo on every write that goes
through os.environ (setitem, delitem, and everything MutableMapping builds on
them: pop, update, clear, setdefault; pytest's monkeypatch included). So a read
always returns what os.environ.get would have returned at that moment. A
direct os.putenv bypasses os.environ anyway, so it was never visible to these
reads. DKV_FAST_ENV=0 (read once, at install) leaves os.environ untouched.
"""
from __future__ import annotations

import os

_ABSENT = object()
_UNKNOWN = object()
_Base = type(os.environ)


class _CachedEnviron(_Base):
    def _memo(self) -> dict:
        m = self.__dict__.get("_dkv_memo")
        if m is None:
            m = self.__dict__["_dkv_memo"] = {}
        return m

    def get(self, key, default=None):
        v = self._dkv_memo.get(key, _UNKNOWN)          # set by install(): no call
        if v is _UNKNOWN:
            try:
                v = _Base.__getitem__(self, key)
            except KeyError:
                v = _ABSENT
            self._dkv_memo[key] = v
        return default if v is _ABSENT else v

    def __getitem__(self, key):
        v = self.get(key, _ABSENT)
        if v is _ABSENT:
            raise KeyError(key)
        return v

    def __contains__(self, key):
        return self.get(key, _ABSENT) is not _ABSENT

    def __setitem__(self, key, value):
        _Base.__setitem__(self, key, value)
        self._memo().clear()

    def __delitem__(self, key):
        try:
            _Base.__delitem__(self, key)
        finally:
            self._memo().clear()


def install() -> bool:
    """Make os.environ reads cached. Idempotent; False when disabled."""
    if isinstance(os.environ, _CachedEnviron):
        return True
    if os.environ.get("DKV_FAST_ENV", "1") == "0":
        return False
    os.environ.__dict__["_dkv_memo"] = {}
    os.environ.__class__ = _CachedEnviron
    return True


def uninstall() -> None:
    if isinstance(os.environ, _CachedEnviron):
        os.environ.__dict__.pop("_dkv_memo", None)
        os.environ.__class__ = _Base
