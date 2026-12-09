"""AIMD upstream throttle (live-pass finding: GLM 429 storms under agent bursts)."""
from __future__ import annotations

import threading

from contextsweep.proxy import ZaiBackend


def _backend(min_i: float = 2.0, aimd: bool = True, cap: float = 30.0) -> ZaiBackend:
    b = ZaiBackend.__new__(ZaiBackend)  # bypass env-reading constructor
    b.cfg = type("Cfg", (), {"min_upstream_interval": min_i, "aimd": aimd,
                             "max_upstream_interval": cap})()
    b._lock = threading.Lock()
    b._last_spawn = 0.0
    b._interval = min_i
    return b


def test_aimd_backs_off_on_429_and_recovers_on_success():
    b = _backend(min_i=2.0)
    b._on_signal('data: {"error": {"message": "429 Too many requests"}}')
    assert b._interval == 5.0          # 2*2+1
    b._on_signal('data: {"error": {"message": "rate limit exceeded"}}')
    assert b._interval == 11.0         # 5*2+1
    b._on_signal('data: {"choices": [{"delta": {"content": "hi"}}]}')
    assert b._interval == 5.5          # halved
    b._on_signal('data: {"choices": [{"delta": {}}]}')
    assert b._interval == 2.75
    b._on_signal('data: {"choices": [{"delta": {}}]}')
    assert b._interval == 2.0          # clamped at the minimum


def test_aimd_respects_cap_and_can_be_disabled():
    b = _backend(min_i=8.0, cap=20.0)
    for _ in range(5):
        b._on_signal("429")
    assert b._interval == 20.0         # capped
    b2 = _backend(min_i=3.0, aimd=False)
    b2._on_signal("429")
    assert b2._interval == 3.0         # no adaptation when disabled
