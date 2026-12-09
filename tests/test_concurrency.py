"""Concurrency tests (P1-G3): per-session locking, bounded keeper registry,
archive pragmas. Sessions must not block each other; memory must not grow
without bound; the archive must tolerate concurrent CLI access."""
from __future__ import annotations

import threading
import time

from contextsweep.archive import Archive
from contextsweep.types import Item

from conftest import _post_json  # plain helper; run_proxy is a fixture


def _chat_payload(tag: str, big: int = 0):
    return {"model": "m", "messages": [{"role": "user", "content":
            f"session {tag} hello " + "x" * big}]}


def test_busy_timeout_pragma(tmp_path):
    a = Archive(str(tmp_path / "p.db"))
    val = a.conn.execute("PRAGMA busy_timeout").fetchone()[0]
    assert val == 5000
    mode = a.conn.execute("PRAGMA journal_mode").fetchone()[0]
    assert mode.lower() == "wal"


def test_per_session_locks_created(run_proxy):
    base, cfg, proxy = run_proxy()
    for i in range(4):
        status, _ = _post_json(
            base + f"/v1/chat/completions?session=s{i}",
            _chat_payload(str(i)))
        assert status == 200
    assert len(proxy.hub._locks) == 4
    # distinct lock objects per session
    locks = list(proxy.hub._locks.values())
    assert len({id(lk) for lk in locks}) == 4


def test_concurrent_sessions_complete(run_proxy):
    """8 sessions in parallel threads: all requests complete and every
    session's archive stays isolated."""
    base, cfg, proxy = run_proxy()
    errors: list = []

    def worker(i: int):
        try:
            for _ in range(2):
                status, body = _post_json(
                    base + f"/v1/chat/completions?session=s{i}",
                    _chat_payload(str(i)))
                assert status == 200, body
        except Exception as e:  # noqa: BLE001 — collected, not raised in thread
            errors.append(f"s{i}: {e!r}")

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=30)
    assert not errors, errors
    assert len(proxy.hub._keepers) == 8
    for i in range(8):
        stats = proxy.hub.keeper(f"s{i}").stats()
        assert stats["session"] == f"s{i}"


def test_sessions_do_not_block_each_other(run_proxy):
    """A session holding its lock (simulated slow prepare) must not stop
    another session's prepare from completing promptly."""
    base, cfg, proxy = run_proxy()
    lk = proxy.hub._session_lock("blocked")
    lk.acquire()
    try:
        t0 = time.time()
        status, _ = _post_json(base + "/v1/chat/completions?session=free",
                               _chat_payload("free"))
        elapsed = time.time() - t0
        assert status == 200
        assert elapsed < 5, "independent session must not wait on 'blocked'"
    finally:
        lk.release()


def test_keeper_eviction(run_proxy):
    base, cfg, proxy = run_proxy()
    cfg.keeper_ttl = 0.05
    proxy.hub._session_lock("live")
    proxy.hub.keeper("live")
    proxy.hub.keeper("gone")
    proxy.hub._keeper_used["gone"] = time.time() - 100
    # 'live' was just touched — only 'gone' goes
    assert proxy.hub.evict_idle_keepers() == 1
    assert "gone" not in proxy.hub._keepers
    assert "live" in proxy.hub._keepers


def test_keeper_eviction_keeps_pending_and_busy(run_proxy):
    base, cfg, proxy = run_proxy()
    cfg.keeper_ttl = 0.05
    s = "pending"
    proxy.hub.keeper(s)
    proxy.hub._keeper_used[s] = time.time() - 100
    proxy.hub._last[s] = {"ts": time.time(), "system": None, "messages": []}
    assert proxy.hub.evict_idle_keepers() == 0  # pending G2 flush protects it
    del proxy.hub._last[s]
    # busy session (lock held) is skipped
    proxy.hub._session_lock(s).acquire()
    try:
        assert proxy.hub.evict_idle_keepers() == 0
    finally:
        proxy.hub._session_lock(s).release()
    assert proxy.hub.evict_idle_keepers() == 1
    assert s not in proxy.hub._keepers


def test_eviction_disabled_when_ttl_zero(run_proxy):
    base, cfg, proxy = run_proxy()
    cfg.keeper_ttl = 0
    proxy.hub.keeper("s")
    proxy.hub._keeper_used["s"] = time.time() - 10_000
    assert proxy.hub.evict_idle_keepers() == 0
    assert "s" in proxy.hub._keepers


def test_archive_concurrent_hammer(tmp_path):
    """One shared Archive connection hammered from 8 threads — statement
    serialization keeps it safe; every row lands exactly once."""
    a = Archive(str(tmp_path / "hammer.db"))
    errors: list = []
    barrier = threading.Barrier(8)

    def worker(i: int):
        try:
            barrier.wait()
            for n in range(15):
                it = Item(aid=f"a{i}_{n}", turn=n, role="user", kind="text",
                          content=f"thread {i} row {n}", tokens=10 + n)
                a.put_item(f"s{i}", it)
                a.log_event(f"s{i}", "hammer")
                assert a.get(f"s{i}", f"a{i}_{n}") is not None
        except Exception as e:  # noqa: BLE001
            errors.append(f"t{i}: {e!r}")

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=30)
    assert not errors, errors
    assert a.count_items() == 8 * 15
    assert a.count_events() == 8 * 15
