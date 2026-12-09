"""Operational-hardening tests: graceful shutdown (P0-G5), metrics and
request ids (P0-G2), backup (P0-G4)."""
from __future__ import annotations

import json
import os
import signal
import sqlite3
import subprocess
import sys
import time
import urllib.error
import urllib.request

import pytest

from contextsweep.manager import ContextSweep

from conftest import _free_port, _post_json  # noqa: E402 — plain helpers
# (run_proxy is a pytest fixture in conftest.py — auto-discovered, never import it)


# ---------------------------------------------------------------- P0-G5 tests
def test_inflight_counter_and_drain(run_proxy):
    _, _, proxy = run_proxy()
    assert proxy.wait_drain(0.05) == 0  # idle: nothing in flight
    proxy.begin_request()
    assert proxy.wait_drain(0.05) == 1  # timed out, still in flight
    proxy.end_request()
    assert proxy.wait_drain(0.05) == 0


def test_flush_all_archives_tracked_messages(run_proxy):
    base, cfg, proxy = run_proxy()
    status, _ = _post_json(base + "/v1/chat/completions", {
        "model": "m", "messages": [
            {"role": "user",
             "content": "graceful-shutdown-payload-42 keep me please"}]})
    assert status == 200
    # tracked but not yet idle (idle_flush_secs default 900) — shutdown path
    flushed = proxy.flush_all()
    assert flushed >= 1
    items = proxy.hub.archive.list_items("proxy")
    blob = " ".join(r["content"] for r in items)
    assert "graceful-shutdown-payload-42" in blob


@pytest.mark.skipif(os.name != "posix" or not hasattr(os, "kill"),
                    reason="SIGTERM subprocess test needs POSIX")
def test_sigterm_graceful_shutdown_subprocess(fake_upstream, tmp_path):
    """Full main()-level integration: start proxy, chat, SIGTERM, verify
    clean exit code, shutdown log line, and archived content."""
    port = _free_port()
    root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    db = str(tmp_path / "sig.db")
    log = str(tmp_path / "sig.jsonl")
    env = dict(os.environ,
               PYTHONPATH=root,
               CS_UPSTREAM_BACKEND="generic",
               CS_UPSTREAM=fake_upstream,
               CS_DB=db,
               CS_LOG=log,
               CS_PORT=str(port))
    proc = subprocess.Popen(
        [sys.executable, "-m", "contextsweep.proxy",
         "--host", "127.0.0.1", "--port", str(port)],
        env=env, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    base = f"http://127.0.0.1:{port}"
    deadline = time.time() + 15
    ready = False
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(base + "/healthz", timeout=1) as r:
                if r.status == 200:
                    ready = True
                    break
        except (OSError, urllib.error.URLError):
            time.sleep(0.1)
    assert ready, f"proxy did not become ready; stderr={proc.stderr.read(2000)!r}"
    status, _ = _post_json(base + "/v1/chat/completions", {
        "model": "m", "messages": [{"role": "user",
                                    "content": "sigterm payload KEEP-77"}]})
    assert status == 200
    os.kill(proc.pid, signal.SIGTERM)
    rc = proc.wait(timeout=15)
    assert rc == 0, "SIGTERM must exit cleanly, not die mid-write"
    lines = [json.loads(l) for l in open(log, encoding="utf-8") if l.strip()]
    shutdown = [l for l in lines if l.get("dir") == "shutdown"]
    assert shutdown, "graceful shutdown must be logged"
    assert shutdown[-1].get("sessions_flushed", 0) >= 1
    # the un-flushed conversation survived because drain+flush ran first
    conn = sqlite3.connect(db)
    rows = conn.execute("SELECT content FROM items").fetchall()
    conn.close()
    assert any("KEEP-77" in r[0] for r in rows), \
        "shutdown flush must archive the last exchange"


# ---------------------------------------------------------------- P0-G2 tests
def _get(url: str, token: str = None):
    req = urllib.request.Request(url)
    if token:
        req.add_header("x-cs-token", token)
    try:
        with urllib.request.urlopen(req, timeout=5) as r:
            return r.status, dict(r.headers), r.read()
    except urllib.error.HTTPError as e:
        return e.code, dict(e.headers), e.read()


def test_metrics_scrape_shape(run_proxy):
    base, cfg, proxy = run_proxy()
    status, _ = _post_json(base + "/v1/chat/completions", {
        "model": "m", "messages": [{"role": "user", "content": "hello"}]})
    assert status == 200
    st, hdrs, body = _get(base + "/metrics")
    assert st == 200
    text = body.decode()
    assert hdrs.get("Content-Type", "").startswith("text/plain")
    for needle in (
        "# TYPE cs_requests_total counter",
        'cs_requests_total{method="POST",route="chat_completions"} 1',
        'cs_responses_total{status="200"} 1',
        "# TYPE cs_tokens_before_total counter",
        "# TYPE cs_request_latency_seconds histogram",
        'cs_request_latency_seconds_bucket{le="0.005"}',
        'cs_request_latency_seconds_count 1',
        "# TYPE cs_archive_items gauge",
        'cs_requests_total{method="GET",route="/metrics"} 1',
    ):
        assert needle in text, f"missing {needle!r} in metrics body"


def test_request_id_echoed_and_unique(run_proxy):
    base, cfg, proxy = run_proxy()
    _, h1, _ = _get(base + "/health")
    _, h2, _ = _get(base + "/health")
    rid1, rid2 = h1.get("X-CS-Request-Id"), h2.get("X-CS-Request-Id")
    assert rid1 and rid1.startswith("req_")
    assert rid2 and rid2.startswith("req_") and rid1 != rid2


def test_request_id_in_proxy_log_and_archive_events(run_proxy):
    base, cfg, proxy = run_proxy(
        policy={"max_context_tokens": 4500, "response_reserve_tokens": 500,
                "protect_recent_messages": 4})
    from conftest import build_conversation
    system, msgs = build_conversation()
    status, _ = _post_json(base + "/v1/chat/completions",
                           {"model": "m", "system": system, "messages": msgs})
    assert status == 200
    # proxy log line carries the same rid
    lines = [json.loads(l) for l in open(cfg.log_path, encoding="utf-8")]
    req_lines = [l for l in lines if l.get("dir") == "req"]
    assert req_lines and req_lines[-1].get("rid", "").startswith("req_")
    # evictions happened (tight policy) and their events carry [req:...]
    st, _, body = _get(base + "/metrics")
    assert "cs_evictions_total{reason=" in body.decode()
    rows = proxy.hub.archive.conn.execute(
        "SELECT detail FROM events WHERE detail LIKE '%[req:%'").fetchall()
    assert rows, "archive events must be correlated to request ids"


def test_metrics_scrapes_reflect_requests(run_proxy):
    base, cfg, proxy = run_proxy()
    _get(base + "/healthz")
    _get(base + "/healthz")
    st, hdrs, body = _get(base + "/metrics")
    text = body.decode()
    assert 'cs_requests_total{method="GET",route="/healthz"} 2' in text


def test_unit_metrics_render():
    from contextsweep.proxy import Metrics
    m = Metrics()
    m.incr("cs_requests_total", {"method": "GET"})
    m.incr("cs_requests_total", {"method": "GET"})
    m.incr("cs_requests_total", {"method": "POST"})
    m.gauge("cs_sessions_active", 3)
    m.observe("cs_request_latency_seconds", 0.003)
    m.observe("cs_request_latency_seconds", 2.0)
    text = m.render()
    assert '# TYPE cs_requests_total counter' in text
    assert 'cs_requests_total{method="GET"} 2' in text
    assert 'cs_requests_total{method="POST"} 1' in text
    assert '# TYPE cs_sessions_active gauge' in text
    assert "cs_sessions_active 3" in text
    assert '# TYPE cs_request_latency_seconds histogram' in text
    assert 'cs_request_latency_seconds_bucket{le="0.005"} 1' in text
    assert 'cs_request_latency_seconds_bucket{le="2.5"} 2' in text
    assert 'cs_request_latency_seconds_bucket{le="+Inf"} 2' in text
    assert "cs_request_latency_seconds_sum 2.003" in text
    # buckets are cumulative
    assert 'cs_request_latency_seconds_bucket{le="0.01"} 1' in text


# ---------------------------------------------------------------- P0-G4 tests
def test_archive_backup_snapshot(tmp_path):
    from contextsweep.archive import Archive
    from contextsweep.manager import ContextSweep
    db = str(tmp_path / "src.db")
    keeper = ContextSweep(archive_path=db, session="backup-test")
    keeper.flush(messages=[{"role": "user",
                            "content": "backup-me payload B-42"}])
    src = Archive(db)
    dest = str(tmp_path / "snapshot.db")
    res = src.backup(dest)
    assert res["items"] >= 1 and res["dest"] == dest
    chk = sqlite3.connect(dest)
    n = chk.execute("SELECT COUNT(*) FROM items").fetchone()[0]
    ev = chk.execute("SELECT COUNT(*) FROM events").fetchone()[0]
    chk.close()
    assert n == res["items"] and ev >= 1
    # source remains usable after backup
    assert src.count_items() == res["items"]
    src.close()


def test_backup_while_proxy_serving(run_proxy, tmp_path):
    base, cfg, proxy = run_proxy()
    status, _ = _post_json(base + "/v1/chat/completions", {
        "model": "m", "messages": [{"role": "user",
                                    "content": "live backup L-99"}]})
    assert status == 200
    dest = str(tmp_path / "live.db")
    res = proxy.hub.archive.backup(dest)
    chk = sqlite3.connect(dest)
    blob = " ".join(r[0] for r in chk.execute("SELECT content FROM items"))
    chk.close()
    assert "L-99" in blob


def test_cli_backup_command(tmp_path):
    from contextsweep import cli
    db = str(tmp_path / "cli.db")
    keeper = ContextSweep(archive_path=db, session="cli-backup")
    keeper.flush(messages=[{"role": "user",
                            "content": "cli backup payload C-7 " + "filler " * 10}])
    dest = str(tmp_path / "cli-snap.db")
    rc = cli.main(["backup", dest, "--db", db])
    assert rc == 0 and os.path.exists(dest)
    chk = sqlite3.connect(dest)
    blob = " ".join(r[0] for r in chk.execute("SELECT content FROM items"))
    chk.close()
    assert "C-7" in blob
    # timestamped default name when dest omitted
    rc = cli.main(["backup", "--db", db])
    assert rc == 0
    import glob
    assert glob.glob(db + "-backup-*.db")
