"""Integration tests for the contextsweep proxy (offline: fake upstream).

The fake upstream here only exists to make tests deterministic — the REAL
end-to-end pass (codex CLI -> proxy -> GLM) is live evidence, see
LIVE_PASS.md; it is deliberately NOT part of pytest.
"""
from __future__ import annotations

import json
import threading
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from contextsweep.archive import Archive
from contextsweep.proxy import ProxyConfig, build_server
from contextsweep.manager import STUB_MARK


# --------------------------------------------------------------- fake upstream
class FakeUpstream(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    received: list = []  # class-level capture

    def log_message(self, *a):
        pass

    def do_GET(self):
        body = json.dumps({"object": "list", "data": []}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        n = int(self.headers.get("Content-Length") or 0)
        payload = json.loads(self.rfile.read(n) or b"{}")
        FakeUpstream.received.append({"path": self.path, "payload": payload})
        msgs = payload.get("messages") or []
        last_user = next((m for m in reversed(msgs) if m.get("role") == "user"), {})
        content = last_user.get("content")
        if isinstance(content, list):
            content = " ".join(b.get("text", "") for b in content if isinstance(b, dict))
        if payload.get("stream"):
            chunks = [
                {"choices": [{"delta": {"role": "assistant"}, "index": 0}]},
                {"choices": [{"delta": {"content": "STREAM-OK "}, "index": 0}]},
                {"choices": [{"delta": {"content":
                    f"{str(content)[:40]} with enough padding text to clear "
                    "the twelve token archive floor"}, "index": 0}]},
                {"choices": [{"delta": {}, "finish_reason": "stop"}], "usage": {"total_tokens": 9}},
            ]
            sse = "".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n"
            raw = sse.encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)
        else:
            body = json.dumps({
                "id": "fake", "object": "chat.completion", "model": payload.get("model"),
                "choices": [{"index": 0, "finish_reason": "stop",
                             "message": {"role": "assistant",
                                         "content": f"FAKE-REPLY {str(content)[:60]}"}}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5},
            }).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)


def _doc(path: str, token: str, lines: int = 40) -> str:
    body = "\n".join(f"{path} line {i}: filler {token} " + "x" * 20 for i in range(lines))
    return f"BEGIN {path}\n{body}\n{token}=SECRET-END"


# ------------------------------------------------------------------- harness
@pytest.fixture()
def fake_upstream():
    srv = ThreadingHTTPServer(("127.0.0.1", 0), FakeUpstream)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    FakeUpstream.received.clear()
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()
    srv.server_close()


@pytest.fixture()
def run_proxy(fake_upstream, tmp_path):
    started: list = []

    def _start(session_default="proxy", policy_over=None):
        cfg = ProxyConfig()
        cfg.host = "127.0.0.1"
        cfg.port = 0
        cfg.db_path = str(tmp_path / f"cs-{len(started)}.db")
        cfg.session = session_default
        cfg.backend = "generic"
        cfg.upstream = fake_upstream
        cfg.log_path = str(tmp_path / f"log-{len(started)}.jsonl")
        if policy_over:
            cfg.policy_env.update(policy_over)
        server, proxy = build_server(cfg)
        th = threading.Thread(target=server.serve_forever, daemon=True)
        th.start()
        started.append(server)
        return f"http://127.0.0.1:{server.server_address[1]}", cfg, proxy

    yield _start
    for s in started:
        s.shutdown()
        s.server_close()


def _post(url, payload, headers=None, raw=False):
    req = urllib.request.Request(
        url, data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json", **(headers or {})}, method="POST")
    with urllib.request.urlopen(req, timeout=30) as r:
        body = r.read()
        return r.status, dict(r.headers), (body if raw else json.loads(body))


# ------------------------------------------------------------------- tests
def test_openai_nonstream_roundtrip_preserves_system(run_proxy):
    url, cfg, proxy = run_proxy()
    st, hdrs, body = _post(url + "/v1/chat/completions", {
        "model": "test-model",
        "messages": [
            {"role": "system", "content": "You are terse."},
            {"role": "user", "content": "hello proxy"},
        ],
    }, headers={"X-CS-Session": "s-round"})
    assert st == 200
    assert body["choices"][0]["message"]["content"].startswith("FAKE-REPLY")
    up = FakeUpstream.received[-1]
    assert up["payload"]["messages"][0]["content"] == "You are terse."
    assert hdrs.get("X-Contextsweep-Session") == "s-round"
    # newest user message archived (G2 ingest), system never archived
    rows = Archive(cfg.db_path).list_items("s-round")
    assert any("hello proxy" in r["content"] for r in rows)
    assert not any("You are terse." in r["content"] for r in rows), \
        "system boilerplate must stay out of the archive"


def test_proxy_evicts_and_archives_with_stub(run_proxy):
    url, cfg, proxy = run_proxy(policy_over={
        "max_context_tokens": 500, "protect_recent_messages": 1,
        "response_reserve_tokens": 100,
    })
    big = _doc("docs/bonsai.md", "BONSAI_TOKEN", lines=30)
    st, hdrs, body = _post(url + "/v1/chat/completions", {
        "model": "m",
        "messages": [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": big},
            {"role": "assistant", "content": "noted."},
            {"role": "user", "content": "What token does the doc define?"},
        ],
    }, headers={"X-CS-Session": "s-evict"})
    assert st == 200
    managed = hdrs.get("X-Contextsweep-Managed", "")
    assert managed.split()[0].endswith("ev") and not managed.startswith("0ev"), managed
    up = FakeUpstream.received[-1]
    sent = json.dumps(up["payload"]["messages"])
    assert STUB_MARK in sent, "big message must be stubbed before upstream"
    assert "SECRET-END" not in sent, "archived original must not leak upstream"
    # archive holds the original, recallable
    arch = Archive(cfg.db_path)
    rows = arch.list_items("s-evict")
    hit = [r for r in rows if "SECRET-END" in r["content"]]
    assert hit, "full content must be archived"
    rec = proxy.hub.keeper("s-evict").recall(hit[0]["aid"])
    assert "SECRET-END" in rec["content"]


def test_proxy_stream_passthrough_and_assistant_ingest(run_proxy):
    url, cfg, proxy = run_proxy()
    st, hdrs, raw = _post(url + "/v1/chat/completions", {
        "model": "m", "stream": True,
        "messages": [{"role": "user", "content": "stream me"}],
    }, headers={"X-CS-Session": "s-stream"}, raw=True)
    assert st == 200
    text = raw.decode()
    assert "data: [DONE]" in text and "STREAM-OK" in text
    assert text.count("\n\n") >= 4, "SSE blank-line separators preserved"
    rows = Archive(cfg.db_path).list_items("s-stream")
    joined = " ".join(r["content"] for r in rows)
    assert "STREAM-OK" in joined, "assistant reply ingested after stream"
    assert "stream me" in joined


def test_anthropic_messages_passthrough(run_proxy, monkeypatch):
    monkeypatch.setenv("CS_UPSTREAM_PROTOCOL", "anthropic")
    url, cfg, proxy = run_proxy()
    st, hdrs, body = _post(url + "/v1/messages", {
        "model": "claude-x", "max_tokens": 100,
        "system": "Be brief.",
        "messages": [{"role": "user", "content": [
            {"type": "text", "text": "anthropic hello"}]}],
    }, headers={"X-CS-Session": "s-anth", "x-api-key": "k", "anthropic-version": "2023-06-01"})
    assert st == 200
    up = FakeUpstream.received[-1]
    assert up["path"] == "/v1/messages"
    assert up["payload"]["system"] == "Be brief."
    assert up["payload"]["messages"][0]["content"][0]["text"] == "anthropic hello"
    rows = Archive(cfg.db_path).list_items("s-anth")
    assert any("anthropic hello" in r["content"] for r in rows)


def test_session_via_query_param(run_proxy):
    url, cfg, proxy = run_proxy(session_default="default-sess")
    st, _, _ = _post(url + "/v1/chat/completions?session=qsess", {
        "model": "m", "messages": [{"role": "user", "content": "query session"}]})
    assert st == 200
    assert any("query session" in r["content"] for r in Archive(cfg.db_path).list_items("qsess"))
    _post(url + "/v1/chat/completions", {
        "model": "m", "messages": [{"role": "user", "content": "fallback session"}]})
    assert any("fallback session" in r["content"]
               for r in Archive(cfg.db_path).list_items("default-sess"))


def test_models_and_health(run_proxy):
    url, cfg, proxy = run_proxy()
    with urllib.request.urlopen(url + "/v1/models", timeout=10) as r:
        assert r.status == 200
        assert "data" in json.loads(r.read())
    with urllib.request.urlopen(url + "/health", timeout=10) as r:
        h = json.loads(r.read())
    assert h["service"] == "contextsweep-proxy" and h["backend"] == "generic"


def test_upstream_path_mapping():
    cfg = ProxyConfig()
    cfg.upstream = "https://api.openai.com/v1"
    assert cfg.upstream_path("/v1/chat/completions") == "/v1/chat/completions"
    cfg.upstream = "https://api.z.ai/api/paas/v4"
    assert cfg.upstream_path("/v1/chat/completions") == "/api/paas/v4/chat/completions"
    cfg.upstream = "https://api.anthropic.com/v1"
    assert cfg.upstream_path("/v1/messages") == "/v1/messages"


def test_bad_json_400(run_proxy):
    import urllib.error
    req = urllib.request.Request(run_proxy()[0] + "/v1/chat/completions",
                                 data=b"not json", method="POST")
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            assert r.status == 200
    except urllib.error.HTTPError as e:
        assert e.code == 400
        assert "not JSON" in e.read().decode()


def test_curation_collects_dead_store_under_budget(run_proxy):
    """v0.5: a superseded analyze dump is stubbed on a small UNDER-budget
    request — liveness, not size — and stays recallable."""
    dump_v1 = "\n".join(f"lib/model_{i:02d}.dart • error E{i}: unused import"
                        for i in range(20)) + "\n20 issues found"
    dump_v2 = "\n".join(f"lib/model_{i:02d}.dart • info I{i}: lint note"
                        for i in range(20)) + "\n20 infos found"
    conv = [
        {"role": "user", "content": "Run flutter analyze and fix all issues."},
        {"role": "assistant", "content": None, "tool_calls": [
            {"id": "c1", "type": "function",
             "function": {"name": "shell",
                          "arguments": '{"command":["flutter","analyze"]}'}}]},
        {"role": "tool", "tool_call_id": "c1", "content": dump_v1},
        {"role": "assistant", "content": "Seen."},
        {"role": "assistant", "content": None, "tool_calls": [
            {"id": "c2", "type": "function",
             "function": {"name": "shell",
                          "arguments": '{"command":["flutter","analyze"]}'}}]},
        {"role": "tool", "tool_call_id": "c2", "content": dump_v2},
        {"role": "assistant", "content": "All fixed."},
        {"role": "user", "content": "Anything else pending?"},
    ]
    url, cfg, proxy = run_proxy(policy_over={"stale_sweep": False,
                                             "protect_recent_messages": 2})
    st, hdrs, body = _post(url + "/v1/chat/completions",
                           {"model": "m", "messages": conv},
                           headers={"X-CS-Session": "s-cur"})
    assert st == 200
    managed = hdrs.get("X-Contextsweep-Managed", "")
    assert managed.startswith("1ev superseded=1"), managed
    sent = FakeUpstream.received[-1]["payload"]["messages"]
    tools = [m for m in sent if m.get("role") == "tool"]
    assert tools[0]["content"].startswith(STUB_MARK), "dead store stubbed"
    assert tools[1]["content"] == dump_v2, "newest store untouched"
    assert any(m.get("role") == "user" and m["content"].startswith(
        "Run flutter analyze and fix all issues.") for m in sent), \
        "task statement forwarded verbatim"
    rows = Archive(cfg.db_path).list_items("s-cur")
    assert any("20 issues found" in r["content"] for r in rows)
    rec = proxy.hub.keeper("s-cur").recall(
        next(r["aid"] for r in rows if "20 issues found" in r["content"]))
    assert rec["content"] == dump_v1
