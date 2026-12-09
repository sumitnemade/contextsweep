"""End-to-end universal-protocol tests: any client protocol x any upstream
protocol through a real proxy server instance with a scripted fake upstream
(no network beyond 127.0.0.1)."""
from __future__ import annotations

import json
import threading
import urllib.request
import weakref
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from contextsweep.proxy import ProxyConfig, build_server


class FakeUpstream(BaseHTTPRequestHandler):
    """Records requests; replies in the configured protocol/mode."""
    requests: list = []
    mode = "openai"      # openai | anthropic | gemini
    sse = False

    def log_message(self, fmt, *args):
        pass

    def do_POST(self):
        length = int(self.headers.get("Content-Length") or 0)
        body = json.loads(self.rfile.read(length) or b"{}")
        cls = type(self)
        cls.requests.append({"path": self.path,
                             "headers": {k.lower(): v for k, v in
                                         self.headers.items()},
                             "body": body})
        if cls.sse and cls.mode == "openai":
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()
            for piece in ("FAKE", "-OK"):
                obj = {"id": "up-1", "object": "chat.completion.chunk",
                       "model": "fake",
                       "choices": [{"index": 0,
                                    "delta": {"content": piece}}]}
                data = f"data: {json.dumps(obj)}\n\n".encode()
                self.wfile.write(f"{len(data):X}\r\n".encode() + data + b"\r\n")
            data = b"data: [DONE]\n\n"
            self.wfile.write(f"{len(data):X}\r\n".encode() + data + b"\r\n")
            self.wfile.write(b"0\r\n\r\n")
            return
        payload = self._json_reply().encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def _json_reply(self) -> str:
        cls = type(self)
        if cls.mode == "anthropic":
            return json.dumps({
                "id": "msg_up", "type": "message", "role": "assistant",
                "model": "fake-claude",
                "content": [{"type": "text", "text": "FAKE-OK"}],
                "stop_reason": "end_turn", "stop_sequence": None,
                "usage": {"input_tokens": 9, "output_tokens": 3}})
        if cls.mode == "gemini":
            return json.dumps({
                "responseId": "up-g", "candidates": [{
                    "content": {"role": "model", "parts": [{"text": "FAKE-OK"}]},
                    "finishReason": "STOP", "index": 0}],
                "modelVersion": "fake-gemini",
                "usageMetadata": {"promptTokenCount": 7,
                                  "candidatesTokenCount": 3,
                                  "totalTokenCount": 10}})
        return json.dumps({
            "id": "up-1", "object": "chat.completion", "model": "fake",
            "choices": [{"index": 0, "finish_reason": "stop",
                         "message": {"role": "assistant",
                                     "content": "FAKE-OK"}}],
            "usage": {"prompt_tokens": 7, "completion_tokens": 3,
                      "total_tokens": 10}})


@pytest.fixture()
def upstream():
    server = ThreadingHTTPServer(("127.0.0.1", 0), FakeUpstream)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    FakeUpstream.requests.clear()
    yield f"http://127.0.0.1:{port}/v1", port
    server.shutdown()


def make_proxy(monkeypatch, tmp_path, upstream_url, **env):
    """Start a proxy instance on an ephemeral port; shuts down at teardown."""
    monkeypatch.setenv("CS_UPSTREAM_BACKEND", "generic")
    monkeypatch.setenv("CS_UPSTREAM", upstream_url)
    monkeypatch.setenv("CS_PORT", "0")
    monkeypatch.setenv("CS_DB", str(tmp_path / "cs.db"))
    monkeypatch.setenv("CS_LOG", str(tmp_path / "cs.jsonl"))
    monkeypatch.delenv("CS_UPSTREAM_HEADERS", raising=False)
    monkeypatch.delenv("CS_UPSTREAM_API_KEY", raising=False)
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    server, proxy = build_server(ProxyConfig())
    port = server.server_address[1]
    threading.Thread(target=server.serve_forever, daemon=True).start()
    weakref.finalize(server, server.shutdown)
    return f"http://127.0.0.1:{port}"


def post(base, path, payload, headers=None):
    req = urllib.request.Request(
        base + path, data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json", **(headers or {})})
    with urllib.request.urlopen(req, timeout=30) as r:
        return r.status, dict(r.headers), json.loads(r.read().decode())


def last_upstream():
    assert FakeUpstream.requests, "fake upstream saw no request"
    return FakeUpstream.requests[-1]


# ------------------------------------------------------------------ matrix
def test_openai_client_openai_upstream(monkeypatch, tmp_path, upstream):
    url, _ = upstream
    base = make_proxy(monkeypatch, tmp_path, url)
    status, _, obj = post(base, "/v1/chat/completions", {
        "model": "fake", "messages": [{"role": "user", "content": "hi"}]})
    assert status == 200
    assert obj["choices"][0]["message"]["content"] == "FAKE-OK"
    assert last_upstream()["path"] == "/v1/chat/completions"


def test_gemini_client_openai_upstream(monkeypatch, tmp_path, upstream):
    url, _ = upstream
    base = make_proxy(monkeypatch, tmp_path, url)
    status, _, obj = post(base, "/v1beta/models/gemini-2.0-flash:generateContent", {
        "contents": [{"role": "user", "parts": [{"text": "hi"}]}],
        "systemInstruction": {"parts": [{"text": "be terse"}]}})
    assert status == 200
    assert obj["candidates"][0]["content"]["parts"][0]["text"] == "FAKE-OK"
    assert obj["candidates"][0]["finishReason"] == "STOP"
    up = last_upstream()
    assert up["path"] == "/v1/chat/completions"
    assert up["body"]["messages"][0] == {"role": "system", "content": "be terse"}
    assert up["body"]["messages"][1] == {"role": "user", "content": "hi"}
    assert up["body"]["model"] == "gemini-2.0-flash"


def test_gemini_tools_reach_openai_upstream(monkeypatch, tmp_path, upstream):
    url, _ = upstream
    base = make_proxy(monkeypatch, tmp_path, url)
    post(base, "/v1beta/models/gemini-x:generateContent", {
        "contents": [
            {"role": "user", "parts": [{"text": "run"}]},
            {"role": "model", "parts": [
                {"functionCall": {"name": "bash", "args": {"cmd": "ls"}}}]},
            {"role": "user", "parts": [
                {"functionResponse": {"name": "bash",
                                      "response": {"result": "ok"}}}]},
        ]})
    msgs = last_upstream()["body"]["messages"]
    assert msgs[1]["tool_calls"][0]["function"]["name"] == "bash"
    tool = msgs[2]
    assert tool["role"] == "tool"
    assert tool["tool_call_id"] == msgs[1]["tool_calls"][0]["id"]


def test_responses_client_openai_upstream(monkeypatch, tmp_path, upstream):
    url, _ = upstream
    base = make_proxy(monkeypatch, tmp_path, url)
    status, _, obj = post(base, "/v1/responses", {
        "model": "fake", "instructions": "be terse",
        "input": [{"type": "message", "role": "user",
                   "content": [{"type": "input_text", "text": "hi"}]}],
        "tools": [{"type": "function", "name": "bash", "description": "run",
                   "parameters": {"type": "object"}}]})
    assert status == 200
    assert obj["object"] == "response"
    assert obj["output"][0]["content"][0]["text"] == "FAKE-OK"
    up = last_upstream()
    assert up["body"]["tools"][0]["function"]["name"] == "bash"
    assert up["body"]["messages"][0] == {"role": "system", "content": "be terse"}


def test_anthropic_client_openai_upstream(monkeypatch, tmp_path, upstream):
    url, _ = upstream
    base = make_proxy(monkeypatch, tmp_path, url)
    status, _, obj = post(base, "/v1/messages", {
        "model": "fake", "max_tokens": 100, "system": "Be brief.",
        "messages": [{"role": "user", "content": [
            {"type": "text", "text": "anthropic hello"}]}]},
        headers={"x-api-key": "sk-1", "anthropic-version": "2023-06-01"})
    assert status == 200
    assert obj["type"] == "message"
    assert obj["content"][0]["text"] == "FAKE-OK"
    up = last_upstream()
    assert up["path"] == "/v1/chat/completions"
    assert up["body"]["messages"][0] == {"role": "system", "content": "Be brief."}
    assert up["headers"].get("x-api-key") == "sk-1"


def test_openai_client_anthropic_upstream(monkeypatch, tmp_path, upstream):
    url, port = upstream
    FakeUpstream.mode = "anthropic"
    try:
        base = make_proxy(monkeypatch, tmp_path, url,
                          CS_UPSTREAM_PROTOCOL="anthropic")
        status, _, obj = post(base, "/v1/chat/completions", {
            "model": "fake-claude", "messages": [
                {"role": "system", "content": "be terse"},
                {"role": "user", "content": "hi"}]},
            headers={"x-api-key": "sk-claude-key",
                     "anthropic-version": "2023-06-01"})
        assert status == 200
        assert obj["choices"][0]["message"]["content"] == "FAKE-OK"
        up = last_upstream()
        assert up["path"] == "/v1/messages"
        assert up["body"]["system"] == "be terse"
        assert up["body"]["messages"][0] == {"role": "user", "content": "hi"}
        assert "x-api-key" in up["headers"] or "anthropic-version" in up["headers"]
    finally:
        FakeUpstream.mode = "openai"


def test_gemini_client_gemini_upstream_passthrough(monkeypatch, tmp_path,
                                                   upstream):
    url, _ = upstream
    FakeUpstream.mode = "gemini"
    try:
        # gemini upstreams carry no /v1 path segment
        base = make_proxy(monkeypatch, tmp_path,
                          url.rsplit("/v1", 1)[0],
                          CS_UPSTREAM_PROTOCOL="gemini",
                          CS_UPSTREAM_API_KEY="goog-key")
        status, _, obj = post(base, "/v1beta/models/fake-gemini:generateContent", {
            "contents": [{"role": "user", "parts": [{"text": "hi"}]}],
            "systemInstruction": {"parts": [{"text": "be terse"}]}})
        assert status == 200
        assert obj["candidates"][0]["content"]["parts"][0]["text"] == "FAKE-OK"
        up = last_upstream()
        assert up["path"] == "/v1beta/models/fake-gemini:generateContent"
        assert up["body"]["contents"][0]["parts"][0]["text"] == "hi"
        assert up["body"]["systemInstruction"]["parts"][0]["text"] == "be terse"
        assert up["headers"].get("x-goog-api-key") == "goog-key"
    finally:
        FakeUpstream.mode = "openai"


# ---------------------------------------------------------------- tolerance
def test_headers_forwarding_and_custom(monkeypatch, tmp_path, upstream):
    url, _ = upstream
    base = make_proxy(monkeypatch, tmp_path, url,
                      CS_UPSTREAM_HEADERS='{"X-Custom-Gateway": "tok-1"}')
    post(base, "/v1/chat/completions", {
        "model": "fake", "messages": [{"role": "user", "content": "hi"}]},
        headers={"Authorization": "Bearer client-key"})
    up = last_upstream()
    assert up["headers"].get("authorization") == "Bearer client-key"
    assert up["headers"].get("x-custom-gateway") == "tok-1"


def test_gemini_key_query_param(monkeypatch, tmp_path, upstream):
    url, _ = upstream
    base = make_proxy(monkeypatch, tmp_path, url)
    req = urllib.request.Request(
        base + "/v1beta/models/gemini-x:countTokens?key=AIza-123",
        data=json.dumps({"contents": [{"parts": [{"text": "hello world"}]}]}
                        ).encode(),
        headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=30) as r:
        obj = json.loads(r.read().decode())
    assert "totalTokens" in obj


def test_models_and_cors_and_options(monkeypatch, tmp_path, upstream):
    url, _ = upstream
    base = make_proxy(monkeypatch, tmp_path, url,
                      CS_MODELS="glm-4.6,gpt-any")
    with urllib.request.urlopen(base + "/v1/models", timeout=10) as r:
        ids = [m["id"] for m in json.loads(r.read().decode())["data"]]
    assert ids == ["glm-4.6", "gpt-any"]
    with urllib.request.urlopen(base + "/v1beta/models/gemini-2.5-pro",
                                timeout=10) as r:
        obj = json.loads(r.read().decode())
    assert obj["name"] == "models/gemini-2.5-pro"
    with urllib.request.urlopen(base + "/v1beta/models", timeout=10) as r:
        obj = json.loads(r.read().decode())
    assert obj["models"][0]["name"] == "models/glm-4.6"
    req = urllib.request.Request(base + "/v1/chat/completions", method="OPTIONS")
    with urllib.request.urlopen(req, timeout=10) as r:
        assert r.status == 204
        assert r.headers.get("Access-Control-Allow-Origin") == "*"


def test_gemini_streaming_via_openai_upstream(monkeypatch, tmp_path, upstream):
    url, _ = upstream
    FakeUpstream.sse = True
    try:
        base = make_proxy(monkeypatch, tmp_path, url)
        req = urllib.request.Request(
            base + "/v1beta/models/gemini-x:streamGenerateContent?alt=sse",
            data=json.dumps({"contents": [
                {"role": "user", "parts": [{"text": "hi"}]}]}).encode(),
            headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=30) as r:
            body = r.read().decode()
        events = [json.loads(l[5:]) for l in body.splitlines()
                  if l.startswith("data:")]
        text = "".join(p["text"] for e in events for p in
                       ((e.get("candidates") or [{}])[0].get("content")
                        or {}).get("parts", []) if "text" in p)
        assert text == "FAKE-OK"
        assert events[-1]["candidates"][0]["finishReason"] == "STOP"
    finally:
        FakeUpstream.sse = False


def test_responses_streaming_via_openai_upstream(monkeypatch, tmp_path, upstream):
    url, _ = upstream
    FakeUpstream.sse = True
    try:
        base = make_proxy(monkeypatch, tmp_path, url)
        req = urllib.request.Request(
            base + "/v1/responses",
            data=json.dumps({"model": "fake", "input": "hi",
                             "stream": True}).encode(),
            headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=30) as r:
            body = r.read().decode()
        types = [e.split("\n")[0][7:] for e in body.split("\n\n") if e.strip()]
        assert types[0] == "response.created"
        assert "response.output_text.delta" in types
        assert types[-1] == "response.completed"
        final = json.loads(body.split("\n\n")[-2].split("\n", 1)[1][5:])
        assert final["response"]["output_text"] == "FAKE-OK"
    finally:
        FakeUpstream.sse = False
