import json
import os
import sys
import threading

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from contextsweep.types import Policy  # noqa: E402


# ------------------------------------------------------- shared fake upstream
# (test_proxy.py keeps its own richer copy with request capture; this minimal
# one serves the enterprise-hardening tests in test_security / test_ops)
class FakeUpstream(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass

    def _reply(self, raw: bytes, ctype: str):
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):
        self._reply(json.dumps({"object": "list", "data": []}).encode(),
                    "application/json")

    def do_POST(self):
        n = int(self.headers.get("Content-Length") or 0)
        payload = json.loads(self.rfile.read(n) or b"{}")
        msgs = payload.get("messages") or []
        last_user = next((m for m in reversed(msgs) if m.get("role") == "user"), {})
        content = last_user.get("content")
        if isinstance(content, list):
            content = " ".join(b.get("text", "") for b in content if isinstance(b, dict))
        if payload.get("stream"):
            chunks = [
                {"choices": [{"delta": {"role": "assistant"}, "index": 0}]},
                {"choices": [{"delta": {"content": "STREAM-OK "}, "index": 0}]},
                {"choices": [{"delta": {"content": f"{str(content)[:40]} and some "
                                                    "padding so the archive floor clears"},
                              "index": 0}]},
                {"choices": [{"delta": {}, "finish_reason": "stop"}],
                 "usage": {"total_tokens": 9}},
            ]
            sse = "".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n"
            self._reply(sse.encode(), "text/event-stream")
        else:
            self._reply(json.dumps({
                "id": "fake", "object": "chat.completion",
                "model": payload.get("model"),
                "choices": [{"index": 0, "finish_reason": "stop",
                             "message": {"role": "assistant",
                                         "content": f"FAKE-REPLY {str(content)[:60]}"}}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5},
            }).encode(), "application/json")


@pytest.fixture()
def fake_upstream():
    srv = ThreadingHTTPServer(("127.0.0.1", 0), FakeUpstream)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()
    srv.server_close()


def scaffold_text(n_lines: int = 120) -> str:
    lines = ["PROJECT SCAFFOLD EXAMPLE (reference only, may become stale)"]
    for i in range(n_lines):
        lines.append(
            f"src/app/module_{i:02d}.py — def scaffold_fn_{i}(): pass  # boilerplate line {i}"
        )
    return "\n".join(lines)


def big_tool_result(tag: str, n: int = 15) -> str:
    return "\n".join(
        f"{tag}/gen/file_{i:03d}.py: def helper_{i}(x): return x + {i}  # generated content"
        for i in range(n)
    )


def build_conversation(
    scaffold_lines: int = 120,
    old_result_lines: int = 15,
    auth_result_lines: int = 100,
):
    """A realistic tool-using-agent conversation.

    Turn 0 is the classic stale-scaffold case: a big example dump that stops
    being relevant once the real task ("fix the login bug in auth.py") starts.
    """
    system = "You are a precise coding agent. Follow repo conventions."
    msgs = [{"role": "user", "content": scaffold_text(scaffold_lines)}]
    for t in range(4):
        msgs.append({
            "role": "assistant",
            "content": [{
                "type": "tool_use", "id": f"tu_{t}",
                "name": "read_file", "input": {"path": f"src/old_{t}.py"},
            }],
        })
        msgs.append({
            "role": "user",
            "content": [{
                "type": "tool_result", "tool_use_id": f"tu_{t}",
                "content": big_tool_result(f"old_{t}", old_result_lines),
            }],
        })
        msgs.append({
            "role": "assistant",
            "content": f"Reviewed old_{t}. Nothing critical found in chunk {t}.",
        })
    msgs.append({
        "role": "user",
        "content": "Now fix the login bug in auth.py. IMPORTANT: keep the token refresh flow intact.",
    })
    msgs.append({
        "role": "assistant",
        "content": [{
            "type": "tool_use", "id": "tu_auth",
            "name": "read_file", "input": {"path": "src/auth.py"},
        }],
    })
    msgs.append({
        "role": "user",
        "content": [{
            "type": "tool_result", "tool_use_id": "tu_auth",
            "content": big_tool_result("auth", auth_result_lines),
        }],
    })
    msgs.append({
        "role": "assistant",
        "content": "Root cause found: verify_token checks expiry with local time instead of UTC.",
    })
    return system, msgs


def assert_pairing_valid(msgs):
    """Every tool_result must follow an earlier assistant tool_use with the same id."""
    seen_tool_uses = set()
    for m in msgs:
        content = m.get("content")
        for b in (content if isinstance(content, list) else []):
            if b.get("type") == "tool_use":
                seen_tool_uses.add(b["id"])
            elif b.get("type") == "tool_result":
                assert b["tool_use_id"] in seen_tool_uses, (
                    f"orphan tool_result {b.get('tool_use_id')}"
                )


def tight_policy(**over):
    p = Policy(
        max_context_tokens=4500,
        response_reserve_tokens=500,
        protect_recent_messages=4,
    )
    for k, v in over.items():
        setattr(p, k, v)
    return p


@pytest.fixture
def conv():
    return build_conversation()


# ------------------------------------------------- shared proxy test helpers
def _free_port() -> int:
    import socket
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def post_json(url: str, payload: dict, token: str = None):
    import json as _json
    import urllib.error
    import urllib.request
    data = _json.dumps(payload).encode()
    hdrs = {"Content-Type": "application/json"}
    if token:
        hdrs["x-cs-token"] = token
    req = urllib.request.Request(url, data=data, headers=hdrs)
    try:
        with urllib.request.urlopen(req, timeout=5) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


@pytest.fixture()
def run_proxy(fake_upstream, tmp_path):
    """Start a proxy against the fake upstream; kwargs set cfg attributes,
    policy=<dict> merges into policy_env."""
    started: list = []

    def _start(**over):
        from contextsweep.proxy import ProxyConfig, build_server
        cfg = ProxyConfig()
        cfg.host = "127.0.0.1"
        cfg.port = 0
        cfg.db_path = str(tmp_path / f"cs-{len(started)}.db")
        cfg.backend = "generic"
        cfg.upstream = fake_upstream
        cfg.log_path = str(tmp_path / f"log-{len(started)}.jsonl")
        policy = over.pop("policy", None)
        for k, v in over.items():
            setattr(cfg, k, v)
        if policy:
            cfg.policy_env.update(policy)
        server, proxy = build_server(cfg)
        th = threading.Thread(target=server.serve_forever, daemon=True)
        th.start()
        started.append((server, proxy))
        return f"http://127.0.0.1:{server.server_address[1]}", cfg, proxy

    yield _start
    for server, _ in started:
        server.shutdown()
        server.server_close()


# underscore aliases: the test modules import the plain helpers by these names
_post_json = post_json
_free_port = _free_port
