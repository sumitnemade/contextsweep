"""MCP stdio server tests: real subprocess, real JSON-RPC over pipes."""
import json
import os
import subprocess
import sys

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

EXPECTED_TOOLS = {
    "contextsweep_retrieve",
    "contextsweep_search",
    "contextsweep_ingest",
    "contextsweep_pin",
    "contextsweep_unpin",
    "contextsweep_stats",
    "contextsweep_sessions",
}


class Client:
    """A contextsweep MCP server speaking newline-delimited JSON-RPC."""

    def __init__(self, tmp_path, session="cc", db_name="cs.db"):
        env = dict(
            os.environ,
            PYTHONPATH=REPO,
            CS_DB=str(tmp_path / db_name),
            CS_SESSION=session,
        )
        self.p = subprocess.Popen(
            [sys.executable, "-m", "contextsweep.mcp_server"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL, text=True, env=env, cwd=REPO,
        )
        self._next_id = 0

    def send(self, obj):
        self.p.stdin.write(json.dumps(obj) + "\n")
        self.p.stdin.flush()

    def recv(self):
        line = self.p.stdout.readline()
        assert line, "server closed stdout unexpectedly"
        return json.loads(line)

    def request(self, method, params=None):
        self._next_id += 1
        req = {"jsonrpc": "2.0", "id": self._next_id, "method": method}
        if params is not None:
            req["params"] = params
        self.send(req)
        resp = self.recv()
        assert resp["id"] == self._next_id, "response id mismatch"
        return resp

    def close(self):
        self.p.stdin.close()
        return self.p.wait(timeout=10)


def _initialize(client, version="2025-06-18"):
    return client.request("initialize", {
        "protocolVersion": version, "capabilities": {},
        "clientInfo": {"name": "test-client", "version": "0.0.1"},
    })


def test_initialize_echoes_supported_version(tmp_path):
    c = Client(tmp_path)
    try:
        resp = _initialize(c, "2025-06-18")
        result = resp["result"]
        assert result["protocolVersion"] == "2025-06-18"
        assert result["serverInfo"]["name"] == "contextsweep"
        assert "tools" in result["capabilities"]
        assert "search" in result.get("instructions", "")
    finally:
        assert c.close() == 0  # clean shutdown when stdin closes


def test_initialize_unknown_version_falls_back_to_latest(tmp_path):
    c = Client(tmp_path)
    try:
        result = _initialize(c, "1999-01-01")["result"]
        assert result["protocolVersion"] == "2025-11-25"
    finally:
        c.close()


def test_tools_list(tmp_path):
    c = Client(tmp_path)
    try:
        _initialize(c)
        tools = c.request("tools/list")["result"]["tools"]
        assert {t["name"] for t in tools} == EXPECTED_TOOLS
        for t in tools:
            assert t["inputSchema"]["type"] == "object"
            assert t["description"]
    finally:
        c.close()


def test_ping_and_unknown_method(tmp_path):
    c = Client(tmp_path)
    try:
        _initialize(c)
        assert c.request("ping")["result"] == {}
        resp = c.request("resources/list")
        assert resp["error"]["code"] == -32601
        assert "Method not found" in resp["error"]["message"]
    finally:
        c.close()


def test_notification_gets_no_response(tmp_path):
    c = Client(tmp_path)
    try:
        _initialize(c)
        c.send({"jsonrpc": "2.0", "method": "notifications/initialized"})
        resp = c.request("ping")  # first reply after the notification
        assert resp["result"] == {}  # proves the notification produced none
    finally:
        c.close()


def test_malformed_line_gets_parse_error_then_recovers(tmp_path):
    c = Client(tmp_path)
    try:
        c.p.stdin.write("this is not json\n")
        c.p.stdin.flush()
        resp = c.recv()
        assert resp["error"]["code"] == -32700
        _initialize(c)  # server keeps serving
    finally:
        c.close()


def _ingest(c, text, session=None, pinned=False):
    args = {"text": text}
    if session:
        args["session"] = session
    if pinned:
        args["pinned"] = True
    resp = c.request("tools/call", {"name": "contextsweep_ingest", "arguments": args})
    r = resp["result"]
    assert r["isError"] is False
    return r["content"][0]["text"]


def test_tool_roundtrip_ingest_search_retrieve_stats(tmp_path):
    c = Client(tmp_path)
    try:
        _initialize(c)
        note = _ingest(c, "Launch decision: ship the auth refactor on 2026-01-15")
        aid = note.split()[1]
        assert aid.startswith("cs_m_")

        hits = json.loads(c.request("tools/call", {
            "name": "contextsweep_search",
            "arguments": {"query": "launch decision ship"},
        })["result"]["content"][0]["text"])
        assert hits and hits[0]["archive_id"] == aid

        got = c.request("tools/call", {
            "name": "contextsweep_retrieve", "arguments": {"archive_id": aid},
        })["result"]["content"][0]["text"]
        assert "2026-01-15" in got

        c.request("tools/call", {"name": "contextsweep_pin",
                                 "arguments": {"archive_id": aid}})
        stats = json.loads(c.request("tools/call", {
            "name": "contextsweep_stats", "arguments": {},
        })["result"]["content"][0]["text"])
        assert stats["items"] == 1
        sessions = json.loads(c.request("tools/call", {
            "name": "contextsweep_sessions", "arguments": {},
        })["result"]["content"][0]["text"])
        assert any(s["session"] == "cc" and s["items"] == 1 for s in sessions)
    finally:
        c.close()


def test_search_all_across_sessions(tmp_path):
    c = Client(tmp_path)
    try:
        _initialize(c)
        _ingest(c, "Kubernetes cluster migration runbook", session="cc:a")
        _ingest(c, "Postgres migration rollback plan", session="cc:b")
        _ingest(c, "Redis cache eviction tuning notes")  # default session "cc"
        hits = json.loads(c.request("tools/call", {
            "name": "contextsweep_search",
            "arguments": {"query": "migration", "k": 5, "session": "all"},
        })["result"]["content"][0]["text"])
        assert {h["session"] for h in hits} == {"cc:a", "cc:b"}
        # a plain search stays inside the configured default session only,
        # and single-session hits carry no "session" tag
        plain = json.loads(c.request("tools/call", {
            "name": "contextsweep_search",
            "arguments": {"query": "cache eviction tuning"},
        })["result"]["content"][0]["text"])
        assert len(plain) == 1 and "session" not in plain[0]
        got = c.request("tools/call", {
            "name": "contextsweep_retrieve",
            "arguments": {"archive_id": plain[0]["archive_id"]},
        })["result"]["content"][0]["text"]
        assert "Redis" in got
    finally:
        c.close()


def test_retrieve_unknown_id_sets_is_error(tmp_path):
    c = Client(tmp_path)
    try:
        _initialize(c)
        r = c.request("tools/call", {
            "name": "contextsweep_retrieve",
            "arguments": {"archive_id": "cs_9999_nope"},
        })["result"]
        assert r["isError"] is True
        assert "error" in r["content"][0]["text"]
    finally:
        c.close()


def test_search_on_empty_session_returns_valid_json(tmp_path):
    # regression: BM25 on an empty corpus used to raise IndexError
    c = Client(tmp_path)
    try:
        _initialize(c)
        resp = c.request("tools/call", {
            "name": "contextsweep_search", "arguments": {"query": "anything"},
        })["result"]
        assert resp["isError"] is False
        assert json.loads(resp["content"][0]["text"]) == []
    finally:
        c.close()
