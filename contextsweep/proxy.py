"""contextsweep proxy — the message-array manager that sits between an agent
CLI and a real LLM API.

An MCP server can only *offer* tools; it never touches the request a client
sends to the LLM API. This proxy closes that gap. Any CLI/IDE agent that can
point at an OpenAI-compatible endpoint (codex, opencode, gemini CLI, cursor,
aider, ...) or an Anthropic-compatible endpoint (claude code) sends its
traffic here; the proxy runs :meth:`ContextSweep.prepare` over the real
message array — curation collects provably-dead content (superseded or
duplicate tool results, stale low-utility items) on every request, archives
it to SQLite, replaces it with recallable pointer stubs, and forwards the
managed window upstream (the token budget is only an emergency backstop):

    agent CLI ──► contextsweep proxy ──► real LLM API
                 prepare/evict/archive     generic upstream or zai SDK

Backends:
  * ``generic``  — plain HTTP passthrough to ``CS_UPSTREAM`` (any OpenAI- or
    Anthropic-compatible API; auth header forwarded or overridden with
    ``CS_UPSTREAM_API_KEY``).
  * ``zai``      — spawns ``backends/zai_backend.mjs`` (node) which calls the
    real GLM API via z-ai-web-dev-sdk. OpenAI endpoint only.

Endpoints (any client protocol, any upstream protocol):
  * ``POST /v1/chat/completions``       OpenAI chat (opencode, cursor, aider...)
  * ``POST /v1/responses``              OpenAI Responses (codex, Agents SDK)
  * ``POST /v1/messages``               Anthropic (claude code) + count_tokens
  * ``POST /v1beta/models/{m}:generateContent[:streamGenerateContent]``
                                        Gemini (gemini CLI, antigravity) + countTokens
  * ``GET  /v1/models``                 model list (OpenAI + Gemini shapes)
  * ``GET  /health``                    version, backend, per-session stats

Unknown headers, extra query parameters, CORS preflights and version-prefixed
path variants are tolerated; the upstream wire protocol is picked with
``CS_UPSTREAM_PROTOCOL`` (openai | anthropic | gemini) so any of the four
client protocols can target any gateway, and ``CS_UPSTREAM_HEADERS`` injects
whatever custom headers a gateway needs.

Session routing: ``X-CS-Session`` header (or ``?session=``) > ``CS_SESSION``
env > ``"proxy"``. Every request also archives the newest user message and
the assistant reply (G5 dedup makes this idempotent), so the search corpus
covers content that was never evicted; ``CS_IDLE_FLUSH_SECS`` (default 900,
0 = off) additionally flushes a session's last messages after it goes quiet
(G2 end-of-session guarantee).

Run:  ``contextsweep-proxy --port 8787`` (env config, see PROXY.md).
"""
from __future__ import annotations

import argparse
import http.client
import json
import os
import re
import shutil
import subprocess
import threading
import time
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, Iterator, List, Optional, Tuple

from . import __version__
from .anthropic_bridge import (
    AnthropicStream,
    OpenAIStream,
    anth_to_merged,
    anthropic_to_openai,
    completion_to_anthropic,
    estimate_tokens,
    flatten_system,
    openai_to_anthropic,
    parse_sse_line,
)
from .archive import Archive
from .blocks import message_text
from .gemini_bridge import (
    GeminiStream,
    completion_to_gemini,
    flatten_system_instruction,
    gemini_to_merged,
    gemini_to_openai,
    openai_to_gemini,
)
from .manager import ContextSweep, STUB_MARK
from .responses_bridge import (
    ResponsesStream,
    completion_to_responses,
    responses_to_openai,
)
from .types import Policy

_BACKEND_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "backends")
_ZAI_HELPER = os.path.join(_BACKEND_DIR, "zai_backend.mjs")

_RECALL_NOTE = (
    "[contextsweep] older turns above may be replaced by "
    f"'{STUB_MARK} id=...' stubs. The full originals are archived; if MCP "
    "contextsweep tools are attached, use contextsweep_retrieve with the "
    "stub id, or contextsweep_search, to bring them back."
)

_VERSIONY = re.compile(r"^(?:/v\d+)(/chat/completions|/messages|/completions|/models)$")
_GEMINI_EP = re.compile(
    r"^/v[\w.]+/models/(?P<model>.+?):"
    r"(?P<method>generateContent|streamGenerateContent)$")
_GEMINI_MODEL_GET = re.compile(r"^/v[\w.]+/models/[^/:]+$")


# --------------------------------------------------------------- configuration
def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, "") or default)
    except ValueError:
        return default


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, "") or default)
    except ValueError:
        return default


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return default
    return raw.strip().lower() not in ("0", "false", "no", "off")


class ProxyConfig:
    """All knobs come from env vars unless overridden by CLI flags."""

    def __init__(self) -> None:
        self.host = os.environ.get("CS_HOST", "127.0.0.1")
        self.port = _env_int("CS_PORT", 8787)
        self.db_path = os.environ.get("CS_DB", "contextsweep.db")
        self.session = os.environ.get("CS_SESSION", "proxy")
        self.backend = os.environ.get("CS_UPSTREAM_BACKEND", "generic").lower()
        self.upstream = os.environ.get("CS_UPSTREAM", "").rstrip("/")
        self.upstream_api_key = os.environ.get("CS_UPSTREAM_API_KEY", "")
        self.request_timeout = _env_int("CS_REQUEST_TIMEOUT", 600)
        self.min_upstream_interval = _env_float("CS_MIN_UPSTREAM_INTERVAL", 0.0)
        self.aimd = _env_bool("CS_UPSTREAM_AIMD", False)
        self.max_upstream_interval = _env_float("CS_MAX_UPSTREAM_INTERVAL", 30.0)
        self.max_body_mb = _env_int("CS_MAX_BODY_MB", 64)
        self.recall_hint = _env_bool("CS_RECALL_HINT", True)
        self.idle_flush_secs = _env_int("CS_IDLE_FLUSH_SECS", 900)
        self.log_path = os.environ.get("CS_LOG", "")
        self.node_bin = os.environ.get("CS_NODE_BIN", "") or (shutil.which("node") or "node")
        # model rename table "clientname=upstreamname,..." for generic upstreams
        self.model_map: Dict[str, str] = {}
        for pair in os.environ.get("CS_MODEL_MAP", "").split(","):
            if "=" in pair:
                a, b = pair.split("=", 1)
                self.model_map[a.strip()] = b.strip()
        # model list served on GET /v1/models
        self.models = [m for m in os.environ.get("CS_MODELS", "glm-4-plus").split(",") if m]
        # upstream wire protocol for the generic backend: openai (default) |
        # anthropic | gemini — any client protocol can target any gateway
        self.upstream_protocol = os.environ.get("CS_UPSTREAM_PROTOCOL",
                                                "openai").lower()
        if self.upstream_protocol not in ("openai", "anthropic", "gemini"):
            raise SystemExit("CS_UPSTREAM_PROTOCOL must be openai, anthropic or gemini")
        # extra headers merged into every upstream request (JSON object) —
        # custom gateways that need e.g. CF-Access-* or vendor-specific keys
        try:
            self.upstream_headers = {str(k): str(v) for k, v in json.loads(
                os.environ.get("CS_UPSTREAM_HEADERS", "") or "{}").items()}
        except ValueError as e:
            raise SystemExit(f"CS_UPSTREAM_HEADERS must be a JSON object: {e}")
        # policy overrides (same names as Policy fields)
        self.policy_env = {
            "max_context_tokens": _env_int("CS_MAX_CONTEXT_TOKENS", Policy.max_context_tokens),
            "response_reserve_tokens": _env_int("CS_RESPONSE_RESERVE_TOKENS",
                                                Policy.response_reserve_tokens),
            "protect_recent_messages": _env_int("CS_PROTECT_RECENT_MESSAGES",
                                                Policy.protect_recent_messages),
            "must_keep_score": _env_float("CS_MUST_KEEP_SCORE", Policy.must_keep_score),
            "min_archive_tokens": _env_int("CS_MIN_ARCHIVE_TOKENS", Policy.min_archive_tokens),
            "protect_first_turn": _env_bool("CS_PROTECT_FIRST_TURN", Policy.protect_first_turn),
            "allow_cross_session_recall": _env_bool("CS_ALLOW_CROSS_SESSION_RECALL", True),
            # v0.5 curation (liveness, not budget)
            "curation_mode": os.environ.get("CS_CURATION", Policy.curation_mode),
            "supersede_keep_last": _env_int("CS_SUPERSEDE_KEEP_LAST",
                                            Policy.supersede_keep_last),
            "stale_sweep": _env_bool("CS_STALE_SWEEP", Policy.stale_sweep),
            "stale_after_messages": _env_int("CS_STALE_AFTER_MESSAGES",
                                             Policy.stale_after_messages),
            "stale_max_score": _env_float("CS_STALE_MAX_SCORE", Policy.stale_max_score),
            "stale_min_tokens": _env_int("CS_STALE_MIN_TOKENS", Policy.stale_min_tokens),
        }

    def policy(self) -> Policy:
        return Policy.from_dict(dict(self.policy_env))

    def upstream_path(self, client_path: str) -> str:
        """Join the client endpoint onto the upstream base.

        ``CS_UPSTREAM`` carries the version segment (https://api.openai.com/v1,
        https://api.z.ai/api/paas/v4, ...); a client ``/v1/chat/completions``
        maps to ``<base>/chat/completions`` so /v1 + /v1 never duplicates.
        A base URL without a path (https://api.anthropic.com) passes the
        client path through unchanged."""
        base = urllib.parse.urlparse(self.upstream).path.rstrip("/")
        if not base:
            return client_path
        m = _VERSIONY.match(client_path)
        if m:
            return base + m.group(1)
        cm = re.match(r"^(/v\d+[a-z]*)/", client_path)
        if cm and (base + "/").startswith(cm.group(1) + "/"):
            return base + client_path[len(cm.group(1)):]
        return base + client_path


# ------------------------------------------------------------------ sessions
class SessionHub:
    """Per-session ContextSweeps around one shared Archive.

    A coarse lock serializes prepare/flush/archive operations (Archive's
    sqlite3 connection is check_same_thread=False; the lock makes threaded
    request handling safe without per-thread connections). Upstream I/O and
    streaming happen outside the lock.
    """

    def __init__(self, cfg: ProxyConfig) -> None:
        self.cfg = cfg
        self.archive = Archive(cfg.db_path)
        self._keepers: Dict[str, ContextSweep] = {}
        self._last: Dict[str, Dict[str, Any]] = {}  # session -> originals for idle flush
        self._lock = threading.RLock()

    # -- keepers / passes ---------------------------------------------------
    def keeper(self, session: str) -> ContextSweep:
        with self._lock:
            if session not in self._keepers:
                self._keepers[session] = ContextSweep(
                    policy=self.cfg.policy(), archive=self.archive, session=session)
            return self._keepers[session]

    def prepare(self, session: str, system: Optional[str],
                messages: List[Dict[str, Any]]):
        with self._lock:
            return self.keeper(session).prepare(system=system, messages=messages)

    def ingest(self, session: str, msgs: List[Dict[str, Any]]) -> None:
        """Archive messages that might otherwise die with the window (G2).

        flush() stubs a deepcopy, so the caller's window is untouched; G5
        content dedup makes repeated calls idempotent. role-"system" messages
        are client boilerplate (codex/claude instructions), not conversation
        content — archiving them would only pollute the search corpus."""
        msgs = [m for m in msgs if m.get("role") != "system"]
        if not msgs:
            return
        with self._lock:
            self.keeper(session).flush(messages=msgs)

    def track(self, session: str, system: Optional[str],
              messages: List[Dict[str, Any]]) -> None:
        with self._lock:
            self._last[session] = {
                "ts": time.time(), "system": system, "messages": messages,
            }

    def idle_flush(self) -> None:
        """Background G2: archive leftovers of sessions gone quiet."""
        cutoff = self.cfg.idle_flush_secs
        while True:
            time.sleep(15)
            if cutoff <= 0:
                continue
            now = time.time()
            with self._lock:
                due = [s for s, v in self._last.items() if now - v["ts"] > cutoff]
            for s in due:
                with self._lock:
                    snap = self._last.pop(s, None)
                if snap:
                    self.ingest(s, snap["messages"])
                    self.archive.log_event(s, "idle_flush", detail="proxy G2 flush")

    def stats(self) -> Dict[str, Any]:
        with self._lock:
            sessions = sorted(self._keepers.keys())
        return {s: self.keeper(s).stats() for s in sessions}


# ------------------------------------------------------------------ backends
class ZaiBackend:
    """Spawns the node helper; yields SSE data lines from the real GLM API.

    An optional global throttle (``CS_MIN_UPSTREAM_INTERVAL`` seconds)
    serializes spawns so agentic clients that fire parallel requests (main
    model + small-fast model) cannot blow through the upstream quota. With
    AIMD enabled (``CS_UPSTREAM_AIMD=1``) the interval adapts like TCP
    congestion control: +1s each time upstream reports 429/rate-limit,
    halved (down to the configured minimum) on every clean response."""

    AIMD_RE = __import__("re").compile(r"429|too many|rate.?limit", __import__("re").I)

    def __init__(self, cfg: ProxyConfig) -> None:
        self.cfg = cfg
        self._lock = threading.Lock()
        self._last_spawn = 0.0
        self._interval = float(cfg.min_upstream_interval)

    def _gate(self) -> None:
        if self.cfg.min_upstream_interval <= 0:
            return
        with self._lock:  # held through the sleep: callers queue up
            wait = self._last_spawn + self._interval - time.time()
            if wait > 0:
                time.sleep(wait)
            self._last_spawn = time.time()

    def _on_signal(self, text: str) -> None:
        """AIMD: congestion signal -> back off; clean line -> ease off."""
        if not self.cfg.aimd:
            return
        if self.AIMD_RE.search(text):
            cap = self.cfg.max_upstream_interval
            with self._lock:
                self._interval = min(self._interval * 2 + 1, max(cap, 1))
        else:
            with self._lock:
                self._interval = max(float(self.cfg.min_upstream_interval),
                                     self._interval / 2)

    def complete(self, payload: Dict[str, Any]) -> Iterator[str]:
        self._gate()
        env = dict(os.environ)
        proc = subprocess.Popen(
            [self.cfg.node_bin, _ZAI_HELPER],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL, env=env,
        )
        watchdog = threading.Timer(self.cfg.request_timeout, proc.kill)
        watchdog.daemon = True
        watchdog.start()
        try:
            assert proc.stdin is not None and proc.stdout is not None
            proc.stdin.write(json.dumps({"payload": payload}).encode("utf-8"))
            proc.stdin.close()
            for raw in proc.stdout:
                line = raw.decode("utf-8", "replace").rstrip("\n")
                if line.strip():
                    self._on_signal(line)
                    yield line
            proc.wait(timeout=10)
        finally:
            watchdog.cancel()
            if proc.poll() is None:
                proc.kill()


class GenericUpstream:
    """Plain HTTP(S) passthrough to CS_UPSTREAM; auth forwarded/overridden."""

    def __init__(self, cfg: ProxyConfig) -> None:
        self.cfg = cfg

    def _conn(self) -> Tuple[http.client.HTTPConnection, str]:
        u = urllib.parse.urlparse(self.cfg.upstream)
        if not u.scheme:
            raise ValueError("CS_UPSTREAM must include a scheme, e.g. https://api.openai.com/v1")
        host = u.hostname
        if not host:
            raise ValueError("CS_UPSTREAM must include a hostname")
        if u.scheme == "https":
            # stdlib HTTPSConnection verifies certs by default on Python >=3.4.3
            # (we require >=3.10). nosemgrep: pre-3.4.3 advisory noise.
            conn: http.client.HTTPConnection = http.client.HTTPSConnection(  # nosemgrep: python.lang.security.audit.httpsconnection-detected.httpsconnection-detected
                host, u.port or 443, timeout=self.cfg.request_timeout)
        else:
            conn = http.client.HTTPConnection(
                host, u.port or 80, timeout=self.cfg.request_timeout)
        return conn, host

    def request(self, method: str, path: str, body: bytes, headers: Dict[str, str],
                stream: bool) -> Tuple[int, Dict[str, str], Any]:
        conn, host = self._conn()
        path = self.cfg.upstream_path(path)
        conn.request(method, path, body=body, headers=headers)
        resp = conn.getresponse()
        status = resp.status
        rh = {k.lower(): v for k, v in resp.getheaders()}
        if stream and "text/event-stream" in rh.get("content-type", ""):
            def _iter() -> Iterator[bytes]:
                try:
                    while True:
                        chunk = resp.read1(65536) if hasattr(resp, "read1") else resp.read(65536)
                        if not chunk:
                            break
                        yield chunk
                finally:
                    conn.close()
            return status, rh, _iter()
        data = resp.read()
        conn.close()
        return status, rh, data


def _auth_headers(cfg: ProxyConfig, incoming: Dict[str, str],
                  protocol: str) -> Dict[str, str]:
    """Forward the client's auth unless CS_UPSTREAM_API_KEY overrides it;
    CS_UPSTREAM_HEADERS always wins (explicit gateway config)."""
    hdrs = {"Content-Type": "application/json", "Accept": "text/event-stream"}
    if cfg.upstream_api_key:
        if protocol == "anthropic":
            hdrs["x-api-key"] = cfg.upstream_api_key
            hdrs["anthropic-version"] = incoming.get("anthropic-version", "2023-06-01")
        elif protocol == "gemini":
            hdrs["x-goog-api-key"] = cfg.upstream_api_key
        else:
            hdrs["Authorization"] = f"Bearer {cfg.upstream_api_key}"
    else:
        for k, v in incoming.items():
            if k in ("authorization", "x-api-key", "anthropic-version",
                     "x-goog-api-key"):
                hdrs[k] = v
        qkey = incoming.get("x-cs-query-key")
        if qkey and "x-goog-api-key" not in hdrs:
            hdrs["x-goog-api-key"] = qkey
    hdrs.update(cfg.upstream_headers)
    return hdrs


# --------------------------------------------------------------- SSE helpers
def _evict_summary(report) -> str:
    """Managed-header summary with the reason breakdown:
    ``3ev sup=2 stale=1 950->210tok``."""
    counts: Dict[str, int] = {}
    for r in report.evicted:
        counts[r.reason] = counts.get(r.reason, 0) + 1
    detail = " ".join(f"{k}={v}" for k, v in sorted(counts.items()))
    out = f"{len(report.evicted)}ev"
    if detail:
        out += f" {detail}"
    return f"{out} {report.tokens_before}->{report.tokens_after}tok"


def _sse_payload(line: str) -> Optional[Any]:
    """Parse one SSE line; returns None for comments/blanks, '[DONE]' sentinel
    stays a string."""
    line = line.strip()
    if not line.startswith("data:"):
        return None
    body = line[5:].strip()
    if body == "[DONE]":
        return "[DONE]"
    try:
        return json.loads(body)
    except ValueError:
        return None


class CompletionAccumulator:
    """Folds SSE deltas (OpenAI, Anthropic or Gemini shapes) into the
    assistant message to archive — content, tool calls and usage."""

    def __init__(self) -> None:
        self.content: List[str] = []
        self.usage: Optional[Dict[str, Any]] = None
        self.model: Optional[str] = None
        self.saw_done = False
        self.finish_reason: Optional[str] = None
        self._calls: Dict[int, Dict[str, str]] = {}
        self._anth_blocks: Dict[int, Dict[str, str]] = {}

    def _call_slot(self, i: int) -> Dict[str, str]:
        return self._calls.setdefault(i, {"id": "", "name": "", "args": ""})

    def feed_line(self, line: str) -> None:
        obj = _sse_payload(line)
        if obj is None or obj == "[DONE]":
            if obj == "[DONE]":
                self.saw_done = True
            return
        if not isinstance(obj, dict):
            return
        self.model = obj.get("model", self.model)
        if obj.get("usage"):
            self.usage = obj["usage"]
        # Anthropic SSE shapes (generic claude-code passthrough)
        if obj.get("type") == "content_block_start":
            b = obj.get("content_block") or {}
            if b.get("type") == "tool_use":
                i = obj.get("index", 0)
                self._anth_blocks[i] = {"id": b.get("id") or f"call_{i}",
                                        "name": b.get("name", ""), "args": ""}
            return
        if obj.get("type") == "content_block_delta":
            d = obj.get("delta") or {}
            if d.get("type") == "text_delta" and d.get("text"):
                self.content.append(d["text"])
            elif d.get("type") == "input_json_delta":
                i = obj.get("index", 0)
                self._anth_blocks.setdefault(
                    i, {"id": f"call_{i}", "name": "", "args": ""})
                self._anth_blocks[i]["args"] += d.get("partial_json", "")
            return
        if obj.get("type") == "message_delta":
            d = obj.get("delta") or {}
            if d.get("stop_reason"):
                self.finish_reason = {"tool_use": "tool_calls",
                                      "max_tokens": "length"}.get(
                    d["stop_reason"], "stop")
            return
        # Gemini SSE shapes (alt=sse upstream)
        if obj.get("candidates"):
            cand = (obj.get("candidates") or [{}])[0]
            if cand.get("finishReason"):
                self.finish_reason = {"STOP": "stop", "MAX_TOKENS": "length",
                                      "SAFETY": "content_filter"}.get(
                    cand["finishReason"], "stop")
            for p in ((cand.get("content") or {}).get("parts") or []):
                if p.get("text"):
                    self.content.append(p["text"])
                elif p.get("functionCall"):
                    i = len(self._calls)
                    slot = self._call_slot(i)
                    slot["id"] = f"call_{i}"
                    slot["name"] = p["functionCall"].get("name", "")
                    slot["args"] = json.dumps(p["functionCall"].get("args")
                                              or {}, default=str)
            um = obj.get("usageMetadata")
            if um:
                self.usage = {"prompt_tokens": um.get("promptTokenCount") or 0,
                              "completion_tokens":
                              um.get("candidatesTokenCount") or 0,
                              "total_tokens": um.get("totalTokenCount") or 0}
            return
        # OpenAI chat shapes
        ch = (obj.get("choices") or [{}])[0]
        if ch.get("finish_reason"):
            self.finish_reason = ch["finish_reason"]
        delta = ch.get("delta") or ch.get("message") or {}
        if delta.get("content"):
            self.content.append(delta["content"])
        for tc in delta.get("tool_calls") or []:
            i = tc.get("index", 0)
            slot = self._call_slot(i)
            if tc.get("id"):
                slot["id"] = tc["id"]
            fn = tc.get("function") or {}
            if fn.get("name"):
                slot["name"] = fn["name"]
            if fn.get("arguments"):
                slot["args"] += fn["arguments"]

    @property
    def text(self) -> str:
        return "".join(self.content)

    def tool_calls(self) -> List[Dict[str, Any]]:
        calls = [self._calls[i] for i in sorted(self._calls)]
        anth = [self._anth_blocks[i] for i in sorted(self._anth_blocks)]
        out: List[Dict[str, Any]] = []
        for c in calls + anth:
            out.append({"id": c.get("id") or f"call_{len(out)}",
                        "type": "function",
                        "function": {"name": c.get("name") or "unknown",
                                     "arguments": c.get("args") or "{}"}})
        return out

    def merged(self) -> Dict[str, Any]:
        """Everything accumulated so far as one merged chat completion."""
        calls = self.tool_calls()
        return {"id": "cs-acc", "object": "chat.completion",
                "model": self.model or "unknown",
                "choices": [{"index": 0, "finish_reason":
                             self.finish_reason or "stop",
                             "message": {"role": "assistant",
                                         "content": self.text or None,
                                         "tool_calls": calls or None}}],
                "usage": self.usage or {}}


# ------------------------------------------------------------------- server
class CkProxy:
    def __init__(self, cfg: ProxyConfig) -> None:
        self.cfg = cfg
        self.hub = SessionHub(cfg)
        self.zai = ZaiBackend(cfg) if cfg.backend == "zai" else None
        self.generic = GenericUpstream(cfg)
        self._log_lock = threading.Lock()
        self.started = time.time()

    # -- logging ------------------------------------------------------------
    def log(self, **fields: Any) -> None:
        rec = {"ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), **fields}
        line = json.dumps(rec, default=str)
        with self._log_lock:
            if self.cfg.log_path:
                try:
                    with open(self.cfg.log_path, "a", encoding="utf-8") as fh:
                        fh.write(line + "\n")
                except OSError:
                    pass
            print(line, file=sys_err, flush=True)

    def health(self) -> Dict[str, Any]:
        return {
            "service": "contextsweep-proxy",
            "version": __version__,
            "backend": self.cfg.backend,
            "upstream": self.cfg.upstream or "(zai sdk)",
            "db": self.cfg.db_path,
            "uptime_secs": round(time.time() - self.started, 1),
            "sessions": self.hub.stats(),
        }

    # -- OpenAI protocol ----------------------------------------------------
    def handle_openai(self, body: Dict[str, Any], incoming: Dict[str, str],
                      want_stream: bool) -> Tuple[int, Dict[str, Any], Any]:
        """Returns (status, headers, payload-iterator-or-bytes)."""
        session = self.session_of(incoming)
        t0 = time.time()
        msgs = body.get("messages") or []
        # leading system messages are extracted, never evicted, re-attached
        lead = 0
        for m in msgs:
            if m.get("role") == "system":
                lead += 1
            else:
                break
        system_msgs, rest = msgs[:lead], msgs[lead:]
        system_text = "\n\n".join(
            t for t in (message_text(m) for m in system_msgs) if t.strip()) or None

        mc = self.hub.prepare(session, system_text, rest)
        report = mc.report
        if self.cfg.recall_hint and report.evicted:
            system_text = (system_text + "\n\n" if system_text else "") + _RECALL_NOTE
            if system_msgs:
                system_msgs[-1] = dict(system_msgs[-1])
                system_msgs[-1]["content"] = system_text
            else:
                system_msgs = [{"role": "system", "content": system_text}]

        payload = {k: v for k, v in body.items() if k != "messages"}
        if payload.get("model") in self.cfg.model_map:
            payload["model"] = self.cfg.model_map[payload["model"]]
        payload["messages"] = system_msgs + mc.messages
        payload["stream"] = want_stream

        # G2-friendly ingest: the newest real user message (the task) and,
        # after the response, the assistant reply — both dedup-protected
        newest_user = next(
            (m for m in reversed(rest)
             if m.get("role") == "user" and message_text(m).strip()
             and STUB_MARK not in message_text(m)), None)
        if newest_user is not None:
            self.hub.ingest(session, [newest_user])

        acc = CompletionAccumulator()
        evict_summary = _evict_summary(report)

        def finish(extra: Dict[str, Any]) -> None:
            if acc.text.strip():
                self.hub.ingest(session, [{"role": "assistant", "content": acc.text}])
            self.hub.track(session, system_text, msgs)
            self.log(dir="req", session=session, endpoint="/v1/chat/completions",
                     model=payload.get("model"), msgs_in=len(msgs),
                     managed=evict_summary, upstream_ms=round((time.time() - t0) * 1000),
                     **extra)

        try:
            if self.cfg.backend == "zai":
                return self._zai_request(session, payload, want_stream, acc, finish,
                                         evict_summary)
            if self.cfg.upstream_protocol == "anthropic":
                anth: Dict[str, Any] = {
                    "model": payload.get("model"),
                    "max_tokens": body.get("max_tokens") or 4096,
                    "messages": openai_to_anthropic(mc.messages,
                                                    system_text or "")}
                if system_text:
                    anth["system"] = system_text
                tools, tc = self._anthropic_tools(body.get("tools") or [],
                                                  body.get("tool_choice"))
                if tools:
                    anth["tools"] = tools
                if tc:
                    anth["tool_choice"] = tc
                if body.get("stop"):
                    anth["stop_sequences"] = body["stop"]
                for k in ("temperature", "top_p"):
                    if body.get(k) is not None:
                        anth[k] = body[k]
                return self._anth_upstream_reply(
                    session, anth, incoming, want_stream, acc, finish,
                    evict_summary, client="openai",
                    input_est=mc.report.tokens_after
                    + estimate_tokens(system_text or ""))
            if self.cfg.upstream_protocol == "gemini":
                gem = openai_to_gemini(mc.messages, system_text or "")
                gem["model"] = payload.get("model")
                gen: Dict[str, Any] = {}
                if body.get("max_tokens"):
                    gen["maxOutputTokens"] = body["max_tokens"]
                if body.get("temperature") is not None:
                    gen["temperature"] = body["temperature"]
                if body.get("top_p") is not None:
                    gen["topP"] = body["top_p"]
                if body.get("stop"):
                    gen["stopSequences"] = body["stop"]
                if gen:
                    gem["generationConfig"] = gen
                tools, tc = self._gemini_tools(body.get("tools") or [],
                                               body.get("tool_choice"))
                if tools:
                    gem["tools"] = tools
                if tc:
                    gem["toolConfig"] = tc
                path = (f"/v1beta/models/{payload.get('model')}"
                        f":streamGenerateContent?alt=sse" if want_stream else
                        f"/v1beta/models/{payload.get('model')}:generateContent")
                return self._gemini_upstream_reply(
                    session, gem, incoming, path, want_stream, acc, finish,
                    evict_summary, client="openai", input_est=0)
            return self._generic_request(session, payload, want_stream, acc, finish,
                                         incoming, protocol="openai", t0=t0,
                                         evict_summary=evict_summary, msgs=msgs)
        except (BrokenPipeError, ConnectionResetError):
            raise
        except Exception as e:  # never leak a traceback as an HTTP error body
            self.log(dir="error", session=session, endpoint="/v1/chat/completions",
                     error=str(e))
            return 502, {"Content-Type": "application/json"}, json.dumps(
                {"error": {"message": f"contextsweep proxy upstream failure: {e}",
                           "type": "cs_proxy_error"}}).encode()

    def _zai_request(self, session: str, payload: Dict[str, Any], want_stream: bool,
                     acc: CompletionAccumulator, finish, evict_summary: str
                     ) -> Tuple[int, Dict[str, Any], Any]:
        assert self.zai is not None
        lines = self.zai.complete(payload)  # may raise -> handled by caller
        first = next(lines, None)
        err = _sse_payload(first) if first else None
        if isinstance(err, dict) and err.get("error"):
            finish({"upstream": "zai", "error": err["error"].get("message")})
            return 502, {"Content-Type": "application/json"}, json.dumps(err).encode()
        if not want_stream:
            all_lines = ([first] if first else []) + list(lines)
            events = [o for o in (_sse_payload(l) for l in all_lines)
                      if o is not None and o != "[DONE]"]
            merged = self._merge_zai(events)
            acc.model = merged.get("model")
            acc.usage = merged.get("usage")
            content = (merged.get("choices") or [{}])[0].get("message", {}).get("content")
            if content:
                acc.content.append(content)
            finish({"upstream": "zai", "stream": False})
            hdrs = {"Content-Type": "application/json",
                    "X-Contextsweep-Managed": evict_summary,
                    "X-Contextsweep-Session": session}
            return 200, hdrs, json.dumps(merged).encode()
        # streaming: forward each SSE line as a chunked body
        def _gen() -> Iterator[bytes]:
            try:
                if first:
                    acc.feed_line(first)
                    yield _chunk((first + "\n\n").encode())
                for line in lines:
                    acc.feed_line(line)
                    yield _chunk((line + "\n\n").encode())
                yield _chunk(b"data: [DONE]\n\n")
                # Call finish BEFORE final empty chunk so ingestion completes
                # before client sees end-of-stream (avoids race in tests)
                finish({"upstream": "zai", "stream": True,
                        "done": acc.saw_done, "reply_chars": len(acc.text)})
                yield _chunk(b"")
            except Exception:
                # Ensure finish is called even on error
                finish({"upstream": "zai", "stream": True,
                        "done": acc.saw_done, "reply_chars": len(acc.text), "error": True})
                raise
        hdrs = {"Content-Type": "text/event-stream", "Cache-Control": "no-cache",
                "X-Contextsweep-Managed": evict_summary,
                "X-Contextsweep-Session": session}
        return 200, hdrs, _gen()

    @staticmethod
    def _merge_zai(events: List[Any]) -> Dict[str, Any]:
        """Merge already-parsed SSE events from the helper into one completion."""
        content_parts: List[str] = []
        model, usage, finish_reason, cid = None, None, None, None
        calls: Dict[int, Dict[str, Any]] = {}
        for obj in events:
            if not isinstance(obj, dict) or obj.get("error"):
                continue
            cid = obj.get("id", cid)
            model = obj.get("model", model)
            usage = obj.get("usage") or usage
            for ch in obj.get("choices") or []:
                if ch.get("finish_reason"):
                    finish_reason = ch["finish_reason"]
                d = ch.get("delta") or ch.get("message") or {}
                if d.get("content"):
                    content_parts.append(d["content"])
                for tc in d.get("tool_calls") or []:
                    i = tc.get("index", 0)
                    slot = calls.setdefault(
                        i, {"id": tc.get("id"), "type": "function",
                            "function": {"name": "", "arguments": ""}})
                    if tc.get("id"):
                        slot["id"] = tc["id"]
                    fn = tc.get("function") or {}
                    if fn.get("name"):
                        slot["function"]["name"] = fn["name"]
                    if fn.get("arguments"):
                        slot["function"]["arguments"] += fn["arguments"]
        message: Dict[str, Any] = {"role": "assistant",
                                   "content": "".join(content_parts) or None}
        if calls:
            message["tool_calls"] = [calls[i] for i in sorted(calls)]
        return {"id": cid or "cs-zai", "object": "chat.completion",
                "model": model or "glm",
                "choices": [{"index": 0, "message": message,
                             "finish_reason": finish_reason or "stop"}],
                "usage": usage}

    def _generic_request(self, session: str, payload: Dict[str, Any],
                         want_stream: bool, acc: CompletionAccumulator, finish,
                         incoming: Dict[str, str], protocol: str, t0: float,
                         evict_summary: str, msgs: List[Dict[str, Any]]
                         ) -> Tuple[int, Dict[str, Any], Any]:
        body = json.dumps(payload).encode("utf-8")
        hdrs = _auth_headers(self.cfg, incoming, protocol)
        status, rh, data = self.generic.request(
            "POST", "/v1/chat/completions" if protocol == "openai" else "/v1/messages",
            body, hdrs, stream=want_stream)
        if want_stream and not isinstance(data, bytes):
            def _gen() -> Iterator[bytes]:
                try:
                    buf = b""
                    for chunk in data:
                        buf += chunk
                        *lines, buf = buf.split(b"\n")
                        for ln in lines:
                            if ln.strip():
                                acc.feed_line(ln.decode("utf-8", "replace"))
                            yield _chunk(ln + b"\n")  # keep SSE blank separators
                    if buf.strip():
                        acc.feed_line(buf.decode("utf-8", "replace"))
                    if buf:
                        yield _chunk(buf)
                    # Call finish BEFORE final empty chunk so ingestion completes
                    # before client sees end-of-stream (avoids race in tests)
                    finish({"upstream": self.cfg.upstream, "status": status,
                            "done": acc.saw_done, "reply_chars": len(acc.text)})
                    yield _chunk(b"")
                except Exception:
                    # Ensure finish is called even on error
                    finish({"upstream": self.cfg.upstream, "status": status,
                            "done": acc.saw_done, "reply_chars": len(acc.text), "error": True})
                    raise
            out_h = {"Content-Type": rh.get("content-type", "text/event-stream"),
                     "Cache-Control": "no-cache",
                     "X-Contextsweep-Managed": evict_summary,
                     "X-Contextsweep-Session": session}
            return status, out_h, _gen()
        if status >= 400:
            finish({"upstream": self.cfg.upstream, "status": status})
            return status, {"Content-Type": rh.get("content-type",
                                                    "application/json")}, data
        if want_stream:  # upstream refused to stream; buffer was JSON
            pass
        try:
            obj = json.loads(data)
            msg0 = (obj.get("choices") or [{}])[0].get("message") or {}
            if msg0.get("content"):
                acc.content.append(msg0["content"])
            acc.usage = obj.get("usage")
            finish({"upstream": self.cfg.upstream, "status": status})
        except ValueError:
            finish({"upstream": self.cfg.upstream, "status": status})
        out_h = {"Content-Type": rh.get("content-type", "application/json"),
                 "X-Contextsweep-Managed": evict_summary,
                 "X-Contextsweep-Session": session}
        return status, out_h, data

    # -- Anthropic protocol -------------------------------------------------
    def handle_anthropic(self, body: Dict[str, Any], incoming: Dict[str, str],
                         want_stream: bool) -> Tuple[int, Dict[str, Any], Any]:
        session = self.session_of(incoming)
        t0 = time.time()
        system = flatten_system(body.get("system"))
        msgs = body.get("messages") or []
        mc = self.hub.prepare(session, system or None, msgs)
        if self.cfg.recall_hint and mc.report.evicted:
            system = (system + "\n\n" if system else "") + _RECALL_NOTE
        newest_user = next(
            (m for m in reversed(msgs)
             if m.get("role") == "user" and message_text(m).strip()
             and STUB_MARK not in message_text(m)), None)
        if newest_user is not None:
            self.hub.ingest(session, [newest_user])
        evict_summary = _evict_summary(mc.report)
        if self.cfg.backend == "zai":
            return self._zai_anthropic(session, body, system, mc, msgs,
                                       want_stream, t0, evict_summary)
        payload = {k: v for k, v in body.items() if k != "messages"}
        payload["system"] = system or ""
        payload["messages"] = mc.messages
        acc = CompletionAccumulator()

        def finish(extra: Dict[str, Any]) -> None:
            if acc.text.strip():
                self.hub.ingest(session, [{"role": "assistant", "content": acc.text}])
            self.hub.track(session, system, msgs)
            self.log(dir="req", session=session, endpoint="/v1/messages",
                     model=payload.get("model"), msgs_in=len(msgs),
                     managed=evict_summary, upstream_ms=round((time.time() - t0) * 1000),
                     **extra)

        try:
            if self.cfg.upstream_protocol == "openai":
                # anthropic client -> openai upstream (zai or generic gateway)
                input_est = (mc.report.tokens_after
                             + estimate_tokens(system or ""))
                opayload = anthropic_to_openai(body, system or "", mc.messages)
                if opayload.get("model") in self.cfg.model_map:
                    opayload["model"] = self.cfg.model_map[opayload["model"]]
                opayload["stream"] = True if self.cfg.backend == "zai" else want_stream
                return self._openai_lines_reply(session, opayload, incoming,
                                                want_stream, acc, finish,
                                                evict_summary, "/v1/messages",
                                                client="anthropic",
                                                input_est=input_est)
            if self.cfg.upstream_protocol == "gemini":
                mapped = body.get("model") or "claude"
                if mapped in self.cfg.model_map:
                    mapped = self.cfg.model_map[mapped]
                gem = openai_to_gemini(mc.messages, system or "")
                gem["model"] = mapped
                gem["generationConfig"] = {
                    "maxOutputTokens": body.get("max_tokens") or 4096,
                    **({"temperature": body["temperature"]}
                       if body.get("temperature") is not None else {}),
                    **({"topP": body["top_p"]}
                       if body.get("top_p") is not None else {}),
                    **({"stopSequences": body["stop_sequences"]}
                       if body.get("stop_sequences") else {})}
                openai_tools = [
                    {"type": "function", "function": {
                        "name": t["name"],
                        "description": t.get("description") or "",
                        "parameters": t.get("input_schema")
                        or {"type": "object"}}}
                    for t in (body.get("tools") or [])
                    if isinstance(t, dict) and t.get("name")]
                anth_tc = body.get("tool_choice")
                openai_tc: Any = None
                if isinstance(anth_tc, dict):
                    if anth_tc.get("type") == "tool" and anth_tc.get("name"):
                        openai_tc = {"type": "function",
                                     "function": {"name": anth_tc["name"]}}
                    elif anth_tc.get("type") == "any":
                        openai_tc = "required"
                    elif anth_tc.get("type") == "auto":
                        openai_tc = "auto"
                tools, tc = self._gemini_tools(openai_tools, openai_tc)
                if tools:
                    gem["tools"] = tools
                if tc:
                    gem["toolConfig"] = tc
                path = (f"/v1beta/models/{mapped}"
                        f":streamGenerateContent?alt=sse" if want_stream else
                        f"/v1beta/models/{mapped}:generateContent")
                return self._gemini_upstream_reply(
                    session, gem, incoming, path, want_stream, acc, finish,
                    evict_summary, client="anthropic",
                    input_est=mc.report.tokens_after
                    + estimate_tokens(system or ""))
            return self._generic_request(session, payload, want_stream, acc, finish,
                                         incoming, protocol="anthropic", t0=t0,
                                         evict_summary=evict_summary, msgs=msgs)
        except (BrokenPipeError, ConnectionResetError):
            raise
        except Exception as e:
            self.log(dir="error", session=session, endpoint="/v1/messages", error=str(e))
            return 502, {"Content-Type": "application/json"}, json.dumps(
                {"type": "error",
                 "error": {"type": "cs_proxy_error",
                           "message": f"contextsweep proxy upstream failure: {e}"}
                 }).encode()

    def _zai_anthropic(self, session: str, body: Dict[str, Any], system: str,
                       mc: Any, msgs: List[Dict[str, Any]], want_stream: bool,
                       t0: float, evict_summary: str
                       ) -> Tuple[int, Dict[str, Any], Any]:
        """Anthropic protocol over the zai backend: translate to OpenAI, run
        the node helper (curation already applied to mc.messages), translate
        the reply back — SSE event stream or a full message object."""
        input_est = (mc.report.tokens_after
                     + estimate_tokens(system or ""))
        payload = anthropic_to_openai(body, system or "", mc.messages)
        if payload.get("model") in self.cfg.model_map:
            payload["model"] = self.cfg.model_map[payload["model"]]
        payload["stream"] = True  # helper always streams; we merge if needed

        def finish(extra: Dict[str, Any],
                   blocks: Optional[List[Dict[str, Any]]] = None) -> None:
            if blocks:
                self.hub.ingest(session, [{"role": "assistant", "content": blocks}])
            self.hub.track(session, system, msgs)
            self.log(dir="req", session=session, endpoint="/v1/messages",
                     model=payload.get("model"), msgs_in=len(msgs),
                     managed=evict_summary,
                     upstream_ms=round((time.time() - t0) * 1000), **extra)

        def _err(status: int, etype: str, message: str) -> Tuple[int, Dict[str, Any], Any]:
            return status, {"Content-Type": "application/json"}, json.dumps({
                "type": "error",
                "error": {"type": etype, "message": str(message)[:500]}}).encode()

        try:
            assert self.zai is not None
            lines = self.zai.complete(payload)
        except Exception as e:
            self.log(dir="error", session=session, endpoint="/v1/messages",
                     error=str(e))
            return _err(502, "api_error",
                        f"contextsweep proxy upstream failure: {e}")
        first = next(lines, None)
        err = parse_sse_line(first) if first else None
        if isinstance(err, dict) and err.get("error"):
            finish({"upstream": "zai",
                    "error": str((err["error"] or {}).get("message"))[:200]})
            return _err(502, "api_error",
                        (err["error"] or {}).get("message", "upstream error"))

        if not want_stream:
            events = [o for o in (parse_sse_line(l) for l in
                                  ([first] if first else []) + list(lines))
                      if o is not None and o != "[DONE]"]
            merged = self._merge_zai(events)
            msg_obj = completion_to_anthropic(merged, input_est)
            finish({"upstream": "zai", "stream": False},
                   msg_obj.get("content") or None)
            hdrs = {"Content-Type": "application/json",
                    "X-Contextsweep-Managed": evict_summary,
                    "X-Contextsweep-Session": session}
            return 200, hdrs, json.dumps(msg_obj).encode()

        stream = AnthropicStream(model=payload.get("model") or "glm",
                                 input_tokens=input_est)

        def _gen() -> Iterator[bytes]:
            aborted = False
            try:
                for ev in stream.start():
                    yield _chunk(ev.encode("utf-8"))
                for line in ([first] if first else []) + list(lines):
                    for ev in stream.feed_line(line):
                        yield _chunk(ev.encode("utf-8"))
                    if stream.saw_error:
                        aborted = True
                        break
                if not aborted:
                    for ev in stream.finish():
                        yield _chunk(ev.encode("utf-8"))
                # Call finish BEFORE final empty chunk so ingestion completes
                # before client sees end-of-stream (avoids race in tests)
                finish({"upstream": "zai", "stream": True, "aborted": aborted,
                        "reply_chars": len(stream.text),
                        "blocks": len(stream.final_blocks())},
                       stream.final_blocks())
                yield _chunk(b"")
            except Exception:
                finish({"upstream": "zai", "stream": True, "aborted": aborted,
                        "reply_chars": len(stream.text),
                        "blocks": len(stream.final_blocks()), "error": True},
                       stream.final_blocks())
                raise

        hdrs = {"Content-Type": "text/event-stream", "Cache-Control": "no-cache",
                "X-Contextsweep-Managed": evict_summary,
                "X-Contextsweep-Session": session}
        return 200, hdrs, _gen()

    # -- protocol-agnostic helpers -----------------------------------------
    def _upstream_kind(self) -> str:
        """Which wire protocol the configured upstream speaks."""
        return "openai" if self.cfg.backend == "zai" else self.cfg.upstream_protocol

    @staticmethod
    def _gemini_error(status: int, message: str) -> Tuple[int, Dict[str, Any], Any]:
        return status, {"Content-Type": "application/json"}, json.dumps(
            {"error": {"code": status, "message": str(message)[:500],
                       "status": "INTERNAL"}}).encode()

    @staticmethod
    def _anthropic_error(status: int, message: str) -> Tuple[int, Dict[str, Any], Any]:
        return status, {"Content-Type": "application/json"}, json.dumps(
            {"type": "error",
             "error": {"type": "api_error", "message": str(message)[:500]}}).encode()

    @staticmethod
    def _responses_error(status: int, message: str) -> Tuple[int, Dict[str, Any], Any]:
        return status, {"Content-Type": "application/json"}, json.dumps(
            {"error": {"message": str(message)[:500], "type": "cs_proxy_error",
                       "code": "server_error"}}).encode()

    @staticmethod
    def _acc_absorb(acc: CompletionAccumulator, merged: Dict[str, Any]) -> None:
        """Fold one merged completion into the accumulator (archive path)."""
        acc.model = merged.get("model") or acc.model
        if merged.get("usage"):
            acc.usage = merged["usage"]
        m0 = (merged.get("choices") or [{}])[0].get("message") or {}
        if m0.get("content"):
            acc.content.append(m0["content"])
        if acc.finish_reason is None:
            acc.finish_reason = (merged.get("choices") or [{}])[0].get(
                "finish_reason") or "stop"
        for tc in m0.get("tool_calls") or []:
            i = len(acc._calls)
            slot = acc._call_slot(i)
            slot["id"] = tc.get("id") or f"call_{i}"
            slot["name"] = (tc.get("function") or {}).get("name", "")
            slot["args"] = (tc.get("function") or {}).get("arguments", "")

    @staticmethod
    def _anthropic_tools(openai_tools: List[Dict[str, Any]],
                         tool_choice: Any) -> Tuple[Any, Any]:
        """Nested OpenAI tools -> Anthropic ``tools`` / ``tool_choice``."""
        tools = [{"name": t["function"]["name"],
                  "description": t["function"].get("description") or "",
                  "input_schema": t["function"].get("parameters")
                  or {"type": "object"}} for t in openai_tools]
        tc: Any = None
        if isinstance(tool_choice, dict) and tool_choice.get("type") == "function":
            tc = {"type": "tool", "name": tool_choice["function"]["name"]}
        elif tool_choice == "required":
            tc = {"type": "any"}
        elif tool_choice == "auto":
            tc = {"type": "auto"}
        return (tools or None), tc

    @staticmethod
    def _gemini_tools(openai_tools: List[Dict[str, Any]],
                      tool_choice: Any) -> Tuple[Any, Any]:
        """Nested OpenAI tools -> functionDeclarations / toolConfig."""
        decls = [{"name": t["function"]["name"],
                  "description": t["function"].get("description") or "",
                  "parameters": t["function"].get("parameters")
                  or {"type": "object"}} for t in openai_tools]
        tools = [{"functionDeclarations": decls}] if decls else None
        tc = None
        if isinstance(tool_choice, dict) and tool_choice.get("type") == "function":
            tc = {"functionCallingConfig": {"mode": "ANY",
                                            "allowedFunctionNames":
                                                [tool_choice["function"]["name"]]}}
        elif tool_choice in ("required", "auto", "none"):
            tc = {"functionCallingConfig": {"mode": {"required": "ANY",
                                                     "auto": "AUTO",
                                                     "none": "NONE"}[tool_choice]}}
        return tools, tc

    # -- shared reply paths -------------------------------------------------
    def _openai_lines_reply(self, session: str, payload: Dict[str, Any],
                            incoming: Dict[str, str], want_stream: bool,
                            acc: CompletionAccumulator, finish,
                            evict_summary: str, endpoint: str, client: str,
                            input_est: int) -> Tuple[int, Dict[str, Any], Any]:
        """OpenAI-shaped payload through zai or a generic OpenAI upstream;
        reply in the client's protocol (``gemini`` or ``responses``) with
        true token streaming (burst only if the upstream refused to stream)."""
        err = (self._gemini_error if client == "gemini"
               else self._responses_error if client == "responses"
               else self._anthropic_error)
        try:
            if self.cfg.backend == "zai":
                assert self.zai is not None
                src: Tuple[str, Any] = ("lines", self.zai.complete(payload))
            else:
                hdrs = _auth_headers(self.cfg, incoming, "openai")
                status, rh, data = self.generic.request(
                    "POST", "/v1/chat/completions",
                    json.dumps(payload).encode("utf-8"), hdrs,
                    stream=want_stream)
                if status >= 400:
                    finish({"upstream": self.cfg.upstream, "status": status})
                    return status, {"Content-Type": rh.get(
                        "content-type", "application/json")}, data
                if isinstance(data, bytes):
                    src = ("json", data)
                else:
                    def _lines() -> Iterator[str]:
                        buf = b""
                        for chunk in data:
                            buf += chunk
                            *ls, buf = buf.split(b"\n")
                            for ln in ls:
                                if ln.strip():
                                    yield ln.decode("utf-8", "replace")
                        if buf.strip():
                            yield buf.decode("utf-8", "replace")
                    src = ("lines", _lines())
        except (BrokenPipeError, ConnectionResetError):
            raise
        except Exception as e:
            self.log(dir="error", session=session, endpoint=endpoint, error=str(e))
            return err(502, f"contextsweep proxy upstream failure: {e}")

        model = payload.get("model") or "model"
        convert: Any
        if client == "gemini":
            emitter: Any = GeminiStream(model)
            convert = completion_to_gemini
        elif client == "responses":
            emitter = ResponsesStream(model, input_est)
            convert = lambda m: completion_to_responses(m, input_est)  # noqa: E731
        else:
            emitter = AnthropicStream(model, input_est)
            convert = lambda m: completion_to_anthropic(m, input_est)  # noqa: E731

        def _done_hdrs() -> Dict[str, str]:
            return {"Content-Type": "application/json",
                    "X-Contextsweep-Managed": evict_summary,
                    "X-Contextsweep-Session": session}

        try:
            kind, data0 = src
            if kind == "json":
                merged = data0 if isinstance(data0, dict) else json.loads(data0)
                self._acc_absorb(acc, merged)
                finish({"upstream": self.cfg.upstream or "zai", "stream": False})
                return 200, _done_hdrs(), json.dumps(convert(merged)).encode()
            lines = data0
            first = next(lines, None)
            err_obj = _sse_payload(first) if first else None
            if isinstance(err_obj, dict) and err_obj.get("error"):
                finish({"upstream": self.cfg.upstream or "zai",
                        "error": str((err_obj["error"] or {}).get("message"))[:200]})
                return err(502, (err_obj["error"] or {}).get(
                    "message", "upstream error"))
            if not want_stream:
                events = [o for o in (_sse_payload(l) for l in
                                      ([first] if first else []) + list(lines))
                          if o is not None and o != "[DONE]"]
                merged = self._merge_zai(events)
                self._acc_absorb(acc, merged)
                finish({"upstream": self.cfg.upstream or "zai", "stream": False})
                return 200, _done_hdrs(), json.dumps(convert(merged)).encode()

            def _gen() -> Iterator[bytes]:
                aborted = False
                try:
                    if hasattr(emitter, "start"):
                        for ev in emitter.start():
                            yield _chunk(ev.encode("utf-8"))
                    for line in ([first] if first else []) + list(lines):
                        acc.feed_line(line)
                        for ev in emitter.feed_line(line):
                            yield _chunk(ev.encode("utf-8"))
                        if getattr(emitter, "saw_error", None):
                            aborted = True
                            break
                    if not aborted:
                        for ev in emitter.finish():
                            yield _chunk(ev.encode("utf-8"))
                    # Call finish BEFORE final empty chunk so ingestion completes
                    # before client sees end-of-stream (avoids race in tests)
                    finish({"upstream": self.cfg.upstream or "zai",
                            "stream": True, "aborted": aborted,
                            "reply_chars": len(acc.text)})
                    yield _chunk(b"")
                except Exception:
                    finish({"upstream": self.cfg.upstream or "zai",
                            "stream": True, "aborted": aborted,
                            "reply_chars": len(acc.text), "error": True})
                    raise
            return 200, {"Content-Type": "text/event-stream",
                         "Cache-Control": "no-cache",
                         "X-Contextsweep-Managed": evict_summary,
                         "X-Contextsweep-Session": session}, _gen()
        except (BrokenPipeError, ConnectionResetError):
            raise
        except Exception as e:
            self.log(dir="error", session=session, endpoint=endpoint, error=str(e))
            return err(502, f"contextsweep proxy upstream failure: {e}")

    def _anth_upstream_reply(self, session: str, payload: Dict[str, Any],
                             incoming: Dict[str, str], want_stream: bool,
                             acc: CompletionAccumulator, finish,
                             evict_summary: str, client: str,
                             input_est: int) -> Tuple[int, Dict[str, Any], Any]:
        """Generic upstream speaking Anthropic; reply as gemini/responses
        (buffered burst — documented cross-protocol behavior)."""
        err = self._gemini_error if client == "gemini" else self._responses_error
        try:
            hdrs = _auth_headers(self.cfg, incoming, "anthropic")
            status, rh, data = self.generic.request(
                "POST", "/v1/messages", json.dumps(payload).encode("utf-8"),
                hdrs, stream=want_stream)
        except (BrokenPipeError, ConnectionResetError):
            raise
        except Exception as e:
            self.log(dir="error", session=session, endpoint=payload.get("_endpoint"),
                     error=str(e))
            return err(502, f"contextsweep proxy upstream failure: {e}")
        if status >= 400:
            finish({"upstream": self.cfg.upstream, "status": status})
            try:
                msg = json.loads(data).get("error", {}).get("message") or str(data)[:200]
            except ValueError:
                msg = str(data)[:200]
            return err(status if status < 500 else 502, msg)
        model = payload.get("model") or "claude"
        if not want_stream:
            merged = anth_to_merged(json.loads(data))
            self._acc_absorb(acc, merged)
            finish({"upstream": self.cfg.upstream, "status": status})
            if client == "gemini":
                out = completion_to_gemini(merged)
            elif client == "responses":
                out = completion_to_responses(merged, input_est)
            else:  # openai client: merged IS the chat-completion shape
                out = merged
            return 200, {"Content-Type": "application/json",
                         "X-Contextsweep-Managed": evict_summary,
                         "X-Contextsweep-Session": session}, json.dumps(out).encode()
        buf = b""
        for chunk in data:
            buf += chunk
            *ls, buf = buf.split(b"\n")
            for ln in ls:
                if ln.strip():
                    acc.feed_line(ln.decode("utf-8", "replace"))
        if buf.strip():
            acc.feed_line(buf.decode("utf-8", "replace"))
        merged = acc.merged()
        finish({"upstream": self.cfg.upstream, "stream": True,
                "reply_chars": len(acc.text)})
        if client == "gemini":
            events = GeminiStream(model).feed_merged(merged)
        elif client == "responses":
            events = ResponsesStream(model, input_est).feed_merged(merged)
        else:
            events = OpenAIStream(model).events(merged)
        body_bytes = "".join(events).encode("utf-8")
        return 200, {"Content-Type": "text/event-stream",
                     "Cache-Control": "no-cache",
                     "X-Contextsweep-Managed": evict_summary,
                     "X-Contextsweep-Session": session}, [body_bytes, b""]

    def _gemini_upstream_reply(self, session: str, payload: Dict[str, Any],
                               incoming: Dict[str, str], path: str,
                               want_stream: bool, acc: CompletionAccumulator,
                               finish, evict_summary: str, client: str,
                               input_est: int) -> Tuple[int, Dict[str, Any], Any]:
        """Generic upstream speaking Gemini; reply as gemini/responses."""
        err = self._gemini_error if client == "gemini" else self._responses_error
        try:
            hdrs = _auth_headers(self.cfg, incoming, "gemini")
            status, rh, data = self.generic.request(
                "POST", path, json.dumps(payload).encode("utf-8"), hdrs,
                stream=want_stream)
        except (BrokenPipeError, ConnectionResetError):
            raise
        except Exception as e:
            self.log(dir="error", session=session, endpoint=path, error=str(e))
            return err(502, f"contextsweep proxy upstream failure: {e}")
        if status >= 400:
            finish({"upstream": self.cfg.upstream, "status": status})
            try:
                msg = json.loads(data).get("error", {}).get("message") or str(data)[:200]
            except ValueError:
                msg = str(data)[:200]
            return err(status if status < 500 else 502, msg)
        if not want_stream:
            merged = gemini_to_merged(json.loads(data))
            self._acc_absorb(acc, merged)
            finish({"upstream": self.cfg.upstream, "status": status})
            if client == "gemini":
                return 200, {"Content-Type": "application/json",
                             "X-Contextsweep-Managed": evict_summary,
                             "X-Contextsweep-Session": session}, data  # already gemini
            if client == "responses":
                out = completion_to_responses(merged, input_est)
            else:  # openai client
                out = merged
            return 200, {"Content-Type": "application/json",
                         "X-Contextsweep-Managed": evict_summary,
                         "X-Contextsweep-Session": session}, json.dumps(out).encode()
        raw_lines: List[str] = []
        buf2 = b""
        for chunk in data:
            buf2 += chunk
            *ls, buf2 = buf2.split(b"\n")
            for ln in ls:
                if ln.strip():
                    raw_lines.append(ln.decode("utf-8", "replace"))
                    acc.feed_line(raw_lines[-1])
        if buf2.strip():
            raw_lines.append(buf2.decode("utf-8", "replace"))
            acc.feed_line(raw_lines[-1])
        merged = acc.merged()
        finish({"upstream": self.cfg.upstream, "stream": True,
                "reply_chars": len(acc.text)})
        events = ResponsesStream(payload.get("model") or "gemini",
                                 input_est).feed_merged(merged) if client == "responses" \
            else (GeminiStream(payload.get("model") or "gemini").feed_merged(merged)
                  if client == "gemini"
                  else OpenAIStream(payload.get("model") or "gemini").events(merged))
        return 200, {"Content-Type": "text/event-stream",
                     "Cache-Control": "no-cache",
                     "X-Contextsweep-Managed": evict_summary,
                     "X-Contextsweep-Session": session}, [
                         "".join(events).encode("utf-8"), b""]

    # -- Gemini protocol ----------------------------------------------------
    def handle_gemini(self, body: Dict[str, Any], incoming: Dict[str, str],
                      want_stream: bool, model: str,
                      method: str) -> Tuple[int, Dict[str, Any], Any]:
        """``:generateContent`` / ``:streamGenerateContent`` — gemini CLI,
        antigravity, any Google-genai SDK client."""
        session = self.session_of(incoming)
        t0 = time.time()
        system = flatten_system_instruction(body.get("systemInstruction"))
        conv = gemini_to_openai({**body, "model": model}, system,
                                body.get("contents") or [])
        msgs = conv["messages"]
        lead = 0
        for m in msgs:
            if m.get("role") == "system":
                lead += 1
            else:
                break
        system_msgs, rest = msgs[:lead], msgs[lead:]
        system_text = "\n\n".join(
            t for t in (message_text(m) for m in system_msgs) if t.strip()) or None
        mc = self.hub.prepare(session, system_text, rest)
        if self.cfg.recall_hint and mc.report.evicted:
            system_text = (system_text + "\n\n" if system_text else "") + _RECALL_NOTE
            if system_msgs:
                system_msgs[-1] = dict(system_msgs[-1])
                system_msgs[-1]["content"] = system_text
            else:
                system_msgs = [{"role": "system", "content": system_text}]
        newest_user = next(
            (m for m in reversed(rest)
             if m.get("role") == "user" and message_text(m).strip()
             and STUB_MARK not in message_text(m)), None)
        if newest_user is not None:
            self.hub.ingest(session, [newest_user])
        evict_summary = _evict_summary(mc.report)
        acc = CompletionAccumulator()
        endpoint = f"/v1beta/models/{model}:{method}"

        def finish(extra: Dict[str, Any]) -> None:
            if acc.text.strip():
                self.hub.ingest(session, [{"role": "assistant",
                                           "content": acc.text}])
            self.hub.track(session, system_text, msgs)
            self.log(dir="req", session=session, endpoint=endpoint,
                     model=model, msgs_in=len(msgs), managed=evict_summary,
                     upstream_ms=round((time.time() - t0) * 1000), **extra)

        try:
            if self._upstream_kind() == "openai":
                payload = {k: v for k, v in conv.items() if k != "messages"}
                if payload.get("model") in self.cfg.model_map:
                    payload["model"] = self.cfg.model_map[payload["model"]]
                payload["messages"] = system_msgs + mc.messages
                payload["stream"] = True if self.cfg.backend == "zai" else want_stream
                return self._openai_lines_reply(session, payload, incoming,
                                                want_stream, acc, finish,
                                                evict_summary, endpoint,
                                                client="gemini", input_est=0)
            if self.cfg.upstream_protocol == "gemini":
                return self._gemini_passthrough(session, body, model, method,
                                                want_stream, system_text or "",
                                                mc, conv, incoming, acc,
                                                finish, evict_summary)
            return self._gemini_via_anthropic(session, body, model, method,
                                              want_stream, system_text or "",
                                              mc, conv, incoming, acc,
                                              finish, evict_summary)
        except (BrokenPipeError, ConnectionResetError):
            raise
        except Exception as e:
            self.log(dir="error", session=session, endpoint=endpoint, error=str(e))
            return self._gemini_error(
                502, f"contextsweep proxy upstream failure: {e}")

    def _gemini_passthrough(self, session: str, body: Dict[str, Any],
                            model: str, method: str, want_stream: bool,
                            system_text: str, mc: Any, conv: Dict[str, Any],
                            incoming: Dict[str, str], acc: CompletionAccumulator,
                            finish, evict_summary: str
                            ) -> Tuple[int, Dict[str, Any], Any]:
        """Gemini client + Gemini upstream: curation applied, wire format
        passes through untouched."""
        payload = openai_to_gemini(mc.messages, system_text)
        gen = body.get("generationConfig") or {}
        keep = {k: v for k, v in gen.items()
                if k in ("temperature", "topP", "maxOutputTokens",
                         "stopSequences", "candidateCount")}
        if keep:
            payload["generationConfig"] = keep
        tools, tc = self._gemini_tools(conv.get("tools") or [],
                                       conv.get("tool_choice"))
        if tools:
            payload["tools"] = tools
        if tc:
            payload["toolConfig"] = tc
        path = f"/v1beta/models/{model}:{method}"
        if method == "streamGenerateContent":
            path += "?alt=sse"
        hdrs = _auth_headers(self.cfg, incoming, "gemini")
        try:
            status, rh, data = self.generic.request(
                "POST", path, json.dumps(payload).encode("utf-8"), hdrs,
                stream=want_stream)
        except Exception as e:
            self.log(dir="error", session=session, endpoint=path, error=str(e))
            return self._gemini_error(
                502, f"contextsweep proxy upstream failure: {e}")
        if status >= 400:
            finish({"upstream": self.cfg.upstream, "status": status})
            return status, {"Content-Type": rh.get("content-type",
                                                    "application/json")}, data
        if want_stream:
            out_h = {"Content-Type": "text/event-stream",
                     "Cache-Control": "no-cache",
                     "X-Contextsweep-Managed": evict_summary,
                     "X-Contextsweep-Session": session}

            def _gen() -> Iterator[bytes]:
                buf = b""
                try:
                    for chunk in data:
                        buf += chunk
                        *ls, buf = buf.split(b"\n")
                        for ln in ls:
                            if ln.strip():
                                acc.feed_line(ln.decode("utf-8", "replace"))
                            yield _chunk(ln + b"\n")
                    if buf.strip():
                        acc.feed_line(buf.decode("utf-8", "replace"))
                        yield _chunk(buf)
                    # Call finish BEFORE final empty chunk so ingestion completes
                    # before client sees end-of-stream (avoids race in tests)
                    finish({"upstream": self.cfg.upstream, "stream": True,
                            "reply_chars": len(acc.text)})
                    yield _chunk(b"")
                except Exception:
                    finish({"upstream": self.cfg.upstream, "stream": True,
                            "reply_chars": len(acc.text), "error": True})
                    raise
            return 200, out_h, _gen()
        merged = gemini_to_merged(json.loads(data))
        self._acc_absorb(acc, merged)
        finish({"upstream": self.cfg.upstream, "status": status})
        return 200, {"Content-Type": rh.get("content-type", "application/json"),
                     "X-Contextsweep-Managed": evict_summary,
                     "X-Contextsweep-Session": session}, data

    def _gemini_via_anthropic(self, session: str, body: Dict[str, Any],
                              model: str, method: str, want_stream: bool,
                              system_text: str, mc: Any, conv: Dict[str, Any],
                              incoming: Dict[str, str], acc: CompletionAccumulator,
                              finish, evict_summary: str
                              ) -> Tuple[int, Dict[str, Any], Any]:
        gen = body.get("generationConfig") or {}
        payload: Dict[str, Any] = {
            "model": model,
            "max_tokens": gen.get("maxOutputTokens") or 4096,
            "messages": openai_to_anthropic(mc.messages, system_text)}
        if system_text.strip():
            payload["system"] = system_text
        if gen.get("temperature") is not None:
            payload["temperature"] = gen["temperature"]
        if gen.get("topP") is not None:
            payload["top_p"] = gen["topP"]
        if gen.get("stopSequences"):
            payload["stop_sequences"] = gen["stopSequences"]
        tools, tc = self._anthropic_tools(conv.get("tools") or [],
                                          conv.get("tool_choice"))
        if tools:
            payload["tools"] = tools
        if tc:
            payload["tool_choice"] = tc
        return self._anth_upstream_reply(session, payload, incoming, want_stream,
                                         acc, finish, evict_summary,
                                         client="gemini", input_est=0)

    # -- OpenAI Responses protocol -----------------------------------------
    def handle_responses(self, body: Dict[str, Any], incoming: Dict[str, str],
                         want_stream: bool) -> Tuple[int, Dict[str, Any], Any]:
        """``POST /v1/responses`` — codex (``wire_api = "responses"``), the
        OpenAI Agents SDK, and any Responses-protocol client."""
        session = self.session_of(incoming)
        t0 = time.time()
        instructions = body.get("instructions") or ""
        if not isinstance(instructions, str):
            instructions = message_text({"content": instructions})
        raw_input = body.get("input")
        items = ([{"type": "message", "role": "user", "content": raw_input}]
                 if isinstance(raw_input, str) else (raw_input or []))
        conv = responses_to_openai(body, instructions, items)
        msgs = conv["messages"]
        lead = 0
        for m in msgs:
            if m.get("role") == "system":
                lead += 1
            else:
                break
        system_msgs, rest = msgs[:lead], msgs[lead:]
        system_text = "\n\n".join(
            t for t in (message_text(m) for m in system_msgs) if t.strip()) or None
        mc = self.hub.prepare(session, system_text, rest)
        if self.cfg.recall_hint and mc.report.evicted:
            system_text = (system_text + "\n\n" if system_text else "") + _RECALL_NOTE
            if system_msgs:
                system_msgs[-1] = dict(system_msgs[-1])
                system_msgs[-1]["content"] = system_text
            else:
                system_msgs = [{"role": "system", "content": system_text}]
        newest_user = next(
            (m for m in reversed(rest)
             if m.get("role") == "user" and message_text(m).strip()
             and STUB_MARK not in message_text(m)), None)
        if newest_user is not None:
            self.hub.ingest(session, [newest_user])
        evict_summary = _evict_summary(mc.report)
        input_est = mc.report.tokens_after + estimate_tokens(instructions or "")
        acc = CompletionAccumulator()

        def finish(extra: Dict[str, Any]) -> None:
            if acc.text.strip():
                self.hub.ingest(session, [{"role": "assistant",
                                           "content": acc.text}])
            self.hub.track(session, system_text, msgs)
            self.log(dir="req", session=session, endpoint="/v1/responses",
                     model=conv.get("model"), msgs_in=len(msgs),
                     managed=evict_summary,
                     upstream_ms=round((time.time() - t0) * 1000), **extra)

        try:
            if self._upstream_kind() == "openai":
                payload = {k: v for k, v in conv.items() if k != "messages"}
                if payload.get("model") in self.cfg.model_map:
                    payload["model"] = self.cfg.model_map[payload["model"]]
                payload["messages"] = system_msgs + mc.messages
                payload["stream"] = True if self.cfg.backend == "zai" else want_stream
                return self._openai_lines_reply(session, payload, incoming,
                                                want_stream, acc, finish,
                                                evict_summary, "/v1/responses",
                                                client="responses",
                                                input_est=input_est)
            model = conv.get("model") or "gpt"
            if model in self.cfg.model_map:
                model = self.cfg.model_map[model]
            if self.cfg.upstream_protocol == "gemini":
                payload = openai_to_gemini(mc.messages, system_text or "")
                payload["model"] = model
                gen: Dict[str, Any] = {}
                if body.get("max_output_tokens"):
                    gen["maxOutputTokens"] = body["max_output_tokens"]
                if body.get("temperature") is not None:
                    gen["temperature"] = body["temperature"]
                if body.get("top_p") is not None:
                    gen["topP"] = body["top_p"]
                if gen:
                    payload["generationConfig"] = gen
                tools, tc = self._gemini_tools(conv.get("tools") or [],
                                               conv.get("tool_choice"))
                if tools:
                    payload["tools"] = tools
                if tc:
                    payload["toolConfig"] = tc
                path = (f"/v1beta/models/{model}:streamGenerateContent?alt=sse"
                        if want_stream else
                        f"/v1beta/models/{model}:generateContent")
                return self._gemini_upstream_reply(session, payload, incoming,
                                                   path, want_stream, acc,
                                                   finish, evict_summary,
                                                   client="responses",
                                                   input_est=input_est)
            gen = {}
            if body.get("max_output_tokens"):
                gen["max_tokens"] = body["max_output_tokens"]
            payload = {"model": model, "max_tokens": body.get("max_output_tokens")
                       or 4096,
                       "messages": openai_to_anthropic(mc.messages, system_text or "")}
            if (system_text or "").strip():
                payload["system"] = system_text
            if body.get("temperature") is not None:
                payload["temperature"] = body["temperature"]
            if body.get("top_p") is not None:
                payload["top_p"] = body["top_p"]
            tools, tc = self._anthropic_tools(conv.get("tools") or [],
                                              conv.get("tool_choice"))
            if tools:
                payload["tools"] = tools
            if tc:
                payload["tool_choice"] = tc
            return self._anth_upstream_reply(session, payload, incoming,
                                             want_stream, acc, finish,
                                             evict_summary, client="responses",
                                             input_est=input_est)
        except (BrokenPipeError, ConnectionResetError):
            raise
        except Exception as e:
            self.log(dir="error", session=session, endpoint="/v1/responses",
                     error=str(e))
            return self._responses_error(
                502, f"contextsweep proxy upstream failure: {e}")

    # -- helpers ------------------------------------------------------------
    def session_of(self, incoming: Dict[str, str]) -> str:
        s = incoming.get("x-cs-session", "")
        if not s:
            # parsed query string wins over env default
            # (handler passes ?session= through extra_headers)
            s = incoming.get("x-cs-query-session", "")
        return (s or self.cfg.session or "proxy").strip() or "proxy"


def _chunk(data: bytes) -> bytes:
    """HTTP chunked-transfer framing; b'' terminates the chunked body."""
    if not data:
        return b"0\r\n\r\n"
    return f"{len(data):X}\r\n".encode() + data + b"\r\n"


sys_err = __import__("sys").stderr


class Handler(BaseHTTPRequestHandler):
    server_version = f"contextsweep-proxy/{__version__}"
    protocol_version = "HTTP/1.1"
    proxy: CkProxy = None  # type: ignore[assignment]

    # -- plumbing -----------------------------------------------------------
    def log_message(self, fmt: str, *args: Any) -> None:  # quiet default logger
        pass

    def _incoming_headers(self) -> Dict[str, str]:
        out = {k.lower(): v for k, v in self.headers.items()}
        q = urllib.parse.parse_qs(urllib.parse.urlparse(self.path).query)
        if "session" in q:
            out["x-cs-query-session"] = q["session"][0]
        if "key" in q:  # gemini clients carry the API key as ?key=
            out["x-cs-query-key"] = q["key"][0]
        return out

    def _read_body(self) -> bytes:
        limit = self.proxy.cfg.max_body_mb * 1024 * 1024
        te = (self.headers.get("Transfer-Encoding") or "").lower()
        if "chunked" in te:
            buf = bytearray()
            while True:
                size_line = self.rfile.readline(65536).strip()
                size = int(size_line.split(b";")[0] or b"0", 16)
                if size == 0:
                    self.rfile.readline(65536)
                    break
                buf += self.rfile.read(size)
                self.rfile.readline(65536)
                if len(buf) > limit:
                    raise ValueError("body too large")
            return bytes(buf)
        length = int(self.headers.get("Content-Length") or 0)
        if length > limit:
            raise ValueError("body too large")
        return self.rfile.read(length) if length else b""

    def _send_json(self, status: int, payload: bytes,
                   extra: Optional[Dict[str, str]] = None) -> None:
        self.send_response(status)
        self.send_header("Content-Type", extra.get("Content-Type", "application/json")
                         if extra else "application/json")
        for k, v in (extra or {}).items():
            if k != "Content-Type":
                self.send_header(k, v)
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def _send_stream(self, status: int, headers: Dict[str, str],
                     gen: Iterator[bytes]) -> None:
        self.send_response(status)
        for k, v in headers.items():
            self.send_header(k, v)
        self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()
        try:
            for chunk in gen:
                self.wfile.write(chunk)
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            pass

    # -- routes -------------------------------------------------------------
    def do_GET(self) -> None:
        path = urllib.parse.urlparse(self.path).path
        if path == "/health" or path == "/healthz":
            self._send_json(200, json.dumps(self.proxy.health(), indent=2).encode())
        elif _GEMINI_MODEL_GET.match(path):
            # gemini CLI / genai SDK probes; the proxy serves any model name
            mid = path.rsplit("/", 1)[-1]
            self._send_json(200, json.dumps({
                "name": f"models/{mid}", "displayName": mid,
                "supportedGenerationMethods": ["generateContent",
                                               "countTokens"]}).encode())
        elif _VERSIONY.match(path) and path.endswith("/models"):
            cfg = self.proxy.cfg
            self._send_json(200, json.dumps({
                "object": "list",
                "data": [{"id": m, "object": "model", "owned_by": "contextsweep"}
                         for m in cfg.models]}).encode())
        elif path.endswith("/models") and "/v1beta/" in path:
            cfg = self.proxy.cfg
            self._send_json(200, json.dumps({"models": [
                {"name": f"models/{m}", "displayName": m,
                 "supportedGenerationMethods": ["generateContent",
                                                "countTokens"]}
                for m in cfg.models]}).encode())
        else:
            self._send_json(404, json.dumps(
                {"error": {"message": f"no route {path}"}}).encode())

    def do_OPTIONS(self) -> None:  # CORS preflight (browser-based agents)
        self.send_response(204)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "*")
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_POST(self) -> None:
        path = urllib.parse.urlparse(self.path).path
        try:
            body_bytes = self._read_body()
        except (ValueError, OSError) as e:
            self._send_json(400, json.dumps(
                {"error": {"message": f"bad request body: {e}"}}).encode())
            return
        try:
            body = json.loads(body_bytes or b"{}")
        except ValueError:
            self._send_json(400, json.dumps(
                {"error": {"message": "request body is not JSON"}}).encode())
            return
        incoming = self._incoming_headers()
        want_stream = bool(body.get("stream"))
        mg = _GEMINI_EP.match(path)
        try:
            if path.endswith("/chat/completions") or path.endswith("/completions"):
                status, hdrs, data = self.proxy.handle_openai(
                    body, incoming, want_stream)
            elif path.endswith("/messages/count_tokens"):
                # claude code probes this for compaction estimates — cheap
                # heuristic instead of a round-trip upstream
                total = estimate_tokens(flatten_system(body.get("system")))
                for m in (body.get("messages") or []):
                    total += estimate_tokens(message_text(m))
                self._send_json(200, json.dumps({"input_tokens": total}).encode())
                return
            elif path.endswith(":countTokens"):
                # gemini CLI equivalent
                total = estimate_tokens(
                    flatten_system_instruction(body.get("systemInstruction")))
                for c in (body.get("contents") or []):
                    for p in (c.get("parts") or []):
                        if isinstance(p, dict) and p.get("text"):
                            total += estimate_tokens(p["text"])
                self._send_json(200, json.dumps({"totalTokens": total}).encode())
                return
            elif path.endswith("/responses"):
                status, hdrs, data = self.proxy.handle_responses(
                    body, incoming, want_stream)
            elif path.endswith("/messages"):
                status, hdrs, data = self.proxy.handle_anthropic(
                    body, incoming, want_stream)
            elif mg:
                status, hdrs, data = self.proxy.handle_gemini(
                    body, incoming,
                    mg.group("method") == "streamGenerateContent",
                    mg.group("model"), mg.group("method"))
            else:
                self._send_json(404, json.dumps(
                    {"error": {"message": f"no route {path}"}}).encode())
                return
        except (BrokenPipeError, ConnectionResetError):
            raise
        except Exception as e:  # last-resort: tool results must never raise
            self.proxy.log(dir="error", endpoint=path, error=repr(e))
            self._send_json(500, json.dumps(
                {"error": {"message": f"contextsweep proxy internal error: {e}",
                           "type": "cs_proxy_error"}}).encode())
            return
        if isinstance(data, bytes):
            self._send_json(status, data, hdrs)
        else:
            self._send_stream(status, hdrs, data)


def build_server(cfg: Optional[ProxyConfig] = None) -> Tuple[ThreadingHTTPServer, CkProxy]:
    cfg = cfg or ProxyConfig()
    if cfg.backend == "generic" and not cfg.upstream:
        raise SystemExit("CS_UPSTREAM_BACKEND=generic needs CS_UPSTREAM, e.g. "
                         "https://api.openai.com/v1 (or use CS_UPSTREAM_BACKEND=zai)")
    proxy = CkProxy(cfg)
    server = ThreadingHTTPServer((cfg.host, cfg.port), Handler)
    server.daemon_threads = True
    server.proxy = proxy  # type: ignore[attr-defined]
    Handler.proxy = proxy
    flusher = threading.Thread(target=proxy.hub.idle_flush, daemon=True)
    flusher.start()
    return server, proxy


def main() -> None:
    ap = argparse.ArgumentParser(description="contextsweep LLM context proxy")
    ap.add_argument("--host", default=None)
    ap.add_argument("--port", type=int, default=None)
    args = ap.parse_args()
    cfg = ProxyConfig()
    if args.host:
        cfg.host = args.host
    if args.port:
        cfg.port = args.port
    server, proxy = build_server(cfg)
    proxy.log(dir="startup", service="contextsweep-proxy", version=__version__,
              backend=cfg.backend, upstream=cfg.upstream or "(zai sdk)",
              db=cfg.db_path, session_default=cfg.session,
              listen=f"{cfg.host}:{cfg.port}",
              max_context_tokens=cfg.policy_env["max_context_tokens"],
              curation_mode=cfg.policy_env["curation_mode"],
              idle_flush_secs=cfg.idle_flush_secs)
    print(f"contextsweep-proxy v{__version__} listening on http://{cfg.host}:{cfg.port} "
          f"(backend={cfg.backend}, db={cfg.db_path}) — agents point here, "
          f"prepare() runs on every request.", file=sys_err, flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
