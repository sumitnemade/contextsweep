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
import hmac
import http.client
import json
import os
import re
import shutil
import signal
import ssl
import subprocess
import threading
import time
import urllib.parse
import uuid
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
from .archive import Archive, request_id_var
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
def _is_loopback(host: str) -> bool:
    """True for addresses that only the local machine can reach.

    Used by build_server to refuse non-loopback binds that would expose an
    unauthenticated proxy (and its upstream API key) to the network."""
    if not host:
        return False
    if host.lower() in ("localhost", "127.0.0.1", "::1", "[::1]"):
        return True
    try:
        return __import__("ipaddress").ip_address(host.strip("[]")).is_loopback
    except ValueError:
        return False  # hostnames other than "localhost" are not loopback


class ProxyConfig:
    """All knobs come from env vars unless overridden by CLI flags.

    Precedence (P1-G5): defaults < ``CS_CONFIG_FILE`` (JSON object keyed by
    env-var names, e.g. {"CS_MAX_BODY_MB": 16}) < environment. Unknown
    ``CS_*`` keys in the file are refused at startup — typos must not be
    silently ignored (CS_MAX_CONTET_TOKENS would otherwise configure nothing)."""

    # every knob this file understands; anything else in CS_CONFIG_FILE is a typo
    KNOWN_VARS = frozenset({
        "CS_HOST", "CS_PORT", "CS_DB", "CS_SESSION", "CS_UPSTREAM_BACKEND",
        "CS_UPSTREAM", "CS_UPSTREAM_API_KEY", "CS_UPSTREAM_PROTOCOL",
        "CS_UPSTREAM_HEADERS", "CS_UPSTREAM_AIMD", "CS_MIN_UPSTREAM_INTERVAL",
        "CS_MAX_UPSTREAM_INTERVAL", "CS_REQUEST_TIMEOUT", "CS_MAX_BODY_MB",
        "CS_MODEL_MAP", "CS_MODELS", "CS_RECALL_HINT", "CS_IDLE_FLUSH_SECS",
        "CS_KEEPER_TTL", "CS_LOG", "CS_PROXY_TOKEN", "CS_ALLOW_UNSAFE_BIND",
        "CS_DRAIN_TIMEOUT", "CS_NODE_BIN", "CS_CONFIG_FILE",
        "CS_RETENTION_DAYS", "CS_TLS_CERT", "CS_TLS_KEY",
        # policy knobs (validated again by Policy.from_dict)
        "CS_MAX_CONTEXT_TOKENS", "CS_RESPONSE_RESERVE_TOKENS",
        "CS_PROTECT_RECENT_MESSAGES", "CS_MUST_KEEP_SCORE",
        "CS_MIN_ARCHIVE_TOKENS", "CS_PROTECT_FIRST_TURN",
        "CS_ALLOW_CROSS_SESSION_RECALL", "CS_CURATION",
        "CS_SUPERSEDE_KEEP_LAST", "CS_STALE_SWEEP", "CS_STALE_AFTER_MESSAGES",
        "CS_STALE_MAX_SCORE", "CS_STALE_MIN_TOKENS",
    })

    def __init__(self) -> None:
        # CS_CONFIG_FILE: JSON object of env-var-name -> value; env wins
        self.config_file = os.environ.get("CS_CONFIG_FILE", "")
        self._file: Dict[str, Any] = {}
        if self.config_file:
            try:
                with open(self.config_file, "r", encoding="utf-8") as fh:
                    data = json.load(fh)
            except (OSError, ValueError) as e:
                raise SystemExit(f"CS_CONFIG_FILE {self.config_file}: {e}")
            if not isinstance(data, dict):
                raise SystemExit("CS_CONFIG_FILE must contain a JSON object "
                                 "keyed by env-var names (e.g. {\"CS_HOST\": ...})")
            unknown = sorted(k for k in data if k not in self.KNOWN_VARS)
            if unknown:
                raise SystemExit(
                    f"CS_CONFIG_FILE: unknown keys {unknown} — check for "
                    "typos against the documented CS_* variables")
            self._file = data

        self.host = self._cfg_str("CS_HOST", "127.0.0.1")
        self.port = self._cfg_int("CS_PORT", 8787)
        self.db_path = self._cfg_str("CS_DB", "contextsweep.db")
        self.session = self._cfg_str("CS_SESSION", "proxy")
        self.backend = self._cfg_str("CS_UPSTREAM_BACKEND", "generic").lower()
        self.upstream = self._cfg_str("CS_UPSTREAM", "").rstrip("/")
        self.upstream_api_key = self._cfg_str("CS_UPSTREAM_API_KEY", "")
        self.request_timeout = self._cfg_int("CS_REQUEST_TIMEOUT", 600)
        self.min_upstream_interval = self._cfg_float("CS_MIN_UPSTREAM_INTERVAL", 0.0)
        self.aimd = self._cfg_bool("CS_UPSTREAM_AIMD", False)
        self.max_upstream_interval = self._cfg_float("CS_MAX_UPSTREAM_INTERVAL", 30.0)
        self.max_body_mb = self._cfg_int("CS_MAX_BODY_MB", 64)
        self.recall_hint = self._cfg_bool("CS_RECALL_HINT", True)
        self.idle_flush_secs = self._cfg_int("CS_IDLE_FLUSH_SECS", 900)
        self.log_path = self._cfg_str("CS_LOG", "")
        # local access control: when set, every request must carry the token
        # via header ``x-cs-token`` (or ``Authorization: Bearer <token>``) or
        # it is refused with 401. Pair it with a non-loopback bind.
        self.proxy_token = self._cfg_str("CS_PROXY_TOKEN", "")
        # non-loopback binds without CS_PROXY_TOKEN are refused at startup;
        # this opt-in accepts an open proxy on a trusted network (e.g. inside
        # a container/VPN where TLS terminates elsewhere). You are warned.
        self.allow_unsafe_bind = self._cfg_bool("CS_ALLOW_UNSAFE_BIND", False)
        # graceful shutdown: seconds to wait for in-flight requests before
        # flushing session leftovers and closing the archive
        self.drain_timeout = self._cfg_int("CS_DRAIN_TIMEOUT", 10)
        # bounded memory (P1-G3): drop per-session keepers idle for this many
        # seconds (their archive rows persist; 0 disables eviction)
        self.keeper_ttl = self._cfg_float("CS_KEEPER_TTL", 1800.0)
        # retention as code (P1-G4): purge archive rows/events older than
        # this many days at startup (pin-protected; 0 disables)
        self.retention_days = self._cfg_float("CS_RETENTION_DAYS", 0.0)
        # optional TLS termination on the proxy listener (P2): serve https
        # directly instead of relying on a sidecar/reverse proxy
        self.tls_cert = self._cfg_str("CS_TLS_CERT", "")
        self.tls_key = self._cfg_str("CS_TLS_KEY", "")
        self.node_bin = self._cfg_str("CS_NODE_BIN", "") or (shutil.which("node") or "node")
        # model rename table "clientname=upstreamname,..." for generic upstreams
        self.model_map: Dict[str, str] = {}
        for pair in self._cfg_str("CS_MODEL_MAP", "").split(","):
            if "=" in pair:
                a, b = pair.split("=", 1)
                self.model_map[a.strip()] = b.strip()
        # model list served on GET /v1/models
        self.models = [m for m in self._cfg_str("CS_MODELS", "glm-4-plus").split(",") if m]
        # upstream wire protocol for the generic backend: openai (default) |
        # anthropic | gemini — any client protocol can target any gateway
        self.upstream_protocol = self._cfg_str("CS_UPSTREAM_PROTOCOL",
                                               "openai").lower()
        if self.upstream_protocol not in ("openai", "anthropic", "gemini"):
            raise SystemExit("CS_UPSTREAM_PROTOCOL must be openai, anthropic or gemini")
        # extra headers merged into every upstream request (JSON object) —
        # custom gateways that need e.g. CF-Access-* or vendor-specific keys
        try:
            self.upstream_headers = {str(k): str(v) for k, v in json.loads(
                self._cfg_str("CS_UPSTREAM_HEADERS", "") or "{}").items()}
        except ValueError as e:
            raise SystemExit(f"CS_UPSTREAM_HEADERS must be a JSON object: {e}")
        # policy overrides (same names as Policy fields)
        self.policy_env = {
            "max_context_tokens": self._cfg_int("CS_MAX_CONTEXT_TOKENS", Policy.max_context_tokens),
            "response_reserve_tokens": self._cfg_int("CS_RESPONSE_RESERVE_TOKENS",
                                                     Policy.response_reserve_tokens),
            "protect_recent_messages": self._cfg_int("CS_PROTECT_RECENT_MESSAGES",
                                                     Policy.protect_recent_messages),
            "must_keep_score": self._cfg_float("CS_MUST_KEEP_SCORE", Policy.must_keep_score),
            "min_archive_tokens": self._cfg_int("CS_MIN_ARCHIVE_TOKENS", Policy.min_archive_tokens),
            "protect_first_turn": self._cfg_bool("CS_PROTECT_FIRST_TURN", Policy.protect_first_turn),
            "allow_cross_session_recall": self._cfg_bool("CS_ALLOW_CROSS_SESSION_RECALL", True),
            # v0.5 curation (liveness, not budget)
            "curation_mode": self._cfg_str("CS_CURATION", Policy.curation_mode),
            "supersede_keep_last": self._cfg_int("CS_SUPERSEDE_KEEP_LAST",
                                                 Policy.supersede_keep_last),
            "stale_sweep": self._cfg_bool("CS_STALE_SWEEP", Policy.stale_sweep),
            "stale_after_messages": self._cfg_int("CS_STALE_AFTER_MESSAGES",
                                                  Policy.stale_after_messages),
            "stale_max_score": self._cfg_float("CS_STALE_MAX_SCORE", Policy.stale_max_score),
            "stale_min_tokens": self._cfg_int("CS_STALE_MIN_TOKENS", Policy.stale_min_tokens),
        }

    # -- CS_CONFIG_FILE-aware access (env wins over file over default) --------
    def _cfg_str(self, name: str, default: str = "") -> str:
        v = os.environ.get(name)
        if v:
            return v
        if name in self._file and self._file[name] is not None:
            return str(self._file[name])
        return default

    def _cfg_int(self, name: str, default: int) -> int:
        try:
            return int(self._cfg_str(name, "") or default)
        except ValueError:
            return default

    def _cfg_float(self, name: str, default: float) -> float:
        try:
            return float(self._cfg_str(name, "") or default)
        except ValueError:
            return default

    def _cfg_bool(self, name: str, default: bool) -> bool:
        if name in self._file and isinstance(self._file[name], bool):
            return self._file[name]  # real JSON booleans in the config file
        raw = os.environ.get(name)
        if raw is None or raw == "":
            return default
        return raw.strip().lower() not in ("0", "false", "no", "off")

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

    Locking model (P1-G3): a *per-session* lock serializes each session's
    prepare/flush/archive work; sessions no longer block each other at the
    hub. The shared Archive's sqlite3 connection is check_same_thread=False —
    cross-thread statement safety comes from SQLite's serialized library
    mutex (statement-atomic); cross-session interleaving is safe because
    every row is keyed by session. Upstream I/O and streaming happen outside
    the session lock. The keeper registry and ``_last`` map are guarded by
    ``_registry_lock``, which is never held while a session lock is waited
    on (no deadlock by construction)."""

    def __init__(self, cfg: ProxyConfig) -> None:
        self.cfg = cfg
        self.archive = Archive(cfg.db_path)
        self._keepers: Dict[str, ContextSweep] = {}
        self._last: Dict[str, Dict[str, Any]] = {}  # session -> originals for idle flush
        # per-session locks: threading.Lock (has .locked()); never nest
        # a session lock inside another acquisition of the same lock
        self._locks: Dict[str, threading.Lock] = {}
        self._keeper_used: Dict[str, float] = {}  # session -> last touch time
        self._registry_lock = threading.RLock()
        # set by CkProxy after construction; None in plain CLI/manager usage
        self.metrics: Optional["Metrics"] = None

    # -- locking / registry ---------------------------------------------------
    def _session_lock(self, session: str) -> threading.Lock:
        with self._registry_lock:
            lk = self._locks.get(session)
            if lk is None:
                lk = self._locks[session] = threading.Lock()
            return lk

    def keeper(self, session: str) -> ContextSweep:
        with self._registry_lock:
            k = self._keepers.get(session)
            if k is None:
                k = self._keepers[session] = ContextSweep(
                    policy=self.cfg.policy(), archive=self.archive,
                    session=session)
            self._keeper_used[session] = time.time()
            return k

    def evict_idle_keepers(self) -> int:
        """Bounded-memory G3: drop keepers idle for CS_KEEPER_TTL seconds.

        Sessions with pending idle-flush messages are kept (they still owe
        the archive a write); sessions whose lock is held are skipped this
        round (a request is mid-prepare). Returns sessions evicted."""
        ttl = self.cfg.keeper_ttl
        if ttl <= 0:
            return 0
        now = time.time()
        evicted = 0
        with self._registry_lock:
            stale = [s for s, t in self._keeper_used.items() if now - t > ttl]
            for s in stale:
                if s in self._last:       # pending G2 flush — keep it
                    continue
                lk = self._locks.get(s)   # busy mid-prepare — skip this round
                if lk is not None and lk.locked():
                    continue
                self._keepers.pop(s, None)
                self._locks.pop(s, None)
                self._keeper_used.pop(s, None)
                evicted += 1
        return evicted

    # -- keepers / passes ---------------------------------------------------
    def prepare(self, session: str, system: Optional[str],
                messages: List[Dict[str, Any]]):
        with self._session_lock(session):
            mc = self.keeper(session).prepare(system=system, messages=messages)
        m = self.metrics  # read outside the lock: counters take their own lock
        if m is not None:
            m.incr("cs_tokens_before_total", n=mc.report.tokens_before)
            m.incr("cs_tokens_after_total", n=mc.report.tokens_after)
            for r in mc.report.evicted:
                m.incr("cs_evictions_total", {"reason": r.reason})
        return mc

    def ingest(self, session: str, msgs: List[Dict[str, Any]]) -> None:
        """Archive messages that might otherwise die with the window (G2).

        flush() stubs a deepcopy, so the caller's window is untouched; G5
        content dedup makes repeated calls idempotent. role-"system" messages
        are client boilerplate (codex/claude instructions), not conversation
        content — archiving them would only pollute the search corpus."""
        msgs = [m for m in msgs if m.get("role") != "system"]
        if not msgs:
            return
        with self._session_lock(session):
            self.keeper(session).flush(messages=msgs)

    def track(self, session: str, system: Optional[str],
              messages: List[Dict[str, Any]]) -> None:
        with self._registry_lock:
            self._last[session] = {
                "ts": time.time(), "system": system, "messages": messages,
            }

    def idle_flush(self) -> None:
        """Background G2: archive leftovers of sessions gone quiet, and keep
        the keeper registry bounded (G3)."""
        cutoff = self.cfg.idle_flush_secs
        while True:
            time.sleep(15)
            if cutoff <= 0:
                continue
            try:
                now = time.time()
                with self._registry_lock:
                    due = [s for s, v in self._last.items()
                           if now - v["ts"] > cutoff]
                for s in due:
                    with self._registry_lock:
                        snap = self._last.pop(s, None)
                    if snap:
                        self.ingest(s, snap["messages"])
                        self.archive.log_event(s, "idle_flush",
                                               detail="proxy G2 flush")
                self.evict_idle_keepers()
            except Exception as e:  # noqa: BLE001 — the flusher must survive
                # a database hiccup should not silently kill idle flushing;
                # swallow and keep looping (best-effort G2 guarantee)
                print(f"{{\"dir\":\"error\",\"where\":\"idle_flush\","
                      f"\"error\":{json.dumps(str(e))}}}", file=sys_err,
                      flush=True)

    def stats(self) -> Dict[str, Any]:
        with self._registry_lock:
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
        """Fold one SSE line into the assistant message. Defensive against
        hostile shapes (fuzz harness P1-G6): truthy-but-wrong container types
        ({"choices": True}) used to raise TypeError here — every nested
        collection is type-checked before use."""
        obj = _sse_payload(line)
        if obj is None or obj == "[DONE]":
            if obj == "[DONE]":
                self.saw_done = True
            return
        if not isinstance(obj, dict):
            return
        self.model = obj.get("model", self.model)
        usage = obj.get("usage")
        if isinstance(usage, dict):
            self.usage = usage
        # Anthropic SSE shapes (generic claude-code passthrough)
        if obj.get("type") == "content_block_start":
            b = obj.get("content_block")
            b = b if isinstance(b, dict) else {}
            if b.get("type") == "tool_use":
                i = obj.get("index", 0)
                self._anth_blocks[i] = {"id": b.get("id") or f"call_{i}",
                                        "name": b.get("name", ""), "args": ""}
            return
        if obj.get("type") == "content_block_delta":
            d = obj.get("delta")
            d = d if isinstance(d, dict) else {}
            if d.get("type") == "text_delta" and d.get("text"):
                self.content.append(d["text"])
            elif d.get("type") == "input_json_delta":
                i = obj.get("index", 0)
                self._anth_blocks.setdefault(
                    i, {"id": f"call_{i}", "name": "", "args": ""})
                pj = d.get("partial_json")
                if isinstance(pj, str):  # hostile: non-string delta chunks
                    self._anth_blocks[i]["args"] += pj
            return
        if obj.get("type") == "message_delta":
            d = obj.get("delta")
            d = d if isinstance(d, dict) else {}
            if d.get("stop_reason"):
                self.finish_reason = {"tool_use": "tool_calls",
                                      "max_tokens": "length"}.get(
                    d["stop_reason"], "stop")
            return
        # Gemini SSE shapes (alt=sse upstream)
        cands = obj.get("candidates")
        cand = (cands[0] if isinstance(cands, list) and cands
                and isinstance(cands[0], dict) else None)
        if cand is not None:
            if cand.get("finishReason"):
                self.finish_reason = {"STOP": "stop", "MAX_TOKENS": "length",
                                      "SAFETY": "content_filter"}.get(
                    cand["finishReason"], "stop")
            content = cand.get("content")
            parts = (content.get("parts")
                     if isinstance(content, dict) else None)
            for p in (parts if isinstance(parts, list) else []):
                if not isinstance(p, dict):
                    continue
                if p.get("text"):
                    self.content.append(p["text"])
                elif p.get("functionCall"):
                    fc = p["functionCall"]
                    if not isinstance(fc, dict):
                        continue
                    i = len(self._calls)
                    slot = self._call_slot(i)
                    slot["id"] = f"call_{i}"
                    slot["name"] = fc.get("name", "")
                    slot["args"] = json.dumps(fc.get("args")
                                              if isinstance(fc.get("args"), dict)
                                              else {}, default=str)
            um = obj.get("usageMetadata")
            if isinstance(um, dict):
                self.usage = {"prompt_tokens": um.get("promptTokenCount") or 0,
                              "completion_tokens":
                              um.get("candidatesTokenCount") or 0,
                              "total_tokens": um.get("totalTokenCount") or 0}
            return
        # OpenAI chat shapes
        chs = obj.get("choices")
        ch = (chs[0] if isinstance(chs, list) and chs
              and isinstance(chs[0], dict) else {})
        if ch.get("finish_reason"):
            self.finish_reason = ch["finish_reason"]
        delta = ch.get("delta") or ch.get("message") or {}
        if not isinstance(delta, dict):
            delta = {}
        if delta.get("content"):
            self.content.append(delta["content"])
        tcs = delta.get("tool_calls")
        for tc in (tcs if isinstance(tcs, list) else []):
            if not isinstance(tc, dict):
                continue
            i = tc.get("index", 0)
            slot = self._call_slot(i)
            if tc.get("id"):
                slot["id"] = tc["id"]
            fn = tc.get("function")
            fn = fn if isinstance(fn, dict) else {}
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
# ------------------------------------------------------------------- metrics
class Metrics:
    """Hand-rolled Prometheus exposition registry — no dependencies (G2).

    Counters, labeled counters and a latency histogram, rendered in the
    Prometheus text format (``text/plain; version=0.0.4``) on GET /metrics.
    Thread-safe; every scrape also reads archive/session gauges live."""

    HIST_BUCKETS = (0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0,
                    10.0, 30.0, 120.0)

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._counters: Dict[tuple, float] = {}
        self._gauges: Dict[tuple, float] = {}
        self._hist: Dict[str, Dict[str, Any]] = {}

    @staticmethod
    def _key(name: str, labels: Optional[Dict[str, str]]) -> tuple:
        return (name, tuple(sorted((labels or {}).items())))

    def incr(self, name: str, labels: Optional[Dict[str, str]] = None,
             n: float = 1.0) -> None:
        with self._lock:
            k = self._key(name, labels)
            self._counters[k] = self._counters.get(k, 0.0) + n

    def gauge(self, name: str, value: float,
              labels: Optional[Dict[str, str]] = None) -> None:
        with self._lock:
            self._gauges[self._key(name, labels)] = value

    def observe(self, name: str, value: float) -> None:
        with self._lock:
            h = self._hist.setdefault(name, {
                "buckets": self.HIST_BUCKETS,
                "counts": [0] * len(self.HIST_BUCKETS),
                "sum": 0.0, "count": 0})
            for i, le in enumerate(h["buckets"]):
                if value <= le:
                    h["counts"][i] += 1
            h["sum"] += value
            h["count"] += 1

    @staticmethod
    def _fmt(v: float) -> str:
        return str(int(v)) if float(v).is_integer() else repr(round(v, 6))

    @staticmethod
    def _labels_str(labels: tuple) -> str:
        if not labels:
            return ""
        body = ",".join(f'{k}={json.dumps(v)}' for k, v in labels)
        return f"{{{body}}}"

    def render(self) -> str:
        with self._lock:
            counters = dict(self._counters)
            gauges = dict(self._gauges)
            hist = {k: {**v} for k, v in self._hist.items()}
        lines: List[str] = []
        # counters + gauges, grouped by metric name for HELP/TYPE headers
        gauge_names = {name for (name, _labels) in gauges}
        by_name: Dict[str, List[tuple]] = {}
        for (name, labels), v in sorted(counters.items()):
            by_name.setdefault(name, []).append((labels, v))
        for (name, labels), v in sorted(gauges.items()):
            by_name.setdefault(name, []).append((labels, v))
        for name, entries in sorted(by_name.items()):
            lines.append(f"# TYPE {name} "
                         f"{'gauge' if name in gauge_names else 'counter'}")
            for labels, v in entries:
                lines.append(f"{name}{self._labels_str(labels)} {self._fmt(v)}")
        for name in sorted(hist):
            h = hist[name]
            lines.append(f"# TYPE {name} histogram")
            for le, c in zip(h["buckets"], h["counts"]):
                lines.append(f'{name}_bucket{{le="{le}"}} {self._fmt(c)}')
            lines.append(f'{name}_bucket{{le="+Inf"}} {self._fmt(h["count"])}')
            lines.append(f"{name}_sum {self._fmt(h['sum'])}")
            lines.append(f"{name}_count {self._fmt(h['count'])}")
        return "\n".join(lines) + "\n"


def _new_request_id() -> str:
    return f"req_{uuid.uuid4().hex[:12]}"


def apply_retention(archive: Archive, days: float,
                    log=None) -> Optional[Dict[str, Any]]:
    """Retention as code (P1-G4): purge rows older than ``days`` days.

    Called at proxy startup when CS_RETENTION_DAYS > 0; corporate fleets
    then do not depend on individuals remembering to purge. Pin-protected."""
    if days <= 0:
        return None
    from datetime import datetime, timedelta, timezone
    cutoff = (datetime.now(timezone.utc) -
              timedelta(days=days)).isoformat(timespec="seconds")
    res = archive.purge_all(cutoff)
    if log:
        log(dir="retention", retention_days=days, cutoff=cutoff, **res)
    return res


def _metric_route(path: str) -> str:
    """Low-cardinality route label for cs_requests_total."""
    if path in ("/health", "/healthz", "/metrics", "/readyz"):
        return path
    if path.endswith("/messages/count_tokens"):
        return "anthropic_count_tokens"
    if path.endswith(":countTokens"):
        return "gemini_count_tokens"
    for suffix, name in (
            ("/chat/completions", "chat_completions"),
            ("/completions", "completions"),
            ("/responses", "responses"),
            ("/messages", "messages"),
            ("/models", "models")):
        if path.endswith(suffix):
            return name
    if _GEMINI_EP.match(path):
        return "gemini_generate"
    return "other"


class CkProxy:
    def __init__(self, cfg: ProxyConfig) -> None:
        self.cfg = cfg
        self.hub = SessionHub(cfg)
        self.zai = ZaiBackend(cfg) if cfg.backend == "zai" else None
        self.generic = GenericUpstream(cfg)
        self._log_lock = threading.Lock()
        self.started = time.time()
        self.metrics = Metrics()
        self.hub.metrics = self.metrics
        # graceful shutdown bookkeeping (P0-G5)
        self.shutting_down = False
        self._inflight = 0
        self._inflight_cv = threading.Condition()

    # -- graceful shutdown ----------------------------------------------------
    def begin_request(self) -> None:
        with self._inflight_cv:
            self._inflight += 1

    def end_request(self) -> None:
        with self._inflight_cv:
            self._inflight -= 1
            if self._inflight <= 0:
                self._inflight = 0
                self._inflight_cv.notify_all()

    def wait_drain(self, timeout: float) -> int:
        """Wait for in-flight requests to finish; returns the remainder."""
        deadline_guard = max(0.0, timeout)
        with self._inflight_cv:
            self._inflight_cv.wait_for(lambda: self._inflight == 0, deadline_guard)
            return self._inflight

    def flush_all(self) -> int:
        """Flush every session's tracked leftovers into the archive now.

        The graceful-shutdown counterpart of idle_flush(): without this, a
        SIGTERM (docker stop, k8s scale-down) loses the last messages of any
        session quiet for less than CS_IDLE_FLUSH_SECS."""
        with self.hub._registry_lock:
            pending = list(self.hub._last.keys())
        flushed = 0
        for s in pending:
            with self.hub._registry_lock:
                snap = self.hub._last.pop(s, None)
            if snap and snap.get("messages"):
                try:
                    self.hub.ingest(s, snap["messages"])
                    self.hub.archive.log_event(
                        s, "shutdown_flush", detail="graceful shutdown flush")
                    flushed += 1
                except Exception as e:  # noqa: BLE001 — shutdown must not crash
                    self.log(dir="error", session=s, where="shutdown_flush",
                             error=str(e))
        return flushed

    # -- logging ------------------------------------------------------------
    def log(self, **fields: Any) -> None:
        rid = request_id_var.get()
        rec = {"ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
        if rid:
            rec["rid"] = rid
        rec.update(fields)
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

    def readiness(self) -> Tuple[bool, Dict[str, Any]]:
        """P2 /readyz: archive reachable+writable and upstream configured.
        Liveness (/healthz) means the process is up; readiness is the
        orchestrator's traffic gate."""
        detail: Dict[str, Any] = {}
        ok = True
        try:
            self.hub.archive.conn.execute(
                "SELECT 1 FROM sqlite_master LIMIT 1").fetchone()
            detail["archive"] = "ok"
        except Exception as e:  # closed or corrupted db
            detail["archive"] = f"error: {e}"
            ok = False
        db = self.cfg.db_path
        if db and db != ":memory:":
            folder = os.path.dirname(os.path.abspath(db)) or "."
            writable = os.access(folder, os.W_OK) and (
                not os.path.exists(db) or os.access(db, os.W_OK))
            detail["archive_writable"] = bool(writable)
            if not writable:
                ok = False
        if self.cfg.backend == "generic" and not self.cfg.upstream:
            detail["upstream"] = "unconfigured"
            ok = False
        else:
            detail["upstream"] = "configured"
        return ok, detail

    def render_metrics(self) -> str:
        """Prometheus exposition body: counters/histogram + live gauges."""
        with self.hub._registry_lock:
            sessions = len(self.hub._keepers)
        self.metrics.gauge("cs_sessions_active", sessions)
        self.metrics.gauge("cs_uptime_seconds",
                           round(time.time() - self.started, 1))
        try:
            self.metrics.gauge("cs_archive_items", self.hub.archive.count_items())
            self.metrics.gauge("cs_archive_events", self.hub.archive.count_events())
        except Exception as e:  # closed/racing db must not break a scrape
            self.metrics.incr("cs_archive_gauge_errors_total")
            self.log(dir="error", where="metrics_gauge", error=str(e))
        return self.metrics.render()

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
            return 502, {"Content-Type": "application/json"}, _err_body(
                f"contextsweep proxy upstream failure: {e}", CS_ERR_UPSTREAM)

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


class _BodyTooLarge(ValueError):
    """Request body exceeded CS_MAX_BODY_MB (mapped to cs_body_too_large)."""


# Error taxonomy (P2): stable machine-readable codes on every generic
# {"error": {...}} body, so monitoring can alert on classes. Native
# Anthropic/Gemini-shaped upstream errors keep their client-protocol format.
CS_ERR_AUTH = "cs_auth_required"
CS_ERR_BAD_REQUEST = "cs_bad_request"
CS_ERR_BODY_TOO_LARGE = "cs_body_too_large"
CS_ERR_NOT_FOUND = "cs_not_found"
CS_ERR_UPSTREAM = "cs_upstream_error"
CS_ERR_INTERNAL = "cs_internal_error"


def _err_body(message: str, code: str, etype: str = "cs_proxy_error") -> bytes:
    return json.dumps({"error": {"message": message, "type": etype,
                                 "code": code}}).encode()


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

    def _drain(self, length: int, cap: int = 256 * 1024 * 1024) -> None:
        """Consume an oversized declared body so the client can still read
        the 4xx/400 response instead of racing a broken pipe."""
        remaining = min(length, cap)
        while remaining > 0:
            chunk = self.rfile.read(min(remaining, 65536))
            if not chunk:
                break
            remaining -= len(chunk)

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
                    raise _BodyTooLarge("request body exceeds CS_MAX_BODY_MB")
            return bytes(buf)
        length = int(self.headers.get("Content-Length") or 0)
        if length > limit:
            self._drain(length)
            raise _BodyTooLarge("request body exceeds CS_MAX_BODY_MB")
        return self.rfile.read(length) if length else b""

    def _send_json(self, status: int, payload: bytes,
                   extra: Optional[Dict[str, str]] = None) -> None:
        self.send_response(status)
        rid = request_id_var.get()
        if rid:  # correlate client-side logs with proxy logs + archive events
            self.send_header("X-CS-Request-Id", rid)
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
        rid = request_id_var.get()
        if rid:
            self.send_header("X-CS-Request-Id", rid)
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
    def _check_auth(self, path: str) -> bool:
        """Local access control: CS_PROXY_TOKEN gates every route except
        /healthz and /readyz (orchestrator probes cannot carry secrets).
        Token comparison is constant-time."""
        tok = self.proxy.cfg.proxy_token
        if not tok or path in ("/healthz", "/readyz"):
            return True
        incoming = self.headers.get("x-cs-token") or ""
        if not incoming:
            auth = self.headers.get("Authorization") or ""
            if auth.startswith("Bearer "):
                incoming = auth[len("Bearer "):]
        if incoming and hmac.compare_digest(incoming, tok):
            return True
        self.proxy.metrics.incr("cs_auth_failures_total")
        self._send_json(401, _err_body(
            "unauthorized: missing or invalid x-cs-token "
            "header (CS_PROXY_TOKEN is set on this proxy)", CS_ERR_AUTH),
            {"WWW-Authenticate": "Bearer"})
        return False

    def do_GET(self) -> None:
        path = urllib.parse.urlparse(self.path).path
        if not self._check_auth(path):
            return
        request_id_var.set(_new_request_id())
        self.proxy.metrics.incr(
            "cs_requests_total",
            {"method": "GET", "route": _metric_route(path)})
        t0 = time.time()
        try:
            self._get_route(path)
        finally:
            self.proxy.metrics.observe("cs_request_latency_seconds",
                                       time.time() - t0)

    def _get_route(self, path: str) -> None:
        if path == "/metrics":
            self._send_json(200, self.proxy.render_metrics().encode(),
                            {"Content-Type": "text/plain; version=0.0.4"})
        elif path == "/readyz":
            ok, detail = self.proxy.readiness()
            self._send_json(200 if ok else 503, json.dumps(
                {"ready": ok, "service": "contextsweep-proxy",
                 **detail}).encode())
        elif path == "/health" or path == "/healthz":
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
            self._send_json(404, _err_body(f"no route {path}",
                                           CS_ERR_NOT_FOUND))

    def do_OPTIONS(self) -> None:  # CORS preflight (browser-based agents)
        self.send_response(204)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "*")
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_POST(self) -> None:
        path = urllib.parse.urlparse(self.path).path
        if not self._check_auth(path):
            return
        request_id_var.set(_new_request_id())
        self.proxy.begin_request()
        self.proxy.metrics.incr(
            "cs_requests_total",
            {"method": "POST", "route": _metric_route(path)})
        t0 = time.time()
        status: Optional[int] = None
        try:
            status = self._post_route(path)
        finally:
            self.proxy.end_request()
            if status is not None:
                self.proxy.metrics.incr("cs_responses_total",
                                        {"status": str(status)})
            self.proxy.metrics.observe("cs_request_latency_seconds",
                                       time.time() - t0)

    def _post_route(self, path: str) -> Optional[int]:
        try:
            body_bytes = self._read_body()
        except _BodyTooLarge as e:
            self.proxy.metrics.incr("cs_bad_requests_total", {"where": "body"})
            self._send_json(400, _err_body(str(e), CS_ERR_BODY_TOO_LARGE))
            return None
        except (ValueError, OSError) as e:
            self.proxy.metrics.incr("cs_bad_requests_total", {"where": "body"})
            self._send_json(400, _err_body(f"bad request body: {e}",
                                           CS_ERR_BAD_REQUEST))
            return None
        try:
            body = json.loads(body_bytes or b"{}")
        except ValueError:
            self.proxy.metrics.incr("cs_bad_requests_total", {"where": "json"})
            self._send_json(400, _err_body("request body is not JSON",
                                           CS_ERR_BAD_REQUEST))
            return None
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
                return None
            elif path.endswith(":countTokens"):
                # gemini CLI equivalent
                total = estimate_tokens(
                    flatten_system_instruction(body.get("systemInstruction")))
                for c in (body.get("contents") or []):
                    for p in (c.get("parts") or []):
                        if isinstance(p, dict) and p.get("text"):
                            total += estimate_tokens(p["text"])
                self._send_json(200, json.dumps({"totalTokens": total}).encode())
                return None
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
                self.proxy.metrics.incr("cs_responses_total", {"status": "404"})
                self._send_json(404, _err_body(f"no route {path}",
                                               CS_ERR_NOT_FOUND))
                return None
        except (BrokenPipeError, ConnectionResetError):
            raise
        except Exception as e:  # last-resort: tool results must never raise
            self.proxy.log(dir="error", endpoint=path, error=repr(e))
            self.proxy.metrics.incr("cs_responses_total", {"status": "500"})
            self._send_json(500, _err_body(
                f"contextsweep proxy internal error: {e}", CS_ERR_INTERNAL))
            return None
        if isinstance(data, bytes):
            self._send_json(status, data, hdrs)
        else:
            self._send_stream(status, hdrs, data)
        return status


def build_server(cfg: Optional[ProxyConfig] = None) -> Tuple[ThreadingHTTPServer, CkProxy]:
    cfg = cfg or ProxyConfig()
    if cfg.backend == "generic" and not cfg.upstream:
        raise SystemExit("CS_UPSTREAM_BACKEND=generic needs CS_UPSTREAM, e.g. "
                         "https://api.openai.com/v1 (or use CS_UPSTREAM_BACKEND=zai)")
    if not _is_loopback(cfg.host) and not cfg.proxy_token and not cfg.allow_unsafe_bind:
        raise SystemExit(
            f"refusing to bind {cfg.host}: a non-loopback proxy without "
            "CS_PROXY_TOKEN is open to the whole network. Set CS_PROXY_TOKEN "
            "(clients send header 'x-cs-token: <token>'), bind 127.0.0.1, or "
            "set CS_ALLOW_UNSAFE_BIND=1 to accept the risk explicitly.")
    proxy = CkProxy(cfg)
    server = ThreadingHTTPServer((cfg.host, cfg.port), Handler)
    server.daemon_threads = True
    if cfg.tls_cert and cfg.tls_key:  # P2: TLS termination on the listener
        try:
            ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
            ctx.load_cert_chain(cfg.tls_cert, cfg.tls_key)
            server.socket = ctx.wrap_socket(server.socket, server_side=True)
        except (ssl.SSLError, OSError) as e:
            raise SystemExit(f"CS_TLS_CERT/CS_TLS_KEY: {e}")
    elif bool(cfg.tls_cert) != bool(cfg.tls_key):
        raise SystemExit("CS_TLS_CERT and CS_TLS_KEY must be set together")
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
    applied = apply_retention(proxy.hub.archive, cfg.retention_days,
                              log=proxy.log)
    if applied:
        print(f"retention: removed {applied['items']} items / "
              f"{applied['events']} events older than "
              f"{cfg.retention_days} days ({applied['kept_pinned']} pinned kept)",
              file=sys_err, flush=True)
    proxy.log(dir="startup", service="contextsweep-proxy", version=__version__,
              backend=cfg.backend, upstream=cfg.upstream or "(zai sdk)",
              db=cfg.db_path, session_default=cfg.session,
              listen=f"{cfg.host}:{cfg.port}",
              auth=("token" if cfg.proxy_token else "open"),
              unsafe_bind=not _is_loopback(cfg.host) and not cfg.proxy_token,
              tls=bool(cfg.tls_cert and cfg.tls_key),
              config_file=cfg.config_file or "(env only)",
              max_context_tokens=cfg.policy_env["max_context_tokens"],
              curation_mode=cfg.policy_env["curation_mode"],
              idle_flush_secs=cfg.idle_flush_secs)
    print(f"contextsweep-proxy v{__version__} listening on http://{cfg.host}:{cfg.port} "
          f"(backend={cfg.backend}, db={cfg.db_path}) — agents point here, "
          f"prepare() runs on every request.", file=sys_err, flush=True)

    # graceful shutdown (P0-G5): SIGTERM/SIGINT stop the accept loop from a
    # side thread (server.shutdown() deadlocks when called from the
    # serve_forever thread), then in-flight requests drain, every session's
    # tracked leftovers are flushed into the archive, and the database closes
    # cleanly — docker stop / k8s scale-down lose nothing.
    stop_signal: Dict[str, Optional[str]] = {"name": None}

    def _handle_stop(signum, frame) -> None:
        stop_signal["name"] = signal.Signals(signum).name
        threading.Thread(target=server.shutdown, daemon=True).start()

    for sig in ("SIGTERM", "SIGHUP"):
        if hasattr(signal, sig):
            try:
                signal.signal(getattr(signal, sig), _handle_stop)
            except (ValueError, OSError):  # not the main thread / unsupported
                pass
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        stop_signal["name"] = "SIGINT"
    remaining = proxy.wait_drain(cfg.drain_timeout)
    flushed = proxy.flush_all()
    proxy.log(dir="shutdown", signal=stop_signal["name"],
              drained_inflight=remaining, sessions_flushed=flushed,
              uptime_secs=round(time.time() - proxy.started, 1))
    if remaining:
        print(f"shutdown: {remaining} request(s) still in flight after "
              f"{cfg.drain_timeout}s drain window", file=sys_err, flush=True)
    proxy.hub.archive.close()


if __name__ == "__main__":
    main()
