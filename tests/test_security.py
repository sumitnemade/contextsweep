"""Enterprise-hardening tests: local access control, safe-bind enforcement.

P0-G1 of the enterprise-readiness roadmap: CS_PROXY_TOKEN auth on every
route (except /healthz liveness) and refusal of non-loopback binds without
a token.
"""
from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request

import pytest

from contextsweep.proxy import ProxyConfig, _is_loopback, build_server


def _get(url: str, token: str = None):
    req = urllib.request.Request(url)
    if token:
        req.add_header("x-cs-token", token)
    try:
        with urllib.request.urlopen(req, timeout=5) as r:
            return r.status, dict(r.headers), r.read()
    except urllib.error.HTTPError as e:
        return e.code, dict(e.headers), e.read()


def _post_json(url: str, payload: dict, token: str = None):
    data = json.dumps(payload).encode()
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
def token_proxy(fake_upstream, tmp_path):
    """Proxy started with a token on loopback; yields (base_url, token, server, cfg)."""
    cfg = ProxyConfig()
    cfg.host = "127.0.0.1"
    cfg.port = 0
    cfg.db_path = str(tmp_path / "tok.db")
    cfg.backend = "generic"
    cfg.upstream = fake_upstream
    cfg.proxy_token = "s3cret-token"
    server, proxy = build_server(cfg)
    th = threading.Thread(target=server.serve_forever, daemon=True)
    th.start()
    yield f"http://127.0.0.1:{server.server_address[1]}", cfg.proxy_token, server, cfg
    server.shutdown()
    server.server_close()


# ------------------------------------------------------------ _is_loopback
def test_is_loopback_true():
    for host in ("127.0.0.1", "localhost", "::1", "[::1]"):
        assert _is_loopback(host) is True


def test_is_loopback_false():
    for host in ("0.0.0.0", "192.168.1.5", "10.0.0.2", "example.com", ""):
        assert _is_loopback(host) is False


# ------------------------------------------------------------ token gating
def test_health_requires_token(token_proxy):
    base, tok, _, _ = token_proxy
    status, hdrs, body = _get(base + "/health")
    assert status == 401
    assert b"x-cs-token" in body  # the error explains the fix
    assert hdrs.get("WWW-Authenticate") == "Bearer"


def test_health_with_token_ok(token_proxy):
    base, tok, _, _ = token_proxy
    status, _, body = _get(base + "/health", token=tok)
    assert status == 200
    assert json.loads(body)["service"] == "contextsweep-proxy"


def test_healthz_liveness_is_open(token_proxy):
    base, tok, _, _ = token_proxy
    status, _, _ = _get(base + "/healthz")  # no token: orchestrator probes
    assert status == 200


def test_token_via_bearer_header(token_proxy):
    base, tok, _, _ = token_proxy
    req = urllib.request.Request(base + "/health",
                                 headers={"Authorization": f"Bearer {tok}"})
    with urllib.request.urlopen(req, timeout=5) as r:
        assert r.status == 200


def test_wrong_token_rejected(token_proxy):
    base, tok, _, _ = token_proxy
    status, _, _ = _get(base + "/health", token="wrong-token")
    assert status == 401


def test_chat_needs_token(token_proxy):
    base, tok, _, _ = token_proxy
    payload = {"model": "m", "messages": [{"role": "user", "content": "hi"}]}
    status, body = _post_json(base + "/v1/chat/completions", payload)
    assert status == 401
    status, body = _post_json(base + "/v1/chat/completions", payload, token=tok)
    assert status == 200


# ------------------------------------------------------- safe-bind refusal
def _cfg_for(host, **over):
    cfg = ProxyConfig()
    cfg.host = host
    cfg.port = 0
    cfg.db_path = ":memory:"
    cfg.backend = "generic"
    cfg.upstream = "http://127.0.0.1:1"
    for k, v in over.items():
        setattr(cfg, k, v)
    return cfg


def test_non_loopback_without_token_refused():
    with pytest.raises(SystemExit, match="CS_PROXY_TOKEN"):
        build_server(_cfg_for("0.0.0.0"))


def test_non_loopback_with_token_ok():
    server, proxy = build_server(_cfg_for("0.0.0.0", proxy_token="t"))
    try:
        assert server.server_address[1] > 0
    finally:
        server.server_close()


def test_non_loopback_with_allow_unsafe_bind_ok():
    server, proxy = build_server(_cfg_for("0.0.0.0", allow_unsafe_bind=True))
    try:
        assert server.server_address[1] > 0
    finally:
        server.server_close()


def test_loopback_without_token_still_ok():
    server, proxy = build_server(_cfg_for("127.0.0.1"))
    try:
        assert server.server_address[1] > 0
    finally:
        server.server_close()
