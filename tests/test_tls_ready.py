"""P2 hardening tests: TLS listener, /readyz readiness split, error taxonomy."""
from __future__ import annotations

import json
import shutil
import ssl
import subprocess
import threading
import urllib.error
import urllib.request

import pytest

from contextsweep.proxy import ProxyConfig, build_server

from conftest import _post_json  # plain helper; run_proxy is a fixture


def _get(url: str, token: str = None):
    req = urllib.request.Request(url)
    if token:
        req.add_header("x-cs-token", token)
    try:
        with urllib.request.urlopen(req, timeout=5) as r:
            return r.status, dict(r.headers), r.read()
    except urllib.error.HTTPError as e:
        return e.code, dict(e.headers), e.read()


# ------------------------------------------------------------------- /readyz
def test_readyz_ready(run_proxy):
    base, cfg, proxy = run_proxy()
    st, _, body = _get(base + "/readyz")
    assert st == 200
    data = json.loads(body)
    assert data["ready"] is True
    assert data["archive"] == "ok"
    assert data["upstream"] == "configured"
    assert data["archive_writable"] is True


def test_readyz_not_ready_when_archive_closed(run_proxy):
    base, cfg, proxy = run_proxy()
    proxy.hub.archive.close()
    st, _, body = _get(base + "/readyz")
    assert st == 503
    data = json.loads(body)
    assert data["ready"] is False
    assert data["archive"].startswith("error:")


def test_readyz_open_without_token(tmp_path, fake_upstream):
    cfg = ProxyConfig()
    cfg.host = "127.0.0.1"
    cfg.port = 0
    cfg.db_path = str(tmp_path / "r.db")
    cfg.backend = "generic"
    cfg.upstream = fake_upstream
    cfg.proxy_token = "secret"
    server, proxy = build_server(cfg)
    th = threading.Thread(target=server.serve_forever, daemon=True)
    th.start()
    try:
        st, _, body = _get(f"http://127.0.0.1:{server.server_address[1]}/readyz")
        assert st == 200  # probes carry no secrets; /readyz stays open
        st2, _, _ = _get(f"http://127.0.0.1:{server.server_address[1]}/readyz",
                         token="secret")
        assert st2 == 200
    finally:
        server.shutdown()
        server.server_close()


# ------------------------------------------------------------ error taxonomy
def test_error_codes(run_proxy):
    base, cfg, proxy = run_proxy()
    # bad JSON -> cs_bad_request
    req = urllib.request.Request(
        base + "/v1/chat/completions", data=b"{not json",
        headers={"Content-Type": "application/json"})
    try:
        urllib.request.urlopen(req, timeout=5)
        raise AssertionError("expected 400")
    except urllib.error.HTTPError as e:
        assert json.loads(e.read())["error"]["code"] == "cs_bad_request"
    # unknown route -> cs_not_found
    st, _, body = _get(base + "/definitely/not/here")
    assert st == 404
    assert json.loads(body)["error"]["code"] == "cs_not_found"
    # upstream failure (dead port) -> cs_upstream_error
    cfg.upstream = "http://127.0.0.1:1"
    st, body = _post_json(base + "/v1/chat/completions",
                          {"model": "m", "messages": [{"role": "user",
                                                       "content": "hi"}]})
    assert st == 502
    assert json.loads(body)["error"]["code"] == "cs_upstream_error"


def test_body_too_large_code(tmp_path, fake_upstream):
    cfg = ProxyConfig()
    cfg.host = "127.0.0.1"
    cfg.port = 0
    cfg.db_path = str(tmp_path / "b.db")
    cfg.backend = "generic"
    cfg.upstream = fake_upstream
    cfg.max_body_mb = 1
    server, proxy = build_server(cfg)
    th = threading.Thread(target=server.serve_forever, daemon=True)
    th.start()
    try:
        base = f"http://127.0.0.1:{server.server_address[1]}"
        st, body = _post_json(base + "/v1/chat/completions",
                              {"model": "m",
                               "messages": [{"role": "user",
                                             "content": "x" * (2 * 1024 * 1024)}]})
        assert st == 400
        assert json.loads(body)["error"]["code"] == "cs_body_too_large"
    finally:
        server.shutdown()
        server.server_close()


def test_auth_error_code():
    from contextsweep.proxy import CS_ERR_AUTH, _err_body
    body = json.loads(_err_body("nope", CS_ERR_AUTH))
    assert body["error"]["code"] == "cs_auth_required"
    assert body["error"]["type"] == "cs_proxy_error"


# ----------------------------------------------------------------- TLS
@pytest.mark.skipif(shutil.which("openssl") is None,
                    reason="openssl needed to mint a test certificate")
def test_tls_listener(tmp_path):
    """Self-signed cert -> proxy serves https; plain http must fail."""
    cert = str(tmp_path / "cert.pem")
    key = str(tmp_path / "key.pem")
    subprocess.run(["openssl", "req", "-x509", "-newkey", "rsa:2048",
                    "-keyout", key, "-out", cert, "-days", "1",
                    "-nodes", "-subj", "/CN=localhost"],
                   check=True, capture_output=True)
    cfg = ProxyConfig()
    cfg.host = "127.0.0.1"
    cfg.port = 0
    cfg.db_path = str(tmp_path / "t.db")
    cfg.backend = "generic"
    cfg.upstream = "http://127.0.0.1:1"
    cfg.tls_cert = cert
    cfg.tls_key = key
    server, proxy = build_server(cfg)
    th = threading.Thread(target=server.serve_forever, daemon=True)
    th.start()
    try:
        port = server.server_address[1]
        sctx = ssl.create_default_context()
        sctx.check_hostname = False
        sctx.verify_mode = ssl.CERT_NONE
        with urllib.request.urlopen(f"https://127.0.0.1:{port}/healthz",
                                    context=sctx, timeout=5) as r:
            assert r.status == 200
            body = r.read()
        assert json.loads(body)["service"] == "contextsweep-proxy"
        # plain http against a TLS socket must not succeed
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/healthz",
                                   timeout=3)
            raise AssertionError("plain http must not work on a TLS listener")
        except (urllib.error.URLError, ssl.SSLError, ConnectionError, OSError):
            pass
    finally:
        server.shutdown()
        server.server_close()
