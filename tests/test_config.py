"""CS_CONFIG_FILE tests (P1-G5): JSON config keyed by env-var names,
defaults < file < env precedence, unknown keys refused."""
from __future__ import annotations

import json

import pytest

from contextsweep.proxy import ProxyConfig


def _cfg(monkeypatch, tmp_path, data, extra_env=None):
    f = tmp_path / "cfg.json"
    f.write_text(json.dumps(data), encoding="utf-8")
    monkeypatch.setenv("CS_CONFIG_FILE", str(f))
    for k, v in (extra_env or {}).items():
        monkeypatch.setenv(k, v)
    return ProxyConfig()


def test_config_file_basic(monkeypatch, tmp_path):
    cfg = _cfg(monkeypatch, tmp_path, {"CS_MAX_BODY_MB": 8,
                                       "CS_HOST": "127.0.0.2",
                                       "CS_MODELS": "alpha,beta"})
    monkeypatch.delenv("CS_HOST", raising=False)
    assert cfg.max_body_mb == 8
    assert cfg.host == "127.0.0.2"
    assert cfg.models == ["alpha", "beta"]


def test_env_wins_over_file(monkeypatch, tmp_path):
    monkeypatch.setenv("CS_MAX_BODY_MB", "16")
    cfg = _cfg(monkeypatch, tmp_path, {"CS_MAX_BODY_MB": 8})
    assert cfg.max_body_mb == 16


def test_defaults_when_file_absent_keys(monkeypatch, tmp_path):
    cfg = _cfg(monkeypatch, tmp_path, {"CS_MODELS": "only-one"})
    assert cfg.max_body_mb == 64
    assert cfg.host == "127.0.0.1"


def test_json_bool_in_file(monkeypatch, tmp_path):
    cfg = _cfg(monkeypatch, tmp_path, {"CS_UPSTREAM_AIMD": True})
    assert cfg.aimd is True


def test_policy_keys_flow(monkeypatch, tmp_path):
    cfg = _cfg(monkeypatch, tmp_path, {"CS_MAX_CONTEXT_TOKENS": 12345})
    assert cfg.policy_env["max_context_tokens"] == 12345
    assert cfg.policy().max_context_tokens == 12345


def test_unknown_key_refused(monkeypatch, tmp_path):
    with pytest.raises(SystemExit, match="CS_MAX_CONTET_TOKENS"):
        _cfg(monkeypatch, tmp_path, {"CS_MAX_CONTET_TOKENS": 99})


def test_bad_json_refused(monkeypatch, tmp_path):
    f = tmp_path / "bad.json"
    f.write_text("{not json", encoding="utf-8")
    monkeypatch.setenv("CS_CONFIG_FILE", str(f))
    with pytest.raises(SystemExit):
        ProxyConfig()


def test_non_object_refused(monkeypatch, tmp_path):
    with pytest.raises(SystemExit, match="JSON object"):
        _cfg(monkeypatch, tmp_path, [1, 2, 3])


def test_missing_file_refused(monkeypatch, tmp_path):
    monkeypatch.setenv("CS_CONFIG_FILE", str(tmp_path / "nope.json"))
    with pytest.raises(SystemExit):
        ProxyConfig()
