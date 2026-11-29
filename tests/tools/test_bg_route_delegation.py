"""/bg route override: ``delegation.model`` beats the session model.

Contract: bg_route_from_delegation returns the session pair untouched when no
delegation route is configured; swaps the model on the session endpoint when
only delegation.model is set; and builds a full route when an explicit
delegation provider/base_url is set. Failures never raise — a /bg must start.
"""

from __future__ import annotations

import pytest

from tools.delegate_tool_config import bg_route_from_delegation

SESSION_RT = {
    "api_key": "sess-key", "base_url": "https://example.test/v1",
    "provider": "custom:sess", "api_mode": "chat_completions",
    "max_tokens": 4096,
}


def test_no_delegation_model_keeps_session_route():
    model, rt = bg_route_from_delegation("qwen3.8-max", dict(SESSION_RT), delegation_cfg={})
    assert model == "qwen3.8-max"
    assert rt["api_key"] == "sess-key"


def test_delegation_model_only_swaps_model_on_session_endpoint():
    cfg = {"model": "qwen3.8-flash"}
    model, rt = bg_route_from_delegation("qwen3.8-max", dict(SESSION_RT), delegation_cfg=cfg)
    assert model == "qwen3.8-flash"
    # Same endpoint/credentials: only the model changed.
    assert rt["api_key"] == "sess-key" and rt["base_url"] == "https://example.test/v1"
    assert rt["provider"] == "custom:sess"


def test_session_runtime_not_mutated():
    original = dict(SESSION_RT)
    bg_route_from_delegation("qwen3.8-max", original, delegation_cfg={"model": "qwen3.8-flash"})
    assert original == SESSION_RT


def test_explicit_delegation_endpoint_resolves_full_bundle(monkeypatch):
    cfg = {"model": "child-model", "base_url": "https://child.test/v1", "api_key": "child-key"}
    model, rt = bg_route_from_delegation("sess-model", dict(SESSION_RT), delegation_cfg=cfg)
    assert model == "child-model"
    assert rt["api_key"] == "child-key"
    assert rt["base_url"] == "https://child.test/v1"
    assert rt["api_mode"] == "chat_completions"
    # Non-route keys survive from the session runtime.
    assert rt["max_tokens"] == 4096


def test_resolution_failure_falls_back_to_session_route(monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("provider down")

    monkeypatch.setattr("tools.delegate_tool_config._resolve_delegation_credentials", boom)
    cfg = {"model": "child-model", "base_url": "https://child.test/v1"}
    model, rt = bg_route_from_delegation("sess-model", dict(SESSION_RT), delegation_cfg=cfg)
    assert model == "sess-model"
    assert rt["api_key"] == "sess-key"


def test_reads_real_config_when_cfg_not_passed(tmp_path, monkeypatch):
    """No explicit cfg: reads the live delegation section through _load_config."""
    monkeypatch.setattr("tools.delegate_tool_config._load_config", lambda: {"model": "from-config"})
    model, _ = bg_route_from_delegation("sess-model", dict(SESSION_RT))
    assert model == "from-config"
