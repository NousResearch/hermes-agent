"""Restoring the primary runtime after a fallback turn keeps the credential resolution chose.

Native ``anthropic`` on a ``model.base_url`` gateway that a ``providers:`` entry owns and gives its
own key: resolution sends that key and attaches no pool (``_owned_url_credential``: the built-in's
pool rows are another account's). The restore must not re-attach the built-in's pool and swap in
its Claude Code login row, which records no address and so passes the endpoint check.

Real pool: the test's HERMES_HOME holds config.yaml and auth.json, and a temporary
CLAUDE_CONFIG_DIR holds the Claude Code login that ``load_pool("anthropic")`` seeds.
"""

from __future__ import annotations

import json
from unittest.mock import MagicMock, patch

import pytest

from agent.credential_pool import CredentialPool, load_pool
from hermes_cli import runtime_provider as rp

GW_URL = "https://gw.example.test/anthropic"
ENTRY_KEY = "gw-entry-key-0123456789"
OAUTH_TOKEN = "sk-ant-" + "oat01-" + "c" * 24  # concatenated: push protection rejects token-shaped literals


@pytest.fixture
def home(tmp_path, monkeypatch):
    from hermes_constants import get_hermes_home
    for name in ("ANTHROPIC_API_KEY", "ANTHROPIC_TOKEN", "CLAUDE_CODE_OAUTH_TOKEN", "AZURE_ANTHROPIC_KEY",
                 "ANTHROPIC_BASE_URL"):
        monkeypatch.delenv(name, raising=False)
    claude_dir = tmp_path / "claude"
    claude_dir.mkdir()
    (claude_dir / ".credentials.json").write_text(json.dumps({"claudeAiOauth": {
        "accessToken": OAUTH_TOKEN, "refreshToken": "r", "expiresAt": 4102444800000}}))
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(claude_dir))
    return get_hermes_home()


def _write_home(home, providers):
    cfg = {"model": {"provider": "anthropic", "default": "claude-x", "base_url": GW_URL}, "providers": providers}
    (home / "config.yaml").write_text(json.dumps(cfg))  # JSON is YAML
    (home / "auth.json").write_text(json.dumps({"version": 1, "credential_pool": {"anthropic": []}}))


def _agent_after_fallback(runtime, fallback_pool):
    """A live agent built from ``runtime`` that then fell back onto a route holding ``fallback_pool``."""
    from run_agent import AIAgent
    with (
        patch("tools.schemas.get_tool_definitions", return_value=[]),
        patch("tools.schemas.check_toolset_requirements", return_value={}),
        patch("agent.process_bootstrap.OpenAI"),
        patch("agent.compaction.context_compressor.get_model_context_length", return_value=200_000),
        patch("agent.anthropic_adapter.build_anthropic_client", return_value=MagicMock()),
    ):
        agent = AIAgent(api_key=runtime["api_key"], base_url=runtime["base_url"], provider=runtime["provider"],
                        api_mode=runtime["api_mode"], model="claude-x", credential_pool=runtime.get("credential_pool"),
                        quiet_mode=True, skip_context_files=True, skip_memory=True)
    agent._fallback_activated, agent._fallback_index = True, 1
    agent._credential_pool = fallback_pool
    return agent


def _fallback_pools():
    """A cross-provider fallback's pool, and a same-provider (anthropic) fallback's whole pool."""
    return {"cross-provider": CredentialPool("openrouter", []), "same-provider": load_pool("anthropic")}


@pytest.mark.parametrize("fallback", ["cross-provider", "same-provider"])
def test_restore_keeps_the_owning_entry_key_on_its_gateway(home, fallback):
    _write_home(home, {"mygw": {"base_url": GW_URL, "api_key": ENTRY_KEY}})
    runtime = rp.resolve_runtime_provider(requested="anthropic")
    assert (runtime["api_key"], runtime["base_url"], runtime.get("credential_pool")) == (ENTRY_KEY, GW_URL, None)
    agent = _agent_after_fallback(runtime, _fallback_pools()[fallback])

    built = MagicMock(return_value=MagicMock())
    with patch("agent.anthropic_adapter.build_anthropic_client", built):
        assert agent._restore_primary_runtime() is True

    assert (agent.api_key, agent.base_url) == (ENTRY_KEY, GW_URL)
    assert agent._credential_pool is None
    assert all(OAUTH_TOKEN not in (c.args + tuple(c.kwargs.values())) for c in built.call_args_list)


def test_restore_keeps_entry_key_on_environment_openrouter_mirror(home, monkeypatch):
    mirror = "https://mirror.example.test/v1"
    monkeypatch.delenv("CUSTOM_BASE_URL", raising=False)
    monkeypatch.setenv("OPENROUTER_BASE_URL", mirror)
    cfg = {"model": {"provider": "openrouter", "default": "claude-x"},
           "providers": {"mirror": {"base_url": mirror, "api_key": ENTRY_KEY}}}
    row = {"id": "other", "label": "other", "auth_type": "api_key", "priority": 0,
           "source": "manual", "access_token": "other-account-key", "base_url": mirror}
    (home / "config.yaml").write_text(json.dumps(cfg))
    (home / "auth.json").write_text(json.dumps({"version": 1, "credential_pool": {"openrouter": [row]}}))
    runtime = rp.resolve_runtime_provider(requested="openrouter")
    assert (runtime["api_key"], runtime["base_url"], runtime.get("credential_pool")) == (ENTRY_KEY, mirror, None)
    agent = _agent_after_fallback(runtime, CredentialPool("anthropic", []))

    with patch("agent.process_bootstrap.OpenAI"):
        assert agent._restore_primary_runtime() is True

    assert (agent.api_key, agent.base_url) == (ENTRY_KEY, mirror)
    assert agent._credential_pool is None


def test_restore_still_reselects_from_the_pool_when_no_entry_declares_a_key(home):
    """Control: with no owning credential, resolution uses the pool on the gateway, and so does the restore."""
    _write_home(home, {})
    runtime = rp.resolve_runtime_provider(requested="anthropic")
    assert (runtime["api_key"], runtime["base_url"]) == (OAUTH_TOKEN, GW_URL)
    agent = _agent_after_fallback(runtime, CredentialPool("openrouter", []))

    with patch("agent.anthropic_adapter.build_anthropic_client", return_value=MagicMock()):
        assert agent._restore_primary_runtime() is True

    assert (agent.api_key, agent.base_url) == (OAUTH_TOKEN, GW_URL)
    assert agent._credential_pool is not None and agent._credential_pool.provider == "anthropic"
