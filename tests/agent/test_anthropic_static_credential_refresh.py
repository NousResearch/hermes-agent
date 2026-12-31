"""A pre-request OAuth refresh must not replace an explicitly selected API key.

The provider pool can select a Console key while the legacy token resolver
finds a Claude Code login. Keep the selected billing route across requests,
compression and fallback snapshots; real OAuth sessions must still rotate.
"""

from __future__ import annotations

import json
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from agent.anthropic_credentials import _is_oauth_token
from run_agent import AIAgent


MODEL = "claude-opus-5-5"
OAUTH_OLD = "sk-ant-oat01-" + "fixture-old-not-a-secret"
OAUTH_NEW = "sk-ant-oat01-" + "fixture-new-not-a-secret"


def _agent(key, *, base_url="https://api.anthropic.com"):
    agent = AIAgent.__new__(AIAgent)
    agent.provider = "anthropic"
    agent.model = MODEL
    agent.api_mode = "anthropic_messages"
    agent.base_url = agent._anthropic_base_url = base_url
    agent.api_key = agent._anthropic_api_key = key
    agent._is_anthropic_oauth = isinstance(key, str) and _is_oauth_token(key)
    agent._anthropic_client = MagicMock()
    agent.context_compressor = SimpleNamespace(api_key=key)
    agent._primary_runtime = {
        "api_key": key, "anthropic_api_key": key, "compressor_api_key": key,
        "is_anthropic_oauth": agent._is_anthropic_oauth,
    }
    agent._oauth_1m_beta_disabled = False
    return agent


@pytest.mark.parametrize("family", ["api03", "usr01", "svc01", "admin01"])
@pytest.mark.parametrize("replacement", [OAUTH_NEW, "unrelated-static-fixture"])
def test_static_console_key_is_not_replaced(monkeypatch, family, replacement):
    key = "sk-ant-" + family + "-fixture-not-a-secret"
    agent = _agent(key)
    original_client = agent._anthropic_client
    snapshot = dict(agent._primary_runtime)
    resolver = MagicMock(return_value=replacement)
    monkeypatch.setattr("agent.anthropic_credentials.resolve_anthropic_token", resolver)
    builder = MagicMock()
    monkeypatch.setattr(agent, "_build_direct_anthropic_client", builder)

    assert agent._try_refresh_anthropic_client_credentials() is False

    assert agent.api_key == agent._anthropic_api_key == key
    assert agent.context_compressor.api_key == key
    assert agent._primary_runtime == snapshot
    assert agent._anthropic_client is original_client
    assert agent._is_anthropic_oauth is False
    builder.assert_not_called()
    original_client.close.assert_not_called()


@pytest.mark.parametrize("base_url", ["", "https://api.claude.com", "https://proxy.example/anthropic"])
def test_static_key_is_preserved_even_with_stale_oauth_flag(monkeypatch, base_url):
    key = "sk-ant-api03-" + "fixture-selected"
    agent = _agent(key, base_url=base_url)
    agent._is_anthropic_oauth = True
    resolver = MagicMock(return_value=OAUTH_NEW)
    monkeypatch.setattr("agent.anthropic_credentials.resolve_anthropic_token", resolver)

    assert agent._try_refresh_anthropic_client_credentials() is False
    assert agent.api_key == agent._anthropic_api_key == key


def test_static_console_key_follows_console_rotation(monkeypatch):
    # 1.0.2 port: an ANTHROPIC_API_KEY rotation (Console key to Console key) is still adopted.
    old, new = "sk-ant-" + "api03-fixture-old", "sk-ant-" + "api03-fixture-new"
    agent = _agent(old)
    monkeypatch.setattr("agent.anthropic_credentials.resolve_anthropic_token", lambda **_: new)
    monkeypatch.setattr(agent, "_build_direct_anthropic_client", lambda *_: MagicMock())
    assert agent._try_refresh_anthropic_client_credentials() is True
    assert agent.api_key == agent._anthropic_api_key == new
    assert agent._is_anthropic_oauth is False


def test_callable_key_source_is_preserved_without_materializing(monkeypatch):
    source = MagicMock(return_value="fixture-command-key")
    agent = _agent(source)
    resolver = MagicMock(return_value=OAUTH_NEW)
    monkeypatch.setattr("agent.anthropic_credentials.resolve_anthropic_token", resolver)

    assert agent._try_refresh_anthropic_client_credentials() is False
    assert agent.api_key is source
    assert agent._anthropic_api_key is source
    source.assert_not_called()
    resolver.assert_not_called()


def test_oauth_refresh_still_updates_all_key_holders(monkeypatch):
    agent = _agent(OAUTH_OLD)
    old_client = agent._anthropic_client
    new_client = MagicMock()
    monkeypatch.setattr("agent.anthropic_credentials.resolve_anthropic_token", lambda **_: OAUTH_NEW)
    monkeypatch.setattr(agent, "_build_direct_anthropic_client", lambda *_: new_client)

    assert agent._try_refresh_anthropic_client_credentials() is True
    assert agent.api_key == agent._anthropic_api_key == agent.context_compressor.api_key == OAUTH_NEW
    assert agent._primary_runtime == {
        "api_key": OAUTH_NEW, "anthropic_api_key": OAUTH_NEW,
        "compressor_api_key": OAUTH_NEW, "is_anthropic_oauth": True,
    }
    assert agent._anthropic_client is new_client
    assert agent._is_anthropic_oauth is True
    old_client.close.assert_called_once()


def test_pooled_console_key_reaches_wire_despite_oauth_environment(tmp_path, monkeypatch):
    """Real pool resolver, refresh, request client and SDK; only HTTP transport is fake."""
    import anthropic
    import httpx

    from agent.anthropic_credentials import resolve_anthropic_token
    from hermes_cli.runtime_provider import resolve_runtime_provider

    home = tmp_path / "hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr("pathlib.Path.home", lambda: tmp_path)
    monkeypatch.setenv("CLAUDE_CODE_OAUTH_TOKEN", OAUTH_OLD)
    for name in ("ANTHROPIC_TOKEN", "ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "CLAUDE_CONFIG_DIR"):
        monkeypatch.delenv(name, raising=False)
    key = "sk-ant-api03-" + "fixture-pool-selected"
    (home / "config.yaml").write_text("model:\n  provider: anthropic\n", encoding="utf-8")
    (home / "auth.json").write_text(json.dumps({
        "version": 1, "providers": {}, "credential_pool": {"anthropic": [{
            "id": "fixture-console", "label": "console", "auth_type": "api_key",
            "priority": 0, "source": "manual", "access_token": key,
        }]},
    }), encoding="utf-8")
    runtime = resolve_runtime_provider(requested="anthropic", target_model=MODEL)
    assert runtime["api_key"] == key
    assert resolve_anthropic_token(model=MODEL) == OAUTH_OLD
    agent = _agent(runtime["api_key"])
    seen = []

    def handle(request):
        seen.append(request)
        return httpx.Response(200, json={
            "id": "fixture-message", "type": "message", "role": "assistant", "model": MODEL,
            "content": [{"type": "text", "text": "OK"}], "stop_reason": "end_turn",
            "usage": {"input_tokens": 1, "output_tokens": 1},
        })

    constructor = anthropic.Anthropic

    def local_client(**kwargs):
        return constructor(http_client=httpx.Client(transport=httpx.MockTransport(handle)), **kwargs)

    monkeypatch.setattr(anthropic, "Anthropic", local_client)
    client = agent._create_request_anthropic_client(reason="static-key-regression")
    try:
        response = client.messages.create(model=MODEL, max_tokens=1,
                                          messages=[{"role": "user", "content": "test"}])
        assert response.content[0].text == "OK"
        assert len(seen) == 1
        assert seen[0].headers["x-api-key"] == key
        assert "authorization" not in seen[0].headers
        assert "x-app" not in seen[0].headers
        assert "oauth" not in seen[0].headers.get("anthropic-beta", "")
        assert agent.api_key == agent._anthropic_api_key == key
        assert agent.context_compressor.api_key == key
    finally:
        client.close()
