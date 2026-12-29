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


@pytest.fixture
def credential_home(tmp_path, monkeypatch):
    """Empty Hermes home and Claude Code config dir, no Anthropic variables."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "hermes"))
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(tmp_path / "claude"))
    for folder in ("hermes", "claude"):
        (tmp_path / folder).mkdir()
    for name in ("ANTHROPIC_TOKEN", "ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "CLAUDE_CODE_OAUTH_TOKEN"):
        monkeypatch.delenv(name, raising=False)
    return tmp_path


CONSOLE_OLD = "sk-ant-" + "api03-fixture-old"
CONSOLE_NEW = "sk-ant-" + "api03-fixture-new"
PROXY = "https://proxy.example/anthropic"


@pytest.mark.parametrize("base_url, oauth_variable, followed", [
    ("https://api.anthropic.com", None, True),
    ("https://api.anthropic.com", "CLAUDE_CODE_OAUTH_TOKEN", True),
    ("https://api.anthropic.com", "ANTHROPIC_TOKEN", True),
    (PROXY, None, True),
    (PROXY, "CLAUDE_CODE_OAUTH_TOKEN", False),  # a proxy is sent no key the resolver would not have picked
])
def test_static_console_key_follows_console_rotation(credential_home, monkeypatch, base_url, oauth_variable, followed):
    """An ANTHROPIC_API_KEY rotation is adopted, also when an OAuth variable outranks it in the resolver."""
    agent = _agent(CONSOLE_OLD, base_url=base_url)
    monkeypatch.setenv("ANTHROPIC_API_KEY", CONSOLE_NEW)
    if oauth_variable:
        monkeypatch.setenv(oauth_variable, OAUTH_OLD)
    monkeypatch.setattr(agent, "_build_direct_anthropic_client", lambda *_: MagicMock())

    assert agent._try_refresh_anthropic_client_credentials() is followed

    expected = CONSOLE_NEW if followed else CONSOLE_OLD
    assert agent.api_key == agent._anthropic_api_key == agent.context_compressor.api_key == expected
    assert set(agent._primary_runtime.values()) == {expected, False}
    assert agent._is_anthropic_oauth is False


def test_static_console_key_does_not_follow_to_a_key_in_cooldown(credential_home, monkeypatch):
    from agent.credential_pool import load_pool
    (credential_home / "hermes" / "auth.json").write_text(json.dumps({"credential_pool": {"anthropic": [{
        "id": "seat", "label": "seat", "auth_type": "api_key", "priority": 0,
        "source": "manual", "access_token": CONSOLE_NEW,
    }]}}), encoding="utf-8")
    load_pool("anthropic").mark_exhausted_and_rotate(
        status_code=429, error_context={"message": "rate limit"}, api_key_hint=CONSOLE_NEW,
        failure_reason="rate_limit", model=MODEL)
    agent = _agent(CONSOLE_OLD)
    monkeypatch.setenv("ANTHROPIC_API_KEY", CONSOLE_NEW)
    assert agent._try_refresh_anthropic_client_credentials() is False
    assert agent.api_key == agent._anthropic_api_key == CONSOLE_OLD


@pytest.mark.parametrize("oauth_variable", [None, "CLAUDE_CODE_OAUTH_TOKEN"])
def test_static_key_session_never_renews_the_claude_code_login(credential_home, monkeypatch, oauth_variable):
    """An expired login on disk stays as it is, before a request and after a 401."""
    login = credential_home / "claude" / ".credentials.json"
    login.write_text(json.dumps({"claudeAiOauth": {
        "accessToken": OAUTH_OLD, "refreshToken": "fixture-refresh", "expiresAt": 1}}), encoding="utf-8")
    before = login.read_bytes()
    if oauth_variable:
        monkeypatch.setenv(oauth_variable, OAUTH_OLD + "-env")
    renewals = []

    def renew(refresh_token, **_):
        renewals.append(refresh_token)
        return {"access_token": OAUTH_NEW, "refresh_token": "fixture-next", "expires_at_ms": 4102444800000}

    monkeypatch.setattr("agent.anthropic_credentials.refresh_anthropic_oauth_pure", renew)
    agent = _agent(CONSOLE_OLD)

    assert agent._try_refresh_anthropic_client_credentials() is False
    assert agent._refresh_anthropic_after_401() is False

    assert renewals == []
    assert login.read_bytes() == before
    assert agent.api_key == agent._anthropic_api_key == CONSOLE_OLD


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
