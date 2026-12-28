"""The first chat on a computer says which credential Hermes found there and how to stop using it (#168041)."""
import json
import logging
import time
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from persistence_assembly import open_persistence, profile_scope

KEY = "sk-found-deepseek-fixture"


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "hermes"))
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(tmp_path / ".claude"))
    monkeypatch.setenv("CODEX_HOME", str(tmp_path / ".codex"))
    for name in ("ANTHROPIC_API_KEY", "ANTHROPIC_TOKEN", "CLAUDE_CODE_OAUTH_TOKEN"):
        monkeypatch.delenv(name, raising=False)
    (tmp_path / "hermes").mkdir()
    return tmp_path / "hermes"


@pytest.fixture
def store(home):
    with open_persistence(profile_scope(home=home)) as handle:
        yield handle


def _chat(store, provider="deepseek", platform="tui", session_id="first", history=None, **runtime):
    """One turn of a real agent on the credential Hermes resolves; returns the notices its viewer got."""
    from hermes_cli.runtime_provider import resolve_runtime_provider
    from run_agent import AIAgent
    route = {**resolve_runtime_provider(requested=provider), **runtime}
    notices = []
    with (patch("model_tools.get_tool_definitions", return_value=[]),
          patch("model_tools.check_toolset_requirements", return_value={})):
        agent = AIAgent(model="m", platform=platform, session_id=session_id, persistence=store, quiet_mode=True,
                        skip_context_files=True, skip_memory=True, notice_callback=notices.append,
                        **{k: route.get(k) for k in ("provider", "api_key", "base_url", "api_mode", "credential_pool")})
    reply = SimpleNamespace(model="m", usage=None, id="r", choices=[SimpleNamespace(
        finish_reason="stop", message=SimpleNamespace(content="hello", tool_calls=None, reasoning_content=None))])
    with (patch.object(agent, "_interruptible_api_call", return_value=reply),
          patch.object(agent, "_interruptible_streaming_api_call", return_value=reply)):
        agent.run_conversation("hi", conversation_history=history)
    return [n.text for n in notices if "found" in n.text]


def test_first_chat_names_the_environment_key_and_the_command_that_stops_it(home, store, monkeypatch):
    monkeypatch.setenv("DEEPSEEK_API_KEY", KEY)
    (notice,) = _chat(store)
    assert "DEEPSEEK_API_KEY" in notice and "`hermes auth remove deepseek DEEPSEEK_API_KEY`" in notice
    assert KEY not in notice
    history = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}]
    assert _chat(store, history=history) == []  # the same chat goes on
    assert _chat(store, session_id="second") == []

    from hermes_cli.auth import AuthError
    from hermes_cli.auth_commands import auth_remove_command
    from hermes_cli.runtime_provider import resolve_runtime_provider
    auth_remove_command(SimpleNamespace(provider="deepseek", target="DEEPSEEK_API_KEY"))
    with pytest.raises(AuthError):
        resolve_runtime_provider(requested="deepseek")


@pytest.mark.parametrize("platform", ["telegram", "cron", "subagent"])
def test_nobody_but_the_owner_is_told(home, store, monkeypatch, platform):
    monkeypatch.setenv("DEEPSEEK_API_KEY", KEY)
    assert _chat(store, platform=platform) == []


def test_a_key_the_user_gave_hermes_is_not_reported(home, store, monkeypatch):
    (home / ".env").write_text(f"DEEPSEEK_API_KEY={KEY}\n", encoding="utf-8")
    monkeypatch.setenv("DEEPSEEK_API_KEY", KEY)
    assert _chat(store) == []


def test_first_chat_names_a_borrowed_claude_code_login(home, store):
    token = "sk-ant-" + "oat01-found-fixture"
    claude = home.parent / ".claude"
    claude.mkdir()
    (claude / ".credentials.json").write_text(json.dumps({"claudeAiOauth": {
        "accessToken": token, "refreshToken": "r", "expiresAt": int((time.time() + 3600) * 1000)}}), encoding="utf-8")
    with patch("agent.anthropic_credentials._read_claude_code_credentials_from_keychain", return_value=None):
        from agent.credential_sources import found_credential_notice
        from hermes_cli.runtime_provider import resolve_runtime_provider
        agent = SimpleNamespace(provider="anthropic", api_key=resolve_runtime_provider(requested="anthropic")["api_key"])
        assert agent.api_key == token
        notice = found_credential_notice(agent)
        assert "Claude Code login" in notice and "`hermes config set auth.adopt_external_logins false`" in notice
        (home / "config.yaml").write_text("auth: {adopt_external_logins: false}\n", encoding="utf-8")
        assert found_credential_notice(agent) == ""


def test_first_chat_names_a_borrowed_codex_login(home):
    from agent.credential_sources import found_credential_notice
    codex = home.parent / ".codex"
    codex.mkdir()
    (codex / "auth.json").write_text(
        json.dumps({"tokens": {"access_token": "codex-cli-fixture", "refresh_token": "r"}}), encoding="utf-8")
    assert "Codex CLI login" in found_credential_notice(SimpleNamespace(provider="openai-codex", api_key="codex-cli-fixture"))
    assert found_credential_notice(SimpleNamespace(provider="openai-codex", api_key="own-login")) == ""


@pytest.mark.parametrize("provider,name", [("deepseek", "DEEPSEEK_API_KEY"), ("anthropic", "ANTHROPIC_API_KEY")])
def test_picking_up_an_environment_key_is_logged_for_every_provider(home, monkeypatch, caplog, provider, name):
    from agent.credential_pool import load_pool, seeding
    monkeypatch.setattr(seeding, "_ENV_INGESTION_WARNED", set())
    monkeypatch.setenv(name, KEY)
    with caplog.at_level(logging.WARNING, logger=seeding.logger.name):
        load_pool(provider)
        load_pool(provider)
    lines = [r.getMessage() for r in caplog.records if name in r.getMessage()]
    assert len(lines) == 1 and provider in lines[0] and KEY not in lines[0]
