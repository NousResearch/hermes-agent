"""Real-SDK tests for explicit launch/alias API-key pinning in tui_gateway model switches."""

from __future__ import annotations

import json

from run_agent import AIAgent
from tui_gateway import server

DEEPSEEK_URL = "https://api.deepseek.com/v1"


def _setup_home(tmp_path, monkeypatch, cfg: dict, env_lines: list[str]) -> None:
    home = tmp_path / "hermes-home"
    home.mkdir(parents=True, exist_ok=True)
    (home / "config.yaml").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    (home / ".env").write_text("\n".join(env_lines) + "\n", encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(home))
    for var in ("OPENAI_API_KEY", "OPENAI_BASE_URL", "OPENROUTER_API_KEY", "DEEPSEEK_API_KEY"):
        monkeypatch.delenv(var, raising=False)
    for line in env_lines:
        if "=" in line:
            k, v = line.split("=", 1)
            monkeypatch.setenv(k.strip(), v.strip())
    for name in (
        "_restart_slash_worker",
        "_persist_live_session_runtime",
        "_persist_live_session_system_prompt",
        "_append_model_switch_marker",
        "_emit_session_info",
    ):
        monkeypatch.setattr(server, name, lambda *a, **k: None)


def _new_agent(**kwargs) -> AIAgent:
    return AIAgent(
        quiet_mode=True,
        skip_context_files=True,
        skip_memory=True,
        enabled_toolsets=[],
        **kwargs,
    )


def test_tui_session_switch_to_literal_alias_keeps_alias_key_on_first_turn(tmp_path, monkeypatch):
    cfg = {
        "model": {"default": "deepseek-flash", "provider": "deepseek"},
        "model_aliases": {
            "personal": {
                "model": "deepseek-flash",
                "provider": "deepseek",
                "base_url": DEEPSEEK_URL,
                "api_key": "sk-personal-alias-key",
            }
        },
    }
    _setup_home(tmp_path, monkeypatch, cfg, ["DEEPSEEK_API_KEY=sk-profile-deepseek-key"])
    agent = _new_agent(
        model="deepseek-flash",
        provider="deepseek",
        base_url=DEEPSEEK_URL,
        api_key="sk-profile-deepseek-key",
        api_mode="chat_completions",
    )
    session = {"agent": agent}

    out = server._apply_model_switch(
        "sid-alias", session, "personal --provider deepseek --session", confirm_expensive_model=True
    )

    assert out["value"] == "deepseek-flash"
    assert agent._pinned_route_api_key is True
    assert agent._primary_runtime["explicit_route_api_key"] is True
    assert session["model_override"]["explicit_route_api_key"] is True
    assert agent.api_key == "sk-personal-alias-key"
    assert agent.client.api_key == "sk-personal-alias-key"
    # First turn env-credential refresh must NOT replace the alias's literal key with DEEPSEEK_API_KEY.
    assert agent._try_refresh_env_client_credentials() is False
    assert agent.client.api_key == "sk-personal-alias-key"

    # Rebuilding a lazy/restarted session from session["model_override"] preserves the pin and skips pool.
    rebuilt_model, rebuilt_runtime = server._resolve_agent_model_runtime(session["model_override"], None)
    assert rebuilt_model == "deepseek-flash"
    assert rebuilt_runtime["api_key"] == "sk-personal-alias-key"
    assert rebuilt_runtime["explicit_route_api_key"] is True
    assert rebuilt_runtime.get("credential_pool") is None


def test_tui_make_agent_rebuild_with_literal_alias_succeeds_without_profile_deepseek_key(tmp_path, monkeypatch):
    home = tmp_path / "hermes-home"
    cfg = {
        "model": {"default": "deepseek-flash", "provider": "deepseek"},
        "providers": {
            "beta": {
                "name": "Beta",
                "base_url": "https://beta.example/v1",
                "api_key": "sk-beta-fallback-key",
                "api_mode": "chat_completions",
            }
        },
        "model_aliases": {
            "personal": {
                "model": "deepseek-flash",
                "provider": "deepseek",
                "base_url": DEEPSEEK_URL,
                "api_key": "sk-personal-alias-key",
            }
        },
    }
    _setup_home(tmp_path, monkeypatch, cfg, ["DEEPSEEK_API_KEY=sk-profile-deepseek-key"])
    monkeypatch.setattr(server, "_hermes_home", home)
    monkeypatch.setattr(server, "_get_db", lambda: None)
    monkeypatch.setattr(server, "_launch_persistence", lambda: None)
    monkeypatch.setattr(server, "_load_enabled_toolsets", lambda _platform: [])
    monkeypatch.setattr(server, "_load_disabled_toolsets", list)
    agent = _new_agent(
        model="deepseek-flash",
        provider="deepseek",
        base_url=DEEPSEEK_URL,
        api_key="sk-profile-deepseek-key",
        api_mode="chat_completions",
    )
    session = {"agent": agent}
    server._apply_model_switch(
        "sid-rebuild", session, "personal --provider deepseek --session", confirm_expensive_model=True
    )
    override = dict(session["model_override"])

    # Remove DEEPSEEK_API_KEY completely: rebuild must still succeed without AuthError.
    (home / ".env").write_text("", encoding="utf-8")
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    rebuilt_no_fb = server._make_agent(
        "sid-rebuilt-1", "key-rebuilt-1", session_id="sess-rebuilt-1", model_override=override
    )
    assert rebuilt_no_fb.model == "deepseek-flash"
    assert rebuilt_no_fb.provider == "deepseek"
    assert rebuilt_no_fb.api_key == "sk-personal-alias-key"
    assert rebuilt_no_fb.client.api_key == "sk-personal-alias-key"
    assert rebuilt_no_fb._pinned_route_api_key is True
    assert rebuilt_no_fb._credential_pool is None
    assert getattr(rebuilt_no_fb, "_pending_fallback_notice", None) is None

    # With fallback_providers configured, rebuild must still stay on personal (NOT fall back to custom:beta/glm-5).
    cfg_with_fb = {
        **cfg,
        "fallback_providers": [{"provider": "custom:beta", "model": "glm-5"}],
    }
    (home / "config.yaml").write_text(json.dumps(cfg_with_fb, indent=2), encoding="utf-8")
    rebuilt_with_fb = server._make_agent(
        "sid-rebuilt-2", "key-rebuilt-2", session_id="sess-rebuilt-2", model_override=override
    )
    assert rebuilt_with_fb.model == "deepseek-flash"
    assert rebuilt_with_fb.provider == "deepseek"
    assert rebuilt_with_fb.api_key == "sk-personal-alias-key"
    assert rebuilt_with_fb.client.api_key == "sk-personal-alias-key"
    assert rebuilt_with_fb._pinned_route_api_key is True
    assert rebuilt_with_fb._credential_pool is None
    assert getattr(rebuilt_with_fb, "_pending_fallback_notice", None) is None


def test_tui_once_switch_and_restore_preserves_explicit_launch_key_pin(tmp_path, monkeypatch):
    cfg = {"model": {"default": "deepseek-flash", "provider": "deepseek"}}
    _setup_home(tmp_path, monkeypatch, cfg, ["DEEPSEEK_API_KEY=sk-profile-deepseek-key"])
    agent = _new_agent(
        model="deepseek-flash",
        provider="deepseek",
        base_url=DEEPSEEK_URL,
        api_key="sk-launch-explicit-key",
        api_mode="chat_completions",
        credential_pool=None,
        explicit_route_api_key=True,
    )
    session = {"agent": agent}

    out = server._apply_model_switch(
        "sid-once", session, "deepseek-v4-pro --provider deepseek --once", confirm_expensive_model=True
    )

    assert out["scope"] == "once"
    assert agent.model == "deepseek-v4-pro"
    assert agent._pinned_route_api_key is False
    assert agent.client.api_key == "sk-profile-deepseek-key"
    restore_snapshot = session.pop("one_turn_model_restore")
    assert restore_snapshot["explicit_route_api_key"] is True

    server._restore_agent_model_runtime(agent, restore_snapshot)

    assert agent.model == "deepseek-flash"
    assert agent._pinned_route_api_key is True
    assert agent._credential_pool is None
    assert agent.api_key == "sk-launch-explicit-key"
    assert agent.client.api_key == "sk-launch-explicit-key"
    assert agent._try_refresh_env_client_credentials() is False
    assert agent.client.api_key == "sk-launch-explicit-key"

    # Fallback restore branch (without _restore_primary_runtime) also carries explicit_route_api_key.
    fallback_snapshot = dict(restore_snapshot)
    fallback_snapshot["primary_runtime"] = None
    agent.switch_model(
        new_model="deepseek-v4-pro",
        new_provider="deepseek",
        api_key="sk-profile-deepseek-key",
        base_url=DEEPSEEK_URL,
        api_mode="chat_completions",
    )
    assert agent._pinned_route_api_key is False
    server._restore_agent_model_runtime(agent, fallback_snapshot)
    assert agent._pinned_route_api_key is True
    assert agent.client.api_key == "sk-launch-explicit-key"
    assert agent._try_refresh_env_client_credentials() is False


def test_tui_once_literal_alias_restore_unpins_non_explicit_primary(tmp_path, monkeypatch):
    cfg = {
        "model": {"default": "deepseek-flash", "provider": "deepseek"},
        "model_aliases": {
            "personal": {
                "model": "deepseek-v4-pro",
                "provider": "deepseek",
                "base_url": DEEPSEEK_URL,
                "api_key": "sk-personal-alias-key",
            }
        },
    }
    _setup_home(tmp_path, monkeypatch, cfg, ["DEEPSEEK_API_KEY=sk-profile-v1"])
    agent = _new_agent(
        model="deepseek-flash",
        provider="deepseek",
        base_url=DEEPSEEK_URL,
        api_key="sk-profile-v1",
        api_mode="chat_completions",
    )
    session = {"agent": agent}

    server._apply_model_switch(
        "sid-once-rev", session, "personal --provider deepseek --once", confirm_expensive_model=True
    )
    assert agent._pinned_route_api_key is True
    assert agent.client.api_key == "sk-personal-alias-key"

    server._restore_agent_model_runtime(agent, session.pop("one_turn_model_restore"))
    assert agent._pinned_route_api_key is False
    assert agent._try_refresh_env_client_credentials() is False

    # Rotating DEEPSEEK_API_KEY after restore must refresh the unpinned primary client.
    (tmp_path / "hermes-home" / ".env").write_text("DEEPSEEK_API_KEY=sk-profile-v2\n", encoding="utf-8")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-profile-v2")
    assert agent._try_refresh_env_client_credentials() is True
    assert agent.client.api_key == "sk-profile-v2"


def test_tui_switch_from_same_bytes_launch_key_to_url_only_alias_does_not_pin(tmp_path, monkeypatch):
    cfg = {
        "model": {"default": "deepseek-flash", "provider": "custom:alpha"},
        "providers": {
            "alpha": {"name": "Alpha", "base_url": DEEPSEEK_URL, "api_mode": "chat_completions"},
        },
        "model_aliases": {
            "personal": {
                "model": "deepseek-flash",
                "provider": "deepseek",
                "base_url": DEEPSEEK_URL,
            }
        },
    }
    _setup_home(tmp_path, monkeypatch, cfg, ["DEEPSEEK_API_KEY=sk-shared-key-v1"])
    agent = _new_agent(
        model="deepseek-flash",
        provider="custom",
        requested_provider="custom:alpha",
        base_url=DEEPSEEK_URL,
        api_key="sk-shared-key-v1",
        api_mode="chat_completions",
        credential_pool=None,
        explicit_route_api_key=True,
    )
    session = {"agent": agent}

    server._apply_model_switch(
        "sid-ctrl", session, "personal --provider deepseek --session", confirm_expensive_model=True
    )

    assert agent._pinned_route_api_key is False
    assert "explicit_route_api_key" not in session["model_override"]
    # First turn establishes the env baseline; rotating DEEPSEEK_API_KEY must then refresh the SDK.
    assert agent._try_refresh_env_client_credentials() is False

    (tmp_path / "hermes-home" / ".env").write_text("DEEPSEEK_API_KEY=sk-shared-key-v2\n", encoding="utf-8")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-shared-key-v2")
    assert agent._try_refresh_env_client_credentials() is True
    assert agent.client.api_key == "sk-shared-key-v2"
