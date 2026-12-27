import argparse
import json

import pytest

from hermes_cli import auth, auth_xai, config, main


@pytest.mark.parametrize("login", ["fresh", "reauth", "inherited"])
def test_xai_login_then_skip_keeps_route(tmp_path, monkeypatch, capsys, login):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    config = tmp_path / "config.yaml"
    config.write_text("model:\n  provider: openai-codex\n  default: gpt-5\n", encoding="utf-8")
    before = config.read_bytes()
    store = tmp_path / "auth.json"
    root = tmp_path / "root" / "auth.json"
    monkeypatch.setattr(auth, "_global_auth_file_path", lambda: root)
    existing = {"xai-oauth": {"tokens": {"access_token": "old", "refresh_token": "old-rt"}}}
    initial = {"version": 1, "providers": {}}
    if login != "fresh":
        initial["active_provider"] = "openai-codex"
    if login == "reauth":
        initial["providers"] = existing
    if login == "inherited":
        root.parent.mkdir()
        root.write_text(json.dumps({"version": 1, "providers": existing}), encoding="utf-8")
    store.write_text(json.dumps(initial), encoding="utf-8")
    monkeypatch.setattr("hermes_cli.setup._curses_prompt_choice", lambda *a, **kw: 1)
    monkeypatch.setattr("hermes_cli.models.provider_model_ids", lambda provider: ["grok-test"])
    tokens = {"access_token": "new", "refresh_token": "new-rt"}
    calls = []

    def grant(**kwargs):
        calls.append(kwargs)
        return {"tokens": tokens}

    def skip(*args, **kwargs):
        assert config.read_bytes() == before
        assert json.loads(store.read_text(encoding="utf-8")).get("active_provider") == initial.get("active_provider")

    monkeypatch.setattr(auth, "_xai_oauth_device_code_login", grant)
    monkeypatch.setattr(auth, "_prompt_model_selection", skip)
    main._model_flow_xai_oauth({}, current_model="gpt-5", args=argparse.Namespace(no_browser=True, timeout=3))

    assert calls == [{"timeout_seconds": 3, "open_browser": False}]
    assert config.read_bytes() == before
    saved = json.loads(store.read_text(encoding="utf-8"))
    assert saved.get("active_provider") == initial.get("active_provider")
    assert saved["providers"]["xai-oauth"]["tokens"] == tokens
    if login == "inherited":
        assert json.loads(root.read_text(encoding="utf-8"))["providers"] == existing
    assert "Config updated" not in capsys.readouterr().out


@pytest.mark.parametrize("choice", [2, 0], ids=["cancel", "reuse-and-select"])
def test_xai_model_flow_publishes_only_the_selected_route(tmp_path, monkeypatch, choice):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    path = tmp_path / "config.yaml"
    path.write_text("model:\n  provider: openai-codex\n  default: gpt-5\n", encoding="utf-8")
    store = tmp_path / "auth.json"
    store.write_text(json.dumps({
        "version": 1, "active_provider": "openai-codex",
        "providers": {"xai-oauth": {
            "tokens": {"access_token": "expired", "refresh_token": "old-rt"},
            "discovery": {"token_endpoint": "https://auth.x.ai/token"},
        }},
    }), encoding="utf-8")
    monkeypatch.setattr(auth, "_xai_oauth_device_code_login", lambda **kw: pytest.fail("unexpected login"))
    monkeypatch.setattr(auth_xai, "_xai_jwt_exp", lambda token: 1 if token == "expired" else None)
    monkeypatch.setattr(auth, "refresh_xai_oauth_pure", lambda *a, **kw: {
        "access_token": "renewed", "refresh_token": "new-rt", "last_refresh": "2026-06-01T00:00:00Z"})
    monkeypatch.setattr("hermes_cli.setup._curses_prompt_choice", lambda *a, **kw: choice)
    monkeypatch.setattr("hermes_cli.models.provider_model_ids", lambda provider: ["grok-test"])
    writes = []
    write = config.write_config_document

    def observe(*args, **kwargs):
        write(*args, **kwargs)
        model = config.read_raw_config()["model"]
        writes.append((model.get("provider"), model["default"], model.get("base_url")))

    def pick(*args, **kwargs):
        assert choice == 0
        state = json.loads(store.read_text(encoding="utf-8"))
        assert state["active_provider"] == "openai-codex"
        assert state["providers"]["xai-oauth"]["tokens"]["access_token"] == "renewed"
        assert not writes
        return "grok-test"

    monkeypatch.setattr(config, "write_config_document", observe)
    monkeypatch.setattr(auth, "_prompt_model_selection", pick)
    saves = main._model_choice_save_count()
    main._model_flow_xai_oauth({}, current_model="gpt-5")

    state = json.loads(store.read_text(encoding="utf-8"))
    if choice == 2:
        assert not writes
        assert state["active_provider"] == "openai-codex"
        assert state["providers"]["xai-oauth"]["tokens"]["access_token"] == "expired"
        assert main._model_choice_save_count() == saves
    else:
        assert writes == [("xai-oauth", "grok-test", auth.DEFAULT_XAI_OAUTH_BASE_URL)]
        assert state["active_provider"] == "xai-oauth"
        assert main._model_choice_save_count() == saves + 1


def test_auth_credentials_choice_falls_back_to_numbered_prompt(monkeypatch):
    from hermes_cli import model_setup_flows_common as main_mod

    monkeypatch.setattr(
        "hermes_cli.setup._curses_prompt_choice",
        lambda title, choices, default, description=None: -1,
    )
    monkeypatch.setattr("builtins.input", lambda prompt="": "2")

    assert main_mod._prompt_auth_credentials_choice("Credentials:") == "reauth"
