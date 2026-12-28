"""Tests for the ``display.prompt_symbol`` prompt override (CLI + TUI + gateway payload)."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest


@pytest.fixture(autouse=True)
def reset_skin_state():
    from hermes_cli import skin_engine
    skin_engine._active_skin = None
    skin_engine._active_skin_name = "default"
    skin_engine._active_skin_by_home.clear()
    yield
    skin_engine._active_skin = None
    skin_engine._active_skin_name = "default"
    skin_engine._active_skin_by_home.clear()


def _cli_stub():
    from cli import HermesCLI

    cli = HermesCLI.__new__(HermesCLI)
    for attr in ("_sudo_state", "_secret_state", "_approval_state", "_clarify_state"):
        setattr(cli, attr, None)
    cli._clarify_freetext = False
    cli._command_running = False
    cli._agent_running = False
    cli._voice_recording = False
    cli._voice_processing = False
    cli._voice_mode = False
    cli._app = SimpleNamespace(style=None)
    cli._invalidate = MagicMock()
    return cli


class TestConfiguredPromptSymbol:
    def test_unset_returns_empty(self):
        from hermes_cli.skin_engine import configured_prompt_symbol

        assert configured_prompt_symbol({}) == ""
        assert configured_prompt_symbol({"display": {}}) == ""
        assert configured_prompt_symbol({"display": {"prompt_symbol": ""}}) == ""
        assert configured_prompt_symbol({"display": {"prompt_symbol": None}}) == ""
        assert configured_prompt_symbol({"display": {"prompt_symbol": 42}}) == ""
        assert configured_prompt_symbol("not-a-dict") == ""

    def test_whitespace_is_normalized(self):
        from hermes_cli.skin_engine import configured_prompt_symbol

        assert configured_prompt_symbol({"display": {"prompt_symbol": "  @host \n ❯  "}}) == "@host ❯"


class TestPromptOverrideOnSkin:
    def test_load_skin_applies_override(self, monkeypatch):
        from hermes_cli import skin_engine

        monkeypatch.setattr(
            skin_engine,
            "_profile_config",
            lambda: {"display": {"skin": "default", "prompt_symbol": "@box ❯"}},
        )

        skin = skin_engine.load_skin("default")

        assert skin.get_branding("prompt_symbol") == "@box ❯"

    def test_empty_override_keeps_skin_prompt(self, monkeypatch):
        from hermes_cli import skin_engine

        monkeypatch.setattr(skin_engine, "_profile_config", lambda: {"display": {"skin": "ares"}})

        skin = skin_engine.load_skin("ares")

        assert skin.get_branding("prompt_symbol") == "⚔"

    def test_init_skin_from_config_applies_override(self):
        from hermes_cli import skin_engine

        skin_engine.init_skin_from_config({"display": {"skin": "ares", "prompt_symbol": "@box ❯"}})

        assert skin_engine.get_active_skin_name() == "ares"
        assert skin_engine.get_active_prompt_symbol() == "@box ❯ "
        # Colours still come from the chosen skin.
        assert skin_engine.get_active_skin().get_color("banner_title") == "#C7A96B"


class TestPlaceholders:
    def test_user_host_profile_expand(self, monkeypatch):
        import getpass
        import socket

        from hermes_cli import profiles, skin_engine

        monkeypatch.setattr(getpass, "getuser", lambda: "ana")
        monkeypatch.setattr(socket, "gethostname", lambda: "box01.example.lan")
        monkeypatch.setattr(profiles, "get_active_profile_name", lambda: "docs_bot")

        assert (
            skin_engine.expand_prompt_placeholders("{user}@{host} [{profile}] ❯")
            == "ana@box01 [docs_bot] ❯"
        )

    def test_unknown_placeholder_stays_literal(self, monkeypatch):
        from hermes_cli import skin_engine

        assert skin_engine.expand_prompt_placeholders("{nope} ❯") == "{nope} ❯"

    def test_values_are_not_reexpanded(self, monkeypatch):
        import getpass

        from hermes_cli import skin_engine

        monkeypatch.setattr(getpass, "getuser", lambda: "{host}")
        assert skin_engine.expand_prompt_placeholders("{user} ❯") == "{host} ❯"


class TestCliPromptSymbols:
    def test_explicit_override_replaces_profile_prefix(self, monkeypatch):
        from hermes_cli import config as config_module
        from hermes_cli import profiles, skin_engine

        skin_engine.init_skin_from_config({"display": {"skin": "default", "prompt_symbol": "@box ❯"}})
        monkeypatch.setattr(
            config_module, "load_config_readonly",
            lambda: {"display": {"skin": "default", "prompt_symbol": "@box ❯"}},
        )
        monkeypatch.setattr(profiles, "get_active_profile_name", lambda: "docs_bot")

        symbol, state_suffix = _cli_stub()._get_tui_prompt_symbols()

        assert symbol == "@box ❯ "
        assert state_suffix == "❯ "

    def test_without_override_profile_prefix_is_kept(self, monkeypatch):
        from hermes_cli import config as config_module
        from hermes_cli import profiles, skin_engine

        skin_engine.init_skin_from_config({"display": {"skin": "default"}})
        monkeypatch.setattr(config_module, "load_config_readonly", lambda: {"display": {"skin": "default"}})
        monkeypatch.setattr(profiles, "get_active_profile_name", lambda: "docs_bot")

        symbol, _ = _cli_stub()._get_tui_prompt_symbols()

        assert symbol == "docs_bot ❯ "


class TestSkinPayload:
    def test_payload_marks_prompt_override(self):
        from tui_gateway.change_watcher import skin_payload

        payload = skin_payload({"display": {"skin": "default", "prompt_symbol": "{user}@{host} ❯"}})

        assert payload["prompt_override"] is True
        assert payload["branding"]["prompt_symbol"].endswith("❯")

    def test_payload_without_override_uses_skin_prompt(self):
        from tui_gateway.change_watcher import skin_payload

        payload = skin_payload({"display": {"skin": "default"}})

        assert payload["prompt_override"] is False
        assert payload["branding"]["prompt_symbol"] == "❯"
