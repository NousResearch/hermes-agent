"""Plugin-backed secret sources at the CLI credential checks (PR #172172).

A provider key held only in a plugin-backed vault (Proton Pass, 1Password, …) becomes
visible only after plugin discovery registers its secret source.  For chat the gateway
owns discovery and ``hermes model`` never runs it, so the CLI credential checks must pull
the sources in themselves — only when the ordinary checks came up empty, and never in a
bypass launch (``--safe-mode`` / ``--ignore-user-config``, env opt-ins included).
"""

from __future__ import annotations

import os
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from agent.secret_sources.base import SECRET_SOURCE_API_VERSION, FetchResult, SecretSource
from hermes_cli import main as hermes_main


class _VaultStubSource(SecretSource):
    """Minimal plugin secret source that serves one provider key."""

    api_version = SECRET_SOURCE_API_VERSION
    shape = "bulk"

    def __init__(self, name="protonstub", secrets=None):
        self.name = name
        self._secrets = dict(secrets or {})
        self.fetches = 0

    def fetch(self, cfg, home_path):
        self.fetches += 1
        return FetchResult(secrets=dict(self._secrets))


@pytest.fixture
def vault_only_profile(tmp_path, monkeypatch):
    """A profile whose only provider credential is a plugin-backed secret source."""
    from agent.secret_sources import registry
    from hermes_cli import env_loader
    from hermes_cli.plugins import PluginManager

    home = tmp_path / "profile"
    home.mkdir()
    (home / "config.yaml").write_text(
        "secrets:\n  protonstub:\n    enabled: true\n", encoding="utf-8"
    )
    monkeypatch.setenv("HERMES_HOME", str(home))
    for var in (
        "ANTHROPIC_API_KEY", "OPENAI_API_KEY", "OPENROUTER_API_KEY", "OPENAI_BASE_URL",
        "HERMES_SAFE_MODE", "HERMES_IGNORE_USER_CONFIG", "HERMES_TUI_GATEWAY_URL",
    ):
        monkeypatch.delenv(var, raising=False)

    env_loader._SECRET_SOURCES.clear()
    env_loader._SECRET_SOURCE_VALUES_BY_HOME.clear()
    env_loader.reset_secret_source_cache()
    registry._reset_registry_for_tests()

    source = _VaultStubSource(secrets={"ANTHROPIC_API_KEY": "sk-vault-only"})
    assert registry.register_source(source)

    manager = PluginManager()
    discovered = []

    def _discover():
        """What discover_plugins() does once the plugin's source is registered."""
        discovered.append(True)
        manager._refresh_secret_sources_after_discovery()

    monkeypatch.setattr("hermes_cli.plugins.discover_plugins", _discover)
    monkeypatch.setattr(hermes_main, "_PLUGIN_SECRET_SOURCES_ENSURED", False)

    try:
        yield SimpleNamespace(source=source, discovered=discovered, home=home)
    finally:
        os.environ.pop("ANTHROPIC_API_KEY", None)
        env_loader._SECRET_SOURCES.clear()
        env_loader._SECRET_SOURCE_VALUES_BY_HOME.clear()
        env_loader.reset_secret_source_cache()


def test_preflight_resolves_key_from_plugin_secret_source(vault_only_profile, monkeypatch):
    """`hermes -z` / chat preflight: a vault-held key must not read as missing."""
    import hermes_cli.free_tier_bootstrap as bootstrap
    from hermes_cli.gateway_chat_startup import ensure_launch_provider

    monkeypatch.setattr(bootstrap, "run_bootstrap", lambda announce=False: None)
    monkeypatch.setattr("hermes_cli.key_only_route.adopt_and_tell", lambda args: None)
    monkeypatch.setattr(
        hermes_main,
        "_first_run_setup_guard",
        lambda _args: pytest.fail("first-run setup offered despite a vault-held key"),
    )

    assert hermes_main._has_any_provider_configured() is False  # nothing in env/.env yet
    assert ensure_launch_provider(SimpleNamespace()) is True
    assert vault_only_profile.discovered == [True]
    assert vault_only_profile.source.fetches == 1
    assert os.environ.get("ANTHROPIC_API_KEY") == "sk-vault-only"


def test_shared_picker_initialises_plugin_secret_sources_first(monkeypatch):
    """`hermes model` / setup wizard: discovery happens before any credential is read."""
    calls = []

    class _Stop(Exception):
        pass

    monkeypatch.setattr(
        hermes_main, "_ensure_plugin_secret_sources", lambda: calls.append("ensure") or True
    )

    def _load_config():
        calls.append("load_config")
        raise _Stop

    monkeypatch.setattr("hermes_cli.config.load_config", _load_config)

    with pytest.raises(_Stop):
        hermes_main.select_provider_and_model(SimpleNamespace())

    assert calls == ["ensure", "load_config"]


def test_classic_chat_gate_consults_plugin_secret_sources(monkeypatch):
    """The classic chat provider gate re-checks after plugin secret sources load."""
    import cli as cli_mod
    import hermes_cli.observability.shared_metrics_process as metrics
    from hermes_cli._parser import build_top_level_parser

    parser, _subparsers, _chat_parser = build_top_level_parser()
    args = parser.parse_args(["chat", "--cli"])
    chat = Mock()
    monkeypatch.setattr(cli_mod, "main", chat)
    monkeypatch.setattr(hermes_main, "_pin_kanban_board_env", lambda: None)
    monkeypatch.setattr(hermes_main, "_start_chat_background_prefetch", lambda: None)
    monkeypatch.setattr(hermes_main, "_confirm_startup_expensive_model_override", lambda _args: None)
    monkeypatch.setattr(metrics, "begin_process", lambda _surface: None)
    monkeypatch.setattr(
        hermes_main,
        "_first_run_setup_guard",
        lambda _args: pytest.fail("first-run setup offered despite a vault-held key"),
    )

    answers = iter([False, True])
    monkeypatch.setattr(hermes_main, "_has_any_provider_configured", lambda *a, **k: next(answers))
    ensures = []
    monkeypatch.setattr(
        hermes_main, "_ensure_plugin_secret_sources", lambda: (ensures.append(1), True)[1]
    )

    hermes_main.cmd_chat(args)

    assert ensures == [1]
    chat.assert_called_once()


def test_bypass_launch_neither_discovers_plugins_nor_fetches_secrets(
    vault_only_profile, monkeypatch
):
    """--safe-mode / --ignore-user-config (args or env opt-ins) must not discover or fetch."""
    from hermes_cli.gateway_chat_startup import ensure_launch_provider

    monkeypatch.setattr(
        "hermes_cli.plugins.discover_plugins",
        lambda *a, **k: pytest.fail("plugin discovery ran in a bypass launch"),
    )

    assert ensure_launch_provider(SimpleNamespace(safe_mode=True)) is True
    assert ensure_launch_provider(SimpleNamespace(ignore_user_config=True)) is True
    monkeypatch.setenv("HERMES_SAFE_MODE", "1")
    assert ensure_launch_provider(SimpleNamespace()) is True
    monkeypatch.setenv("HERMES_IGNORE_USER_CONFIG", "1")
    assert ensure_launch_provider(SimpleNamespace()) is True

    assert vault_only_profile.source.fetches == 0
