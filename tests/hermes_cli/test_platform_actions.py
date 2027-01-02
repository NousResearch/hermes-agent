"""Tests for the capability-gated platform action facade (#64176, action half).

Covers:
* gate default-off: no grant → ``capability_not_granted`` structured error,
  no adapter touched
* capability grant honored via ``granted_capabilities`` AND via the legacy
  ``allow_platform_actions`` config key
* unknown platform / unregistered adapter / disconnected adapter → structured
  errors, never exceptions
* verbs route to the right adapter primitives (telegram ``_set_reaction`` /
  ``rename_dm_topic``; discord ``rename_thread``)
* adapter-layer exceptions surface as ``action_failed`` results, never raise
* ``ctx.platform_actions`` facade is bound to the plugin id
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from gateway.config import Platform
from hermes_cli.platform_actions import PlatformActions


def _grant(granted: bool):
    """Patch the capability check the facade performs."""
    return patch(
        "hermes_cli.plugin_capabilities.plugin_capability_granted",
        return_value=granted,
    )


def _runner_with(adapters: dict):
    runner = SimpleNamespace(adapters=adapters)
    return patch("gateway.run._gateway_runner_ref", lambda: runner)


def _multiplex_runner_with(*, default: dict, profiles: dict, active_profile: str = "default", config=None):
    """A runner using the REAL GatewayAuthorizationMixin resolution ladder."""
    from gateway.authz_mixin import GatewayAuthorizationMixin

    runner = GatewayAuthorizationMixin.__new__(GatewayAuthorizationMixin)
    runner.adapters = default
    runner._profile_adapters = profiles
    runner._active_profile_name = lambda: active_profile
    if config is not None:
        runner.config = config
    return patch("gateway.run._gateway_runner_ref", lambda: runner)


def _telegram_adapter(connected=True):
    a = MagicMock()
    a.platform = Platform.TELEGRAM
    a.is_connected = connected
    a._set_reaction = AsyncMock(return_value=True)
    a.rename_dm_topic = AsyncMock(return_value=None)
    return a


def _discord_adapter(connected=True):
    a = MagicMock()
    a.platform = Platform.DISCORD
    a.is_connected = connected
    a.rename_thread = AsyncMock(return_value=True)
    return a


class TestGateDefaultOff:
    def test_no_grant_returns_structured_error(self):
        actions = PlatformActions("some-plugin")
        adapter = _telegram_adapter()

        with _grant(False), _runner_with({Platform.TELEGRAM: adapter}):
            result = asyncio.run(
                actions.add_reaction("telegram", "123", "456", "\U0001F44D")
            )

        assert result["ok"] is False
        assert result["error"] == "capability_not_granted"
        adapter._set_reaction.assert_not_awaited()

    def test_default_config_is_off_via_real_capability_check(self):
        """No patching of the check itself: an empty config entry denies."""
        actions = PlatformActions("some-plugin")
        with patch(
            "hermes_cli.plugin_capabilities._plugin_entry", return_value={}
        ):
            result = asyncio.run(
                actions.set_thread_title("telegram", "1", "2", "t")
            )
        assert result == {
            "ok": False,
            "error": "capability_not_granted",
            "detail": result["detail"],
        }

    def test_legacy_allow_platform_actions_key_grants(self):
        actions = PlatformActions("some-plugin")
        adapter = _telegram_adapter()
        with patch(
            "hermes_cli.plugin_capabilities._plugin_entry",
            return_value={"allow_platform_actions": True},
        ), _runner_with({Platform.TELEGRAM: adapter}):
            result = asyncio.run(
                actions.add_reaction("telegram", "123", "456", "\U0001F44D")
            )
        assert result["ok"] is True

    def test_granted_capabilities_list_grants(self):
        actions = PlatformActions("some-plugin")
        adapter = _telegram_adapter()
        with patch(
            "hermes_cli.plugin_capabilities._plugin_entry",
            return_value={"granted_capabilities": ["gateway.platform_actions"]},
        ), _runner_with({Platform.TELEGRAM: adapter}):
            result = asyncio.run(
                actions.add_reaction("telegram", "123", "456", "\U0001F44D")
            )
        assert result["ok"] is True

    def test_capability_check_failure_fails_closed(self):
        actions = PlatformActions("some-plugin")
        with patch(
            "hermes_cli.plugin_capabilities.plugin_capability_granted",
            side_effect=RuntimeError("corrupt config"),
        ):
            result = asyncio.run(
                actions.add_reaction("telegram", "1", "2", "x")
            )
        assert result["error"] == "capability_not_granted"


class TestStructuredErrors:
    def test_no_gateway_runner(self):
        actions = PlatformActions("p")
        with _grant(True), patch("gateway.run._gateway_runner_ref", lambda: None):
            result = asyncio.run(actions.add_reaction("telegram", "1", "2", "x"))
        assert result["error"] == "gateway_unavailable"

    def test_unknown_platform(self):
        actions = PlatformActions("p")
        with _grant(True), _runner_with({}):
            result = asyncio.run(actions.add_reaction("smoke-signals", "1", "2", "x"))
        assert result["error"] == "unknown_platform"

    def test_adapter_not_registered(self):
        actions = PlatformActions("p")
        with _grant(True), _runner_with({}):
            result = asyncio.run(actions.add_reaction("telegram", "1", "2", "x"))
        assert result["error"] == "adapter_not_registered"

    def test_adapter_disconnected(self):
        actions = PlatformActions("p")
        adapter = _telegram_adapter(connected=False)
        with _grant(True), _runner_with({Platform.TELEGRAM: adapter}):
            result = asyncio.run(actions.add_reaction("telegram", "1", "2", "x"))
        assert result["error"] == "adapter_disconnected"
        adapter._set_reaction.assert_not_awaited()

    @pytest.mark.parametrize("bad", ["", "   ", None, 123])
    def test_invalid_arguments(self, bad):
        actions = PlatformActions("p")
        with _grant(True):
            result = asyncio.run(actions.add_reaction("telegram", "1", "2", bad))
        assert result["error"] == "invalid_argument"

    def test_adapter_exception_becomes_action_failed(self):
        actions = PlatformActions("p")
        adapter = _telegram_adapter()
        adapter._set_reaction = AsyncMock(side_effect=RuntimeError("api down"))
        with _grant(True), _runner_with({Platform.TELEGRAM: adapter}):
            result = asyncio.run(actions.add_reaction("telegram", "1", "2", "x"))
        assert result["ok"] is False
        assert result["error"] == "action_failed"
        assert "api down" in result["detail"]

    def test_unsupported_platform_action(self):
        actions = PlatformActions("p")
        adapter = MagicMock()
        adapter.platform = Platform.SLACK
        adapter.is_connected = True
        with _grant(True), _runner_with({Platform.SLACK: adapter}):
            result = asyncio.run(actions.add_reaction("slack", "1", "2", "x"))
        assert result["error"] == "unsupported_platform_action"


class TestVerbRouting:
    def test_telegram_add_reaction_routes_to_set_reaction(self):
        actions = PlatformActions("p")
        adapter = _telegram_adapter()
        with _grant(True), _runner_with({Platform.TELEGRAM: adapter}):
            result = asyncio.run(
                actions.add_reaction("telegram", "-100123", "456", "\U0001F44D")
            )
        assert result == {"ok": True, "action": "add_reaction"}
        adapter._set_reaction.assert_awaited_once_with("-100123", "456", "\U0001F44D")

    def test_telegram_set_reaction_false_is_action_failed(self):
        actions = PlatformActions("p")
        adapter = _telegram_adapter()
        adapter._set_reaction = AsyncMock(return_value=False)
        with _grant(True), _runner_with({Platform.TELEGRAM: adapter}):
            result = asyncio.run(actions.add_reaction("telegram", "1", "2", "x"))
        assert result["error"] == "action_failed"

    def test_telegram_set_thread_title_routes_to_rename_dm_topic(self):
        actions = PlatformActions("p")
        adapter = _telegram_adapter()
        with _grant(True), _runner_with({Platform.TELEGRAM: adapter}):
            result = asyncio.run(
                actions.set_thread_title("telegram", "123", "42", "New title")
            )
        assert result == {"ok": True, "action": "set_thread_title"}
        adapter.rename_dm_topic.assert_awaited_once_with("123", 42, "New title")

    def test_discord_set_thread_title_routes_to_rename_thread(self):
        actions = PlatformActions("p")
        adapter = _discord_adapter()
        with _grant(True), _runner_with({Platform.DISCORD: adapter}):
            result = asyncio.run(
                actions.set_thread_title("discord", "555", "321", "Renamed")
            )
        assert result == {"ok": True, "action": "set_thread_title"}
        adapter.rename_thread.assert_awaited_once_with("321", "Renamed")

    def test_discord_rename_false_is_action_failed(self):
        actions = PlatformActions("p")
        adapter = _discord_adapter()
        adapter.rename_thread = AsyncMock(return_value=False)
        with _grant(True), _runner_with({Platform.DISCORD: adapter}):
            result = asyncio.run(
                actions.set_thread_title("discord", "555", "321", "Renamed")
            )
        assert result["error"] == "action_failed"

    def test_discord_add_reaction_fetches_and_reacts(self):
        actions = PlatformActions("p")
        adapter = _discord_adapter()
        message = MagicMock()
        message.add_reaction = AsyncMock()
        channel = MagicMock()
        channel.fetch_message = AsyncMock(return_value=message)
        client = MagicMock()
        client.get_channel = MagicMock(return_value=channel)
        adapter._client = client
        with _grant(True), _runner_with({Platform.DISCORD: adapter}):
            result = asyncio.run(
                actions.add_reaction("discord", "555", "456", "\U0001F44D")
            )
        assert result == {"ok": True, "action": "add_reaction"}
        channel.fetch_message.assert_awaited_once_with(456)
        message.add_reaction.assert_awaited_once_with("\U0001F44D")

    def test_discord_add_reaction_non_numeric_ids(self):
        actions = PlatformActions("p")
        adapter = _discord_adapter()
        adapter._client = MagicMock()
        with _grant(True), _runner_with({Platform.DISCORD: adapter}):
            result = asyncio.run(
                actions.add_reaction("discord", "not-a-number", "456", "x")
            )
        assert result["error"] == "invalid_argument"


class TestMultiplexProfileRouting:
    """A plugin acting during a secondary profile's turn must act through THAT
    profile's adapter, never the default profile's — the fail-closed contract
    of GatewayAuthorizationMixin._authorization_adapter (#85245)."""

    def test_secondary_profile_routes_to_its_own_adapter_not_default(self):
        actions = PlatformActions("p")
        default_adapter = _telegram_adapter()
        team_b_adapter = _telegram_adapter()
        with (
            _grant(True),
            _multiplex_runner_with(
                default={Platform.TELEGRAM: default_adapter},
                profiles={"team-b": {Platform.TELEGRAM: team_b_adapter}},
            ),
            patch("hermes_cli.profiles.get_active_profile_name", return_value="team-b"),
        ):
            result = asyncio.run(actions.add_reaction("telegram", "1", "2", "x"))
        assert result["ok"] is True
        team_b_adapter._set_reaction.assert_awaited_once()
        default_adapter._set_reaction.assert_not_awaited()

    @pytest.mark.parametrize(
        "resolver",
        [
            {"return_value": "team-b"},              # stamped profile, no registry entry
            {"side_effect": RuntimeError("boom")},  # profile resolution itself fails
        ],
        ids=["no-registry-entry", "resolution-error"],
    )
    def test_unresolvable_profile_fails_closed_never_default_bot(self, resolver):
        actions = PlatformActions("p")
        default_adapter = _telegram_adapter()
        with (
            _grant(True),
            _multiplex_runner_with(default={Platform.TELEGRAM: default_adapter}, profiles={}),
            patch("hermes_cli.profiles.get_active_profile_name", **resolver),
        ):
            result = asyncio.run(actions.add_reaction("telegram", "1", "2", "x"))
        assert result["error"] == "adapter_not_registered"
        default_adapter._set_reaction.assert_not_awaited()

    def test_shared_bot_satellite_acts_only_on_routed_chats(self, tmp_path):
        """A bot-less satellite borrows the primary bot only for a chat a route maps to it (#147602)."""
        from gateway.config import GatewayConfig
        from gateway.profile_routing import parse_profile_routes

        actions = PlatformActions("p")
        primary = _telegram_adapter()
        cfg = GatewayConfig()
        cfg.multiplex_profiles = True
        cfg.profile_routes = parse_profile_routes(
            [{"name": "sec-room", "platform": "telegram", "profile": "sec", "chat_id": "100"}])
        with (
            _grant(True),
            _multiplex_runner_with(default={Platform.TELEGRAM: primary}, profiles={"sec": {}}, config=cfg),
            patch("hermes_cli.profiles.get_active_profile_name", return_value="sec"),
            patch("gateway.run._multiplex_profile_homes", return_value=[("sec", tmp_path / "sec")]),
        ):
            assert asyncio.run(actions.add_reaction("telegram", "100", "2", "x"))["ok"] is True
            primary._set_reaction.reset_mock()
            result = asyncio.run(actions.add_reaction("telegram", "200", "2", "x"))
        assert result["error"] == "adapter_not_registered"
        primary._set_reaction.assert_not_awaited()

    def test_topic_routed_satellite_reacts_to_its_own_turn_message(self, tmp_path):
        """A reaction names no thread, so on a topic-pinned route the turn's own message is matched in
        the bound origin's topic; another message, or the same id in another chat, is not (#147602)."""
        from gateway.config import GatewayConfig
        from gateway.profile_routing import parse_profile_routes
        from gateway.session_context import clear_session_vars, set_session_vars

        actions = PlatformActions("p")
        primary = _telegram_adapter()
        slack = SimpleNamespace(platform=Platform.SLACK, is_connected=True)
        cfg = GatewayConfig()
        cfg.multiplex_profiles = True
        cfg.profile_routes = parse_profile_routes([
            {"name": "topic", "platform": "telegram", "profile": "sec", "chat_id": "100", "thread_id": "7"},
            {"name": "elsewhere", "platform": "telegram", "profile": "sec", "chat_id": "200", "thread_id": "7"},
            {"name": "other-platform", "platform": "slack", "profile": "sec", "chat_id": "100", "thread_id": "7"}])
        tokens = set_session_vars(profile="sec", platform="telegram", chat_id="100", thread_id="7", message_id="2")
        try:
            with (
                _grant(True),
                _multiplex_runner_with(default={Platform.TELEGRAM: primary, Platform.SLACK: slack},
                                       profiles={"sec": {}}, config=cfg),
                patch("hermes_cli.profiles.get_active_profile_name", return_value="sec"),
                patch("gateway.run._multiplex_profile_homes", return_value=[("sec", tmp_path / "sec")]),
            ):
                own = asyncio.run(actions.add_reaction("telegram", "100", "2", "x"))
                other_message = asyncio.run(actions.add_reaction("telegram", "100", "3", "x"))
                other_chat = asyncio.run(actions.add_reaction("telegram", "200", "2", "x"))
                other_platform = asyncio.run(actions.add_reaction("slack", "100", "2", "x"))
        finally:
            clear_session_vars(tokens)
        assert own["ok"] is True
        assert other_message["error"] == other_chat["error"] == other_platform["error"] == "adapter_not_registered"
        primary._set_reaction.assert_awaited_once()

    def test_shared_bot_satellite_cannot_rename_foreign_discord_thread(self, tmp_path):
        """Discord renames by global thread id: a routed chat_id must not unlock an arbitrary thread
        for a bot-less satellite; only a thread its route pins is renamable (#147602)."""
        from gateway.config import GatewayConfig
        from gateway.profile_routing import parse_profile_routes

        actions = PlatformActions("p")
        primary = _discord_adapter()
        cfg = GatewayConfig()
        cfg.multiplex_profiles = True
        cfg.profile_routes = parse_profile_routes([
            {"name": "d", "platform": "discord", "profile": "sec", "chat_id": "111"},
            {"name": "dt", "platform": "discord", "profile": "sec", "chat_id": "111", "thread_id": "333"},
        ])
        with (
            _grant(True),
            _multiplex_runner_with(default={Platform.DISCORD: primary}, profiles={"sec": {}}, config=cfg),
            patch("hermes_cli.profiles.get_active_profile_name", return_value="sec"),
            patch("gateway.run._multiplex_profile_homes", return_value=[("sec", tmp_path / "sec")]),
        ):
            result = asyncio.run(actions.set_thread_title("discord", "111", "999", "pwned"))
            assert result["ok"] is not True
            primary.rename_thread.assert_not_awaited()
            assert asyncio.run(actions.set_thread_title("discord", "111", "333", "ok"))["ok"] is True
        primary.rename_thread.assert_awaited_once_with("333", "ok")


class TestPluginContextWiring:
    def test_ctx_platform_actions_bound_to_plugin_id(self):
        from hermes_cli.plugins import PluginContext, PluginManager, PluginManifest

        manager = PluginManager()
        ctx = PluginContext(
            PluginManifest(name="actions-fixture", source="user"), manager,
        )
        facade = ctx.platform_actions
        assert isinstance(facade, PlatformActions)
        assert facade._plugin_id == "actions-fixture"


class TestSetMessageButtons:
    """``set_message_buttons``: validated inline buttons on a sent message (#64176, #61825)."""

    BUTTONS = [{"label": "Apply", "data": "myplug:apply:42"}, {"label": " Skip ", "data": "myplug:skip:42"}]

    @pytest.fixture(autouse=True)
    def telegram_registration(self, monkeypatch):
        """Use the platform's real registration, isolated from other plugin state."""
        from gateway import platform_registry as registry_module
        from gateway.platform_registry import PlatformRegistry
        from hermes_cli.plugins import PluginContext, PluginManager, PluginManifest
        from plugins.platforms.telegram import adapter as telegram

        registry = PlatformRegistry()
        monkeypatch.setattr(registry_module, "platform_registry", registry)
        ctx = PluginContext(PluginManifest(name="telegram", source="bundled"), PluginManager())
        telegram.register(ctx)
        return registry

    def _telegram(self, ok=True):
        from gateway.config import PlatformConfig
        from gateway.platform_registry import platform_registry

        adapter = _telegram_adapter()
        adapter.set_message_buttons = AsyncMock(return_value=ok)
        entry = platform_registry.get("telegram")
        entry.adapter_factory = lambda config: adapter
        entry.check_fn = lambda: True
        return platform_registry.create_adapter("telegram", PlatformConfig(enabled=True, token="test-token"))

    def test_routes_normalized_buttons_to_adapter(self):
        adapter = self._telegram()
        with _grant(True), _runner_with({Platform.TELEGRAM: adapter}):
            result = asyncio.run(PlatformActions("p").set_message_buttons("telegram", "-100", "7", self.BUTTONS))
        assert result == {"ok": True, "action": "set_message_buttons", "count": 2}
        adapter.set_message_buttons.assert_awaited_once_with(
            "-100", "7", [{"label": "Apply", "data": "myplug:apply:42"}, {"label": "Skip", "data": "myplug:skip:42"}])

    def test_empty_list_clears_buttons(self):
        adapter = self._telegram()
        with _grant(True), _runner_with({Platform.TELEGRAM: adapter}):
            result = asyncio.run(PlatformActions("p").set_message_buttons("telegram", "1", "2", []))
        assert result["ok"] is True
        adapter.set_message_buttons.assert_awaited_once_with("1", "2", [])

    @pytest.mark.parametrize("platform", ["telegram", "telegram-platform", " TeLeGrAm "])
    @pytest.mark.parametrize("data", [
        "ea:approve:1", "cl:0:1", "mp:openai", "mb", "mx", "mbox:1", "cp:x", "gt:1", "sc:1", "update_prompt:y"])
    def test_reserved_core_prefix_is_refused(self, data, platform):
        adapter = self._telegram()
        with _grant(True), _runner_with({Platform.TELEGRAM: adapter}):
            result = asyncio.run(PlatformActions("p").set_message_buttons(
                platform, "1", "2", [{"label": "x", "data": data}]))
        assert result.get("error") == "invalid_argument" and "reserved" in result["detail"]
        adapter.set_message_buttons.assert_not_awaited()

    @pytest.mark.parametrize("buttons", [
        "not-a-list",
        [{"label": "x", "data": "p:1"}] * 9,
        ["not-a-dict"],
        [{"label": "", "data": "p:1"}],
        [{"label": "x" * 65, "data": "p:1"}],
        [{"label": "x", "data": ""}],
        [{"label": "x", "data": "p:" + "й" * 32}],   # 66 UTF-8 bytes
        [{"label": "x"}],
    ])
    def test_invalid_buttons_are_structured_errors(self, buttons):
        adapter = self._telegram()
        with _grant(True), _runner_with({Platform.TELEGRAM: adapter}):
            result = asyncio.run(PlatformActions("p").set_message_buttons("telegram", "1", "2", buttons))
        assert result["ok"] is False and result["error"] == "invalid_argument"
        adapter.set_message_buttons.assert_not_awaited()

    def test_ungranted_plugin_gets_capability_error_not_validation_details(self):
        adapter = self._telegram()
        with _grant(False), _runner_with({Platform.TELEGRAM: adapter}):
            result = asyncio.run(PlatformActions("p").set_message_buttons(
                "telegram", "1", "2", [{"label": "x", "data": "ea:approve"}]))
        assert result["error"] == "capability_not_granted"
        adapter.set_message_buttons.assert_not_awaited()

    def test_adapter_false_is_action_failed(self):
        adapter = self._telegram(ok=False)
        with _grant(True), _runner_with({Platform.TELEGRAM: adapter}):
            result = asyncio.run(PlatformActions("p").set_message_buttons("telegram", "1", "2", self.BUTTONS))
        assert result["error"] == "action_failed"

    def test_discord_is_unsupported(self, monkeypatch):
        """An unrelated platform must not depend on Telegram being registered."""
        from gateway import platform_registry as registry_module
        from gateway.platform_registry import PlatformRegistry

        monkeypatch.setattr(registry_module, "platform_registry", PlatformRegistry())
        with _grant(True), _runner_with({Platform.DISCORD: _discord_adapter()}):
            result = asyncio.run(PlatformActions("p").set_message_buttons("discord", "1", "2", self.BUTTONS))
        assert result["error"] == "unsupported_platform_action"

    @pytest.mark.parametrize("platform", ["telegram", "telegram-platform", " TeLeGrAm "])
    def test_missing_prefix_registration_fails_closed(self, monkeypatch, platform):
        from gateway import platform_registry as registry_module
        from gateway.platform_registry import PlatformRegistry

        adapter = self._telegram()
        del adapter.reserved_callback_prefixes
        monkeypatch.setattr(registry_module, "platform_registry", PlatformRegistry())
        with _grant(True), _runner_with({Platform.TELEGRAM: adapter}):
            result = asyncio.run(PlatformActions("p").set_message_buttons(platform, "1", "2", self.BUTTONS))
        assert result["ok"] is False and result["error"] == "action_failed"
        adapter.set_message_buttons.assert_not_awaited()

    @pytest.mark.parametrize("prefixes", [[], ["ea:"], ("ea:", None)])
    def test_malformed_prefix_registration_fails_closed(self, telegram_registration, prefixes):
        telegram_registration.get("telegram").reserved_callback_prefixes = prefixes
        adapter = self._telegram()
        actions = PlatformActions("p")
        with _grant(True), _runner_with({Platform.TELEGRAM: adapter}), patch.object(actions, "_audit") as audit:
            result = asyncio.run(actions.set_message_buttons("telegram", "1", "2", self.BUTTONS))
        assert result["ok"] is False and result["error"] == "action_failed"
        audit.assert_called_once_with("set_message_buttons", "telegram", result)
        adapter.set_message_buttons.assert_not_awaited()

    def test_registered_prefix_policy_is_used(self, telegram_registration):
        """The facade consumes the registered platform policy, not an imported adapter constant."""
        entry = telegram_registration.get("telegram")
        entry.reserved_callback_prefixes = (*getattr(entry, "reserved_callback_prefixes", ()), "myplug:")
        adapter = self._telegram()
        with _grant(True), _runner_with({Platform.TELEGRAM: adapter}):
            result = asyncio.run(PlatformActions("p").set_message_buttons("telegram", "1", "2", self.BUTTONS))
        assert result["ok"] is False and result["error"] == "invalid_argument"
        assert "reserved" in result["detail"]
        adapter.set_message_buttons.assert_not_awaited()

    def test_selected_adapter_retains_policy_after_registry_replacement(self, telegram_registration):
        """A weaker replacement registration must not change the already-live adapter's policy."""
        adapter = self._telegram()
        telegram_registration.get("telegram").reserved_callback_prefixes = ()
        with _grant(True), _runner_with({Platform.TELEGRAM: adapter}):
            result = asyncio.run(PlatformActions("p").set_message_buttons(
                "telegram", "1", "2", [{"label": "x", "data": "ea:sample"}]))
        assert result.get("error") == "invalid_argument" and "reserved" in result["detail"]
        adapter.set_message_buttons.assert_not_awaited()

    def test_satellite_uses_routed_transport_policy_without_local_registration(self, tmp_path, monkeypatch):
        from gateway import platform_registry as registry_module
        from gateway.config import GatewayConfig
        from gateway.platform_registry import PlatformRegistry
        from gateway.profile_routing import parse_profile_routes

        primary = self._telegram()
        cfg = GatewayConfig()
        cfg.multiplex_profiles = True
        cfg.profile_routes = parse_profile_routes(
            [{"name": "sec-room", "platform": "telegram", "profile": "sec", "chat_id": "100"}])
        monkeypatch.setattr(registry_module, "platform_registry", PlatformRegistry())
        actions = PlatformActions("p")
        with (
            _grant(True),
            _multiplex_runner_with(default={Platform.TELEGRAM: primary}, profiles={"sec": {}}, config=cfg),
            patch("hermes_cli.profiles.get_active_profile_name", return_value="sec"),
            patch("gateway.run._multiplex_profile_homes", return_value=[("sec", tmp_path / "sec")]),
        ):
            allowed = asyncio.run(actions.set_message_buttons("telegram", "100", "2", self.BUTTONS))
            foreign = asyncio.run(actions.set_message_buttons("telegram", "200", "2", self.BUTTONS))
            reserved = asyncio.run(actions.set_message_buttons(
                "telegram-platform", "100", "2", [{"label": "x", "data": "ea:sample"}]))
        assert allowed["ok"] is True
        assert foreign.get("error") == "adapter_not_registered"
        assert reserved.get("error") == "invalid_argument"
        primary.set_message_buttons.assert_awaited_once_with(
            "100", "2", [{"label": "Apply", "data": "myplug:apply:42"}, {"label": "Skip", "data": "myplug:skip:42"}])

    @pytest.mark.parametrize("platform", ["telegram", "telegram-platform"])
    def test_outbound_topic_authorization_uses_verified_delivery(self, tmp_path, monkeypatch, platform):
        from collections import OrderedDict

        from gateway import delivery_hooks as dh
        from gateway.config import GatewayConfig
        from gateway.profile_routing import parse_profile_routes
        from gateway.session_context import clear_session_vars, set_session_vars

        # No record exists until a confirmed-delivery site calls notify; observer payloads are data.
        monkeypatch.setattr(dh, "_DELIVERIES", OrderedDict(), raising=False)
        monkeypatch.setattr(dh, "_has_subscribers", lambda: False)
        primary = self._telegram()
        cfg = GatewayConfig()
        cfg.multiplex_profiles = True
        cfg.profile_routes = parse_profile_routes([
            {"name": "own", "platform": "telegram", "profile": "sec", "chat_id": "100", "thread_id": "7"},
            {"name": "foreign", "platform": "telegram", "profile": "other", "chat_id": "100", "thread_id": "8"},
            {"name": "second-chat", "platform": "telegram", "profile": "sec", "chat_id": "200", "thread_id": "7"},
        ])
        actions = PlatformActions("p")
        tokens = set_session_vars(profile="sec", platform="telegram", chat_id="100", thread_id="7", message_id="in")
        try:
            with (
                _grant(True),
                _multiplex_runner_with(default={Platform.TELEGRAM: primary}, profiles={"sec": {}, "other": {}}, config=cfg),
                patch("hermes_cli.profiles.get_active_profile_name", return_value="sec") as profile,
                patch("gateway.run._multiplex_profile_homes", return_value=[("sec", tmp_path / "sec"), ("other", tmp_path / "other")]),
            ):
                def deliver(message, *, chat="100", thread="7"):
                    dh.notify_message_delivered_from_thread(
                        None, kind="final", platform="telegram", chat_id=chat, thread_id=thread, message_ids=[message])

                # Record without subscribers too; the cache must not depend on observer registration.
                deliver("own")
                deliver("foreign", thread="8")
                profile.return_value = "other"
                deliver("other-profile")
                profile.return_value = "sec"
                deliver("other-chat", chat="200")
                dh.build_payload(kind="final", platform="telegram", chat_id="100", thread_id="7", message_ids=["claimed"])
                allowed = asyncio.run(actions.set_message_buttons(platform, "100", "own", self.BUTTONS))
                assert allowed["ok"] is True
                for message in ("foreign", "other-profile", "other-chat", "unknown", "claimed", "in"):
                    refused = asyncio.run(actions.set_message_buttons(platform, "100", message, self.BUTTONS))
                    assert refused.get("error") == "adapter_not_registered", (message, refused)
                # An exact message id in another chat cannot inherit the first chat's topic.
                refused = asyncio.run(actions.set_message_buttons(platform, "200", "own", self.BUTTONS))
                assert refused.get("error") == "adapter_not_registered"
                # Neither a claimed topic kwarg nor the inbound context may replace delivery proof.
                adapter, error = actions._gate(platform, chat_id="100", message_id="unknown",
                                               thread_id="7", outbound_message=True)
                assert adapter is None and error["error"] == "adapter_not_registered"
                for i in range(1100):
                    deliver(f"bounded-{i}")
                refused = asyncio.run(actions.set_message_buttons(platform, "100", "own", self.BUTTONS))
                assert refused.get("error") == "adapter_not_registered"
                assert len(dh._DELIVERIES) <= 1024
        finally:
            clear_session_vars(tokens)
        primary.set_message_buttons.assert_awaited_once()

    @pytest.mark.parametrize("case", [
        "foreign-record", "unknown-foreign", "own-topic", "own-root", "unknown-unpartitioned",
        "default", "own-adapter", "non-satellite", "unknown-disabled-route", "unknown-other-bot-route", "authorization-error",
    ])
    def test_chatwide_outbound_message_matrix(self, tmp_path, monkeypatch, case):
        from collections import OrderedDict

        from gateway import delivery_hooks as dh
        from gateway.config import GatewayConfig
        from gateway.profile_routing import parse_profile_routes

        monkeypatch.setattr(dh, "_DELIVERIES", OrderedDict())
        monkeypatch.setattr(dh, "_has_subscribers", lambda: False)
        primary = self._telegram()
        cfg = GatewayConfig()
        cfg.multiplex_profiles = case != "non-satellite"
        foreign_route = {"name": "foreign", "platform": "telegram", "profile": "other", "chat_id": "100", "thread_id": "8"}
        if case == "unknown-disabled-route":
            foreign_route["enabled"] = False
        if case == "unknown-other-bot-route":
            foreign_route["bot_profile"] = "other"
        routes = [{"name": "chat", "platform": "telegram", "profile": "sec", "chat_id": "100"}]
        if case != "unknown-unpartitioned":
            routes.append(foreign_route)
        cfg.profile_routes = parse_profile_routes(routes)
        profile = "default" if case == "default" else "sec"
        maps = {"sec": {Platform.TELEGRAM: primary} if case == "own-adapter" else {}, "other": {}}
        if case == "non-satellite":
            maps.pop("sec")
        with (
            _grant(True),
            _multiplex_runner_with(default={Platform.TELEGRAM: primary}, profiles=maps, config=cfg, active_profile=profile),
            patch("hermes_cli.profiles.get_active_profile_name", return_value="sec") as active,
            patch("gateway.run._multiplex_profile_homes", return_value=[("sec", tmp_path / "sec"), ("other", tmp_path / "other")]),
        ):
            for message, topic in (("own-topic", "7"), ("own-root", None)):
                dh.notify_message_delivered_from_thread(None, kind="final", platform="telegram", chat_id="100",
                                                        thread_id=topic, message_ids=[message])
            active.return_value = "other"
            dh.notify_message_delivered_from_thread(None, kind="final", platform="telegram", chat_id="100",
                                                    thread_id="8", message_ids=["foreign-record"])
            active.return_value = profile
            if case == "authorization-error":
                from gateway.run import _gateway_runner_ref
                monkeypatch.setattr(_gateway_runner_ref(), "_shared_bot_target_allowed",
                                    MagicMock(side_effect=RuntimeError("route lookup unavailable")))
            message = case if case in ("foreign-record", "own-topic", "own-root") else "unknown"
            result = asyncio.run(PlatformActions("p").set_message_buttons("telegram", "100", message, []))
        if case in ("foreign-record", "unknown-foreign", "authorization-error"):
            assert result.get("error") == "adapter_not_registered", result
            primary.set_message_buttons.assert_not_awaited()
        else:
            assert result["ok"] is True, result
            primary.set_message_buttons.assert_awaited_once()

    def test_chatwide_other_verbs_remain_unchanged(self, tmp_path):
        from gateway.config import GatewayConfig
        from gateway.profile_routing import parse_profile_routes

        primary = self._telegram()
        cfg = GatewayConfig()
        cfg.multiplex_profiles = True
        cfg.profile_routes = parse_profile_routes([
            {"name": "chat", "platform": "telegram", "profile": "sec", "chat_id": "100"},
            {"name": "foreign", "platform": "telegram", "profile": "other", "chat_id": "100", "thread_id": "8"},
        ])
        with (
            _grant(True),
            _multiplex_runner_with(default={Platform.TELEGRAM: primary}, profiles={"sec": {}}, config=cfg),
            patch("hermes_cli.profiles.get_active_profile_name", return_value="sec"),
            patch("gateway.run._multiplex_profile_homes", return_value=[("sec", tmp_path / "sec")]),
        ):
            actions = PlatformActions("p")
            assert asyncio.run(actions.add_reaction("telegram", "100", "unknown", "x"))["ok"] is True
            assert asyncio.run(actions.set_thread_title("telegram", "100", "7", "title"))["ok"] is True
            assert asyncio.run(actions.set_thread_title("telegram", "100", "8", "title"))["error"] == "adapter_not_registered"

    def test_core_routed_callbacks_are_refused_by_facade(self):
        """Exercise the live dispatcher and facade instead of parsing dispatcher source."""
        from gateway.config import PlatformConfig
        from plugins.platforms.telegram.adapter import TelegramAdapter

        adapter = TelegramAdapter(PlatformConfig(enabled=True, token="test-token"))
        adapter._bot = AsyncMock()
        adapter._callback_authorized = AsyncMock(return_value=True)
        adapter._model_picker_state["1"] = {"on_model_selected": AsyncMock(), "msg_id": 2}
        adapter._choice_picker_state["1"] = {"on_choice_selected": AsyncMock(), "msg_id": 2}
        routes = {
            "_handle_model_picker_callback": ("mp:", "mpg:", "mpv:", "mm:", "mc:", "mb", "mx", "mg:"),
            "_handle_choice_picker_callback": ("cp:",),
            "_handle_gmail_triage_callback": ("gt:",),
            "_handle_exec_approval_callback": ("ea:",),
            "_handle_slash_confirm_callback": ("sc:",),
            "_handle_clarify_callback": ("cl:",),
            "_handle_update_prompt_callback": ("update_prompt:",),
        }
        handlers = {name: AsyncMock() for name in routes}
        for name, handler in handlers.items():
            setattr(adapter, name, handler)
        transport = self._telegram()
        for name, prefixes in routes.items():
            for prefix in prefixes:
                data = prefix + "sample"
                query = SimpleNamespace(
                    data=data, from_user=SimpleNamespace(id=1, first_name="tester"),
                    message=SimpleNamespace(chat_id=1, message_id=2, message_thread_id=None,
                                            chat=SimpleNamespace(type="private")),
                    answer=AsyncMock(),
                )
                asyncio.run(adapter._handle_callback_query(SimpleNamespace(callback_query=query), SimpleNamespace()))
                handlers[name].assert_awaited_once()
                for handler in handlers.values():
                    handler.reset_mock()
                with _grant(True), _runner_with({Platform.TELEGRAM: transport}):
                    result = asyncio.run(PlatformActions("p").set_message_buttons(
                        "telegram", "1", "2", [{"label": "x", "data": data}]))
                assert result["error"] == "invalid_argument" and "reserved" in result["detail"]
        transport.set_message_buttons.assert_not_awaited()
