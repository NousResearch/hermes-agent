"""Tests for gateway.display_config — per-platform display/verbosity resolver."""

# ---------------------------------------------------------------------------
# Resolver: resolution order
# ---------------------------------------------------------------------------

class TestToolProgressProvenance:
    def test_winning_source_controls_mode_and_intent(self):
        from gateway.display_config import resolve_tool_progress
        from hermes_cli.plugins import discover_plugins

        discover_plugins()  # slack's "off" default ships on its PlatformEntry (display_overrides)
        cases = [
            ({}, None, ("off", False)),
            ({}, "all", ("all", True)),
            ({"tool_progress": None}, "all", ("all", True)),
            ({"platforms": {"slack": {"tool_progress": None}}}, "off", ("off", True)),
            ({"tool_progress_overrides": {"slack": None}}, "new", ("new", True)),
            ({"tool_progress": False}, "all", ("off", True)),
            ({"tool_progress": "all", "platforms": {"slack": {"tool_progress": None}}}, "off", ("all", True)),
            ({"tool_progress": "off", "tool_progress_overrides": {"slack": "new"}}, "all", ("new", True)),
            ({"tool_progress_overrides": {"slack": "off"}, "platforms": {"slack": {"tool_progress": "all"}}}, None, ("all", True)),
        ]
        for display, env, expected in cases:
            assert resolve_tool_progress({"display": display}, "slack", env) == expected

class TestResolveDisplaySetting:
    """resolve_display_setting() resolves with correct priority."""


    def test_platform_override_only_affects_that_platform(self):
        """Other platforms are unaffected by a specific platform override."""
        from gateway.display_config import resolve_display_setting

        config = {
            "display": {
                "tool_progress": "all",
                "platforms": {
                    "slack": {"tool_progress": "off"},
                },
            }
        }
        assert resolve_display_setting(config, "slack", "tool_progress") == "off"
        assert resolve_display_setting(config, "telegram", "tool_progress") == "all"

# ---------------------------------------------------------------------------
# Backward compatibility: tool_progress_overrides
# ---------------------------------------------------------------------------

class TestBackwardCompat:
    """Legacy tool_progress_overrides is still respected as a fallback."""

    def test_legacy_overrides_read(self):
        """tool_progress_overrides is read when no platforms entry exists."""
        from gateway.display_config import resolve_display_setting

        config = {
            "display": {
                "tool_progress": "all",
                "tool_progress_overrides": {
                    "signal": "off",
                    "telegram": "verbose",
                },
            }
        }
        assert resolve_display_setting(config, "signal", "tool_progress") == "off"
        assert resolve_display_setting(config, "telegram", "tool_progress") == "verbose"

# ---------------------------------------------------------------------------
# YAML normalisation
# ---------------------------------------------------------------------------

class TestYAMLNormalisation:
    """YAML 1.1 quirks (bare off → False, on → True) are handled."""

    def test_tool_progress_false_normalised_to_off(self):
        """YAML's bare `off` parses as False — normalised to 'off' string."""
        from gateway.display_config import resolve_display_setting

        config = {"display": {"tool_progress": False}}
        assert resolve_display_setting(config, "telegram", "tool_progress") == "off"

    def test_only_long_running_visibility_accepts_generic_mode(self):
        from gateway.display_config import resolve_display_setting

        config = {
            "display": {
                "platforms": {
                    "whatsapp": {
                        "thinking_progress": "generic",
                        "interim_assistant_messages": "generic",
                        "long_running_notifications": "generic",
                    }
                }
            }
        }
        assert resolve_display_setting(config, "whatsapp", "thinking_progress") is False
        assert resolve_display_setting(config, "whatsapp", "interim_assistant_messages") is False
        assert resolve_display_setting(config, "whatsapp", "long_running_notifications") == "generic"

    def test_thinking_progress_string_false_normalised_to_false(self):
        from gateway.display_config import resolve_display_setting

        config = {"display": {"platforms": {"whatsapp": {"thinking_progress": "false"}}}}
        assert resolve_display_setting(config, "whatsapp", "thinking_progress") is False

# ---------------------------------------------------------------------------
# Built-in platform defaults (tier system)
# ---------------------------------------------------------------------------


def assert_keeps_platform_display_defaults(cfg):
    """Every platform resolves every tier key (and tool_progress) exactly as with no config at all.

    Shared by every config seeder's regression test: a seeded global ``display.<key>`` beats each
    platform tier, because the gateway loader merges no DEFAULT_CONFIG (#121230)."""
    from gateway.display_config import _PLATFORM_DEFAULTS, _platform_defaults, resolve_display_setting, resolve_tool_progress
    from gateway.platform_registry import platform_registry
    from hermes_cli.plugins import discover_plugins

    # Core-only rows plus every plugin platform that declares display defaults on its PlatformEntry.
    discover_plugins()
    platforms = set(_PLATFORM_DEFAULTS) | {e.name for e in platform_registry.all_entries() if e.display_tier}
    tier_keys = {key for platform in platforms for key in _platform_defaults(platform)}
    for platform in sorted(platforms):
        assert resolve_tool_progress(cfg, platform) == resolve_tool_progress({}, platform), platform
        for key in tier_keys:
            assert resolve_display_setting(cfg, platform, key) == resolve_display_setting({}, platform, key), (
                platform, key)


class TestInstallerSeededConfigThroughGatewayResolver:
    """Regression for #121230: a fresh install copies cli-config.yaml.example to config.yaml, and the
    gateway then rendered reasoning into QQBot/Telegram/... because the template pinned a global
    ``display.show_reasoning: true`` over every platform's ``False`` default.
    """

    @staticmethod
    def _seed_like_installer(home):
        import shutil
        from pathlib import Path

        template = Path(__file__).resolve().parents[2] / "cli-config.yaml.example"
        home.mkdir(parents=True, exist_ok=True)
        shutil.copy(template, home / "config.yaml")
        return home / "config.yaml"

    def test_shipped_template_keeps_every_platform_default(self, tmp_path):
        """The installers, the Docker first boot and ``doctor --fix`` copy cli-config.yaml.example
        verbatim, so an uncommented ``display.<key>`` there becomes an explicit global value."""
        from gateway.config import Platform
        from gateway.run import _load_gateway_config, _resolve_gateway_display_bool

        seeded = _load_gateway_config(self._seed_like_installer(tmp_path / "hermes-home"))
        assert "display" in seeded  # the loader fails open to {}, which would pass vacuously

        assert_keeps_platform_display_defaults(seeded)
        # ...and through the resolver the gateway turn actually calls (same arguments as gateway/run_turn.py).
        assert _resolve_gateway_display_bool(
            seeded, "telegram", "show_reasoning", default=False, platform=Platform.TELEGRAM,
            require_platform_override_for={Platform.MATTERMOST},
        ) is False

    def test_explicit_global_opt_in_still_reaches_gateway_platforms(self, tmp_path):
        """Control: an operator who deliberately writes ``display.show_reasoning: true`` still gets it (#7148)."""
        from gateway.config import Platform
        from gateway.run import _load_gateway_config, _resolve_gateway_display_bool

        (tmp_path / "config.yaml").write_text("display:\n  show_reasoning: true\n")
        cfg = _load_gateway_config(tmp_path / "config.yaml")
        assert _resolve_gateway_display_bool(
            cfg, "telegram", "show_reasoning", default=False, platform=Platform.TELEGRAM,
            require_platform_override_for={Platform.MATTERMOST},
        ) is True


# ---------------------------------------------------------------------------
# show_credits: per-platform credit-notice toggle
# ---------------------------------------------------------------------------

class TestShowCredits:
    """show_credits gates routine per-turn credit notices, on by default for
    edit-capable tiers and off for no-edit / batch tiers."""

    @staticmethod
    def _tier_expectations():
        """Every core-only surface and registered platform with its expected show_credits.

        Derived from the tier tables and registry, never a fixed platform list.
        """
        from gateway.display_config import _GLOBAL_DEFAULTS, _PLATFORM_DEFAULTS, _TIERS
        from gateway.platform_registry import platform_registry
        from hermes_cli.plugins import discover_plugins

        discover_plugins()
        expected = {name: defaults.get("show_credits", _GLOBAL_DEFAULTS["show_credits"])
                    for name, defaults in _PLATFORM_DEFAULTS.items()}
        for entry in platform_registry.all_entries():
            tier = _TIERS.get(str(entry.display_tier or "").lower(), {})
            overrides = entry.display_overrides or {}
            expected[entry.name] = overrides.get(
                "show_credits", tier.get("show_credits", _GLOBAL_DEFAULTS["show_credits"]))
        return expected

    def test_overrideable_and_global_default_on(self):
        from gateway.display_config import OVERRIDEABLE_KEYS, _GLOBAL_DEFAULTS

        assert "show_credits" in OVERRIDEABLE_KEYS
        assert _GLOBAL_DEFAULTS["show_credits"] is True

    def test_tiers_default_on_for_editing_tiers_and_off_for_no_edit_tiers(self):
        from gateway.display_config import _TIERS

        assert _TIERS["high"]["show_credits"] is True
        assert _TIERS["medium"]["show_credits"] is True
        assert _TIERS["low"]["show_credits"] is False
        assert _TIERS["minimal"]["show_credits"] is False

    def test_every_platform_resolves_to_its_tier_default(self):
        """Edit-capable tiers keep the credit footer; no-edit / batch tiers suppress it."""
        from gateway.display_config import resolve_display_setting

        expected = self._tier_expectations()
        assert expected  # core-only surfaces are always present
        for name, value in sorted(expected.items()):
            assert resolve_display_setting({}, name, "show_credits") is value, name

    def test_unknown_platform_falls_back_to_global_default(self):
        """A platform with no registered tier resolves to the global default (True)."""
        from gateway.display_config import resolve_display_setting

        assert resolve_display_setting({}, "not-a-registered-platform", "show_credits") is True

    def test_per_platform_override_beats_tier(self):
        """display.platforms.<platform>.show_credits overrides the tier default."""
        from gateway.display_config import resolve_display_setting

        off_on_telegram = {"display": {"platforms": {"telegram": {"show_credits": False}}}}
        assert resolve_display_setting(off_on_telegram, "telegram", "show_credits") is False

        on_on_signal = {"display": {"platforms": {"signal": {"show_credits": True}}}}
        assert resolve_display_setting(on_on_signal, "signal", "show_credits") is True

    def test_global_config_beats_tier(self):
        """display.show_credits applies to platforms without a per-platform override."""
        from gateway.display_config import resolve_display_setting

        config = {"display": {"show_credits": False}}
        assert resolve_display_setting(config, "telegram", "show_credits") is False

    def test_yaml_bare_off_normalised_to_false(self):
        """YAML 1.1 bare 'off'/'no' and string truthy values normalise correctly."""
        from gateway.display_config import resolve_display_setting

        off = {"display": {"platforms": {"telegram": {"show_credits": "off"}}}}
        assert resolve_display_setting(off, "telegram", "show_credits") is False

        on = {"display": {"platforms": {"signal": {"show_credits": "yes"}}}}
        assert resolve_display_setting(on, "signal", "show_credits") is True


ROUTINE_CREDIT_KEYS = (
    "credits.usage", "credits.grant_spent", "credits.window.hour", "credits.window.week",
)
NEVER_GATED_KEYS = (
    "credits.depleted", "credits.restored", "credits.window_limit", "credits.window_payg",
    "credits.some_future_notice", "some.other.notice", "",
)


class TestShouldShowCreditNotice:
    """should_show_credit_notice() is the single gating decision shared by the
    gateway and CLI render paths: only the explicit routine credit keys honor
    show_credits; everything else (including critical and unknown keys) is never gated."""

    def test_only_routine_credit_keys_are_filtered(self):
        """show_credits off suppresses exactly the routine balance cues."""
        from gateway.display_config import should_show_credit_notice

        off = {"display": {"platforms": {"telegram": {"show_credits": False}}}}
        for key in ROUTINE_CREDIT_KEYS:
            assert should_show_credit_notice(off, "telegram", key) is False, key

    def test_critical_and_unknown_notices_are_never_gated(self):
        """Depletion, restored, the usage-window hard stop (credits.window_limit),
        the paid-spending transition (credits.window_payg), unknown credit keys and
        non-credit notices always pass even when show_credits is off."""
        from gateway.display_config import should_show_credit_notice

        off = {"display": {"platforms": {"telegram": {"show_credits": False}}}}
        for key in NEVER_GATED_KEYS:
            assert should_show_credit_notice(off, "telegram", key) is True, key

    def test_routine_credit_notices_follow_tier_default(self):
        """Routine keys follow show_credits: on for high/medium tiers, off for low/minimal."""
        from gateway.display_config import should_show_credit_notice
        from gateway.platform_registry import platform_registry

        expected = TestShowCredits._tier_expectations()
        checked_true = checked_false = False
        for name, value in sorted(expected.items()):
            for key in ROUTINE_CREDIT_KEYS:
                assert should_show_credit_notice({}, name, key) is value, (name, key)
            checked_true |= value is True
            checked_false |= value is False
        assert checked_true and checked_false
        assert platform_registry.all_entries()

    def test_per_platform_override_controls_routine_notices(self):
        """Explicit per-platform show_credits flips routine notices either way."""
        from gateway.display_config import should_show_credit_notice

        off = {"display": {"platforms": {"telegram": {"show_credits": False}}}}
        assert should_show_credit_notice(off, "telegram", "credits.grant_spent") is False

        on = {"display": {"platforms": {"signal": {"show_credits": True}}}}
        assert should_show_credit_notice(on, "signal", "credits.grant_spent") is True

    def test_render_filter_is_orthogonal_to_global_credits_notices_gate(self):
        """Precedence contract: this render filter does NOT re-read the global
        display.credits_notices switch. That switch gates emission upstream in
        AIAgent._emit_credits_notices (covered by
        tests/run_agent/test_credits_notices_toggle.py: credits_notices=false
        emits nothing, including depleted). The two gates are separate layers."""
        from gateway.display_config import should_show_credit_notice

        cfg = {
            "display": {
                "credits_notices": False,  # upstream emit gate; not this filter's concern
                "platforms": {"signal": {"show_credits": True}},
            }
        }
        assert should_show_credit_notice(cfg, "signal", "credits.depleted") is True
        assert should_show_credit_notice(cfg, "signal", "credits.grant_spent") is True

    def test_diagnostic_suppression_still_hides_credit_notices(self):
        """Precedence contract: show_credits True never bypasses
        display.suppress_warning_notifications. is_diagnostic_notice classifies every
        credits.* notice as diagnostic, so render_notification drops it when muted."""
        from types import SimpleNamespace
        from gateway.display_config import should_show_credit_notice
        from gateway.warning_notifications import is_diagnostic_notice, render_notification

        notice = SimpleNamespace(level="warning", key="credits.depleted")
        assert is_diagnostic_notice(notice) is True

        muted = {"display": {"platforms": {"telegram": {"suppress_warning_notifications": True}}}}
        assert should_show_credit_notice(muted, "telegram", "credits.depleted") is True
        calls = []
        assert render_notification(lambda: calls.append("rendered"), platform="telegram",
                                    diagnostic=is_diagnostic_notice(notice), user_config=muted) is False
        assert calls == []

        unmuted = {"display": {"platforms": {"telegram": {"suppress_warning_notifications": False}}}}
        assert render_notification(lambda: calls.append("rendered"), platform="telegram",
                                    diagnostic=is_diagnostic_notice(notice), user_config=unmuted) is True
        assert calls == ["rendered"]


class TestShowCreditsThroughConfigLoaders:
    """The setting is registered in DEFAULT_CONFIG as null so merged configs keep
    tier inheritance, and reaches the surfaces through their real loaders."""

    @staticmethod
    def _load_merged(tmp_path, monkeypatch, yaml_text):
        import hermes_cli.config as config_module

        home = tmp_path / "home"
        home.mkdir(parents=True, exist_ok=True)
        (home / "config.yaml").write_text(yaml_text, encoding="utf-8")
        monkeypatch.setenv("HERMES_HOME", str(home))
        config_module._LOAD_CONFIG_CACHE.clear()
        config_module._RAW_CONFIG_CACHE.clear()
        try:
            return config_module.load_config()
        finally:
            config_module._LOAD_CONFIG_CACHE.clear()
            config_module._RAW_CONFIG_CACHE.clear()

    def test_default_config_registers_null_so_tiers_still_inherit(self, tmp_path, monkeypatch):
        from gateway.display_config import resolve_display_setting

        cfg = self._load_merged(tmp_path, monkeypatch, "{}\n")
        assert cfg["display"]["show_credits"] is None
        for name, value in sorted(TestShowCredits._tier_expectations().items()):
            assert resolve_display_setting(cfg, name, "show_credits") is value, name

    def test_cli_loader_reads_the_global_setting(self, tmp_path, monkeypatch):
        from gateway.display_config import should_show_credit_notice

        cfg = self._load_merged(tmp_path, monkeypatch, "display:\n  show_credits: false\n")
        assert cfg["display"]["show_credits"] is False
        assert should_show_credit_notice(cfg, "cli", "credits.grant_spent") is False
        assert should_show_credit_notice(cfg, "cli", "credits.depleted") is True

    def test_gateway_loader_reads_the_platform_setting(self, tmp_path):
        from gateway.display_config import should_show_credit_notice
        from gateway.run import _load_gateway_config

        config_path = tmp_path / "config.yaml"
        config_path.write_text(
            "display:\n  platforms:\n    telegram:\n      show_credits: false\n", encoding="utf-8")
        cfg = _load_gateway_config(config_path)
        assert should_show_credit_notice(cfg, "telegram", "credits.usage") is False


# ---------------------------------------------------------------------------
# Config migration: tool_progress_overrides → display.platforms
# ---------------------------------------------------------------------------

class TestConfigMigration:
    """Version 16 migration moves tool_progress_overrides into display.platforms."""

    def test_migration_creates_platforms_entries(self, tmp_path, monkeypatch):
        """Old overrides are migrated into display.platforms.<plat>.tool_progress."""
        import hermes_yaml as yaml

        config_path = tmp_path / "config.yaml"
        config = {
            "_config_version": 15,
            "display": {
                "tool_progress_overrides": {
                    "signal": "off",
                    "telegram": "all",
                },
            },
        }
        config_path.write_text(yaml.safe_dump(config), encoding="utf-8")

        monkeypatch.setenv("HERMES_HOME", str(tmp_path))
        # Re-import to pick up the new HERMES_HOME
        import importlib
        import hermes_cli.config as cfg_mod
        importlib.reload(cfg_mod)

        cfg_mod.migrate_config(interactive=False, quiet=True)
        # Re-read config
        updated = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        platforms = updated.get("display", {}).get("platforms", {})
        assert platforms.get("signal", {}).get("tool_progress") == "off"
        assert platforms.get("telegram", {}).get("tool_progress") == "all"

# ---------------------------------------------------------------------------
# Streaming per-platform (None = follow global)
# ---------------------------------------------------------------------------

class TestStreamingPerPlatform:
    """Streaming per-platform override semantics."""

    def test_explicit_false_disables(self):
        """Explicit False disables streaming for that platform."""
        from gateway.display_config import resolve_display_setting

        config = {
            "display": {
                "platforms": {"telegram": {"streaming": False}},
            }
        }
        assert resolve_display_setting(config, "telegram", "streaming") is False

# ---------------------------------------------------------------------------
# cleanup_progress — opt-in deletion of temporary progress bubbles
# ---------------------------------------------------------------------------

class TestCleanupProgress:
    """``cleanup_progress`` is off by default and resolvable per-platform."""

    def test_yaml_true_string_normalises_to_true(self):
        """String 'true'/'yes'/'on' all resolve to True."""
        from gateway.display_config import resolve_display_setting

        for val in ("true", "yes", "on", "1"):
            config = {
                "display": {
                    "platforms": {"telegram": {"cleanup_progress": val}},
                }
            }
            assert resolve_display_setting(config, "telegram", "cleanup_progress") is True, val


class TestGatewayNoticeCallbackShowCredits:
    """The gateway platform notice callback honors show_credits per platform."""

    def test_show_credits_off_drops_routine_notice_keeps_depletion(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        from gateway.config import Platform
        from gateway.run_turn_runner import TurnRunner
        from gateway.session import SessionSource
        from gateway.turn_context import TurnContext

        scheduled = []
        ctx = TurnContext(
            source=SessionSource(platform=Platform.TELEGRAM, chat_id="c1"),
            user_config={"display": {"platforms": {"telegram": {"show_credits": False}}}},
            mute_notification_reply=False,
        )
        holder = SimpleNamespace(
            _ctx=ctx,
            _status_live=lambda: True,
            _schedule=lambda coro, *args: scheduled.append(coro),
            _runner=SimpleNamespace(_deliver_platform_notice=lambda *args: "notice-send"),
        )
        with patch("gateway.run.render_notice_line", lambda notice: notice.text):
            TurnRunner._notice_callback_sync(
                holder, SimpleNamespace(level="info", text="• Grant spent · $5.00 top-up left",
                                         key="credits.grant_spent"))
            assert scheduled == []
            TurnRunner._notice_callback_sync(
                holder, SimpleNamespace(level="error", text="✕ Credit access paused",
                                         key="credits.depleted"))
        assert len(scheduled) == 1

    def test_non_credit_notice_never_gated(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        from gateway.config import Platform
        from gateway.run_turn_runner import TurnRunner
        from gateway.session import SessionSource
        from gateway.turn_context import TurnContext

        scheduled = []
        ctx = TurnContext(
            source=SessionSource(platform=Platform.TELEGRAM, chat_id="c1"),
            user_config={"display": {"platforms": {"telegram": {"show_credits": False}}}},
            mute_notification_reply=False,
        )
        holder = SimpleNamespace(
            _ctx=ctx,
            _status_live=lambda: True,
            _schedule=lambda coro, *args: scheduled.append(coro),
            _runner=SimpleNamespace(_deliver_platform_notice=lambda *args: "notice-send"),
        )
        with patch("gateway.run.render_notice_line", lambda notice: notice.text):
            TurnRunner._notice_callback_sync(
                holder, SimpleNamespace(level="info", text="Memory updated", key="memory.updated"))
        assert len(scheduled) == 1

    def test_show_credits_off_keeps_window_payg_and_drops_window_heads_up(self):
        """The paid-spending transition (credits.window_payg) is a critical notice and
        still delivers; the 90% allowance heads-up (credits.window.<id>) is already
        dropped by the pre-existing chat skip."""
        from types import SimpleNamespace
        from unittest.mock import patch
        from gateway.config import Platform
        from gateway.run_turn_runner import TurnRunner
        from gateway.session import SessionSource
        from gateway.turn_context import TurnContext

        scheduled = []
        ctx = TurnContext(
            source=SessionSource(platform=Platform.TELEGRAM, chat_id="c1"),
            user_config={"display": {"platforms": {"telegram": {"show_credits": False}}}},
            mute_notification_reply=False,
        )
        holder = SimpleNamespace(
            _ctx=ctx,
            _status_live=lambda: True,
            _schedule=lambda coro, *args: scheduled.append(coro),
            _runner=SimpleNamespace(_deliver_platform_notice=lambda *args: "notice-send"),
        )
        with patch("gateway.run.render_notice_line", lambda notice: notice.text):
            TurnRunner._notice_callback_sync(
                holder, SimpleNamespace(level="warn", text="• Now using credits",
                                         key="credits.window_payg"))
            TurnRunner._notice_callback_sync(
                holder, SimpleNamespace(level="warn", text="⚠ 90% of your daily limit used",
                                         key="credits.window.day"))
        assert len(scheduled) == 1

    def test_suppress_warning_notifications_still_hides_credit_notices(self):
        """show_credits is a render filter only: suppress_warning_notifications still
        drops credit notices as diagnostics, even depleted ones."""
        from types import SimpleNamespace
        from unittest.mock import patch
        from gateway.config import Platform
        from gateway.run_turn_runner import TurnRunner
        from gateway.session import SessionSource
        from gateway.turn_context import TurnContext

        scheduled = []
        ctx = TurnContext(
            source=SessionSource(platform=Platform.TELEGRAM, chat_id="c1"),
            user_config={"display": {"platforms": {"telegram": {
                "show_credits": True, "suppress_warning_notifications": True}}}},
            mute_notification_reply=False,
        )
        holder = SimpleNamespace(
            _ctx=ctx,
            _status_live=lambda: True,
            _schedule=lambda coro, *args: scheduled.append(coro),
            _runner=SimpleNamespace(_deliver_platform_notice=lambda *args: "notice-send"),
        )
        with patch("gateway.run.render_notice_line", lambda notice: notice.text):
            TurnRunner._notice_callback_sync(
                holder, SimpleNamespace(level="error", text="✕ Credit access paused",
                                         key="credits.depleted"))
            TurnRunner._notice_callback_sync(
                holder, SimpleNamespace(level="info", text="• Grant spent · $5.00 top-up left",
                                         key="credits.grant_spent"))
        assert scheduled == []