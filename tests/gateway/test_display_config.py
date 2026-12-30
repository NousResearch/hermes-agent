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
    """show_credits gates per-turn credit notices, on by default for
    edit-capable tiers and off for no-edit / batch tiers."""

    def test_overrideable_and_global_default_on(self):
        from gateway.display_config import OVERRIDEABLE_KEYS, _GLOBAL_DEFAULTS

        assert "show_credits" in OVERRIDEABLE_KEYS
        assert _GLOBAL_DEFAULTS["show_credits"] is True

    def test_high_and_medium_tiers_default_on(self):
        """Edit-capable, desktop/personal platforms keep the credit footer."""
        from hermes_cli.plugins import discover_plugins
        from gateway.display_config import resolve_display_setting

        discover_plugins()  # platform tiers ship on each PlatformEntry (display_tier)
        for plat in ("telegram", "discord", "slack", "mattermost", "matrix", "whatsapp"):
            assert resolve_display_setting({}, plat, "show_credits") is True, plat

    def test_low_and_minimal_tiers_default_off(self):
        """No-edit / per-message-cost / batch platforms suppress it by default."""
        from hermes_cli.plugins import discover_plugins
        from gateway.display_config import resolve_display_setting

        discover_plugins()
        for plat in ("signal", "bluebubbles", "photon", "whatsapp_cloud", "email", "sms", "webhook"):
            assert resolve_display_setting({}, plat, "show_credits") is False, plat

    def test_unknown_platform_falls_back_to_global_default(self):
        """A platform with no registered tier resolves to the global default
        (True) until it is given a tier."""
        from gateway.display_config import resolve_display_setting

        assert resolve_display_setting({}, "sendblue", "show_credits", True) is True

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
        # telegram has no per-platform override here → global False wins over tier True.
        assert resolve_display_setting(config, "telegram", "show_credits") is False

    def test_yaml_bare_off_normalised_to_false(self):
        """YAML 1.1 bare 'off'/'no' and string truthy values normalise correctly."""
        from gateway.display_config import resolve_display_setting

        off = {"display": {"platforms": {"telegram": {"show_credits": "off"}}}}
        assert resolve_display_setting(off, "telegram", "show_credits") is False

        on = {"display": {"platforms": {"signal": {"show_credits": "yes"}}}}
        assert resolve_display_setting(on, "signal", "show_credits") is True


class TestShouldShowCreditNotice:
    """should_show_credit_notice() is the single gating decision shared by the
    gateway and CLI render paths: routine credit notices honor show_credits,
    depletion/restored always pass, non-credit notices are never gated."""

    def test_non_credit_notice_always_shown(self):
        """A notice whose key is not a credits.* key is never gated, even on a
        platform with show_credits off."""
        from gateway.display_config import should_show_credit_notice

        # signal is a low tier (show_credits False) but this isn't a credit notice.
        assert should_show_credit_notice({}, "signal", "some.other.notice") is True
        assert should_show_credit_notice({}, "signal", "") is True

    def test_depleted_and_restored_always_shown(self):
        """Depletion / restored bypass the toggle so a muted platform still learns
        the agent stopped (or resumed) for credit reasons."""
        from gateway.display_config import should_show_credit_notice

        for plat in ("signal", "sms", "telegram"):
            assert should_show_credit_notice({}, plat, "credits.depleted") is True, plat
            assert should_show_credit_notice({}, plat, "credits.restored") is True, plat

    def test_routine_credit_notices_follow_tier_default(self):
        """grant_spent / usage band follow show_credits: on for high/medium,
        off for low/minimal."""
        from hermes_cli.plugins import discover_plugins
        from gateway.display_config import should_show_credit_notice

        discover_plugins()
        for key in ("credits.grant_spent", "credits.usage"):
            assert should_show_credit_notice({}, "telegram", key) is True, key
            assert should_show_credit_notice({}, "discord", key) is True, key
            assert should_show_credit_notice({}, "signal", key) is False, key
            assert should_show_credit_notice({}, "sms", key) is False, key

    def test_per_platform_override_controls_routine_notices(self):
        """Explicit per-platform show_credits flips routine notices either way."""
        from gateway.display_config import should_show_credit_notice

        off = {"display": {"platforms": {"telegram": {"show_credits": False}}}}
        assert should_show_credit_notice(off, "telegram", "credits.grant_spent") is False

        on = {"display": {"platforms": {"signal": {"show_credits": True}}}}
        assert should_show_credit_notice(on, "signal", "credits.grant_spent") is True

    def test_override_does_not_suppress_depletion(self):
        """Even with show_credits off, depletion still shows."""
        from gateway.display_config import should_show_credit_notice

        off = {"display": {"platforms": {"sms": {"show_credits": False}}}}
        assert should_show_credit_notice(off, "sms", "credits.depleted") is True

    def test_render_filter_is_orthogonal_to_global_credits_notices_gate(self):
        """Precedence contract: this render filter does NOT re-read the global
        display.credits_notices switch. That switch gates emission upstream in
        AIAgent._emit_credits_notices (covered by
        tests/run_agent/test_credits_notices_toggle.py: credits_notices=false
        emits nothing, including depleted). Here, a config with credits_notices
        false must not change this filter's decisions: it only ever sees notices
        that were already emitted, so it keeps honoring show_credits and always
        passes depleted/restored. The two gates are separate layers."""
        from gateway.display_config import should_show_credit_notice

        cfg = {
            "display": {
                "credits_notices": False,  # upstream emit gate; not this filter's concern
                "platforms": {"signal": {"show_credits": True}},
            }
        }
        # Depleted passes regardless of the (upstream) global gate value here.
        assert should_show_credit_notice(cfg, "signal", "credits.depleted") is True
        # Routine still follows the per-platform show_credits (True), unaffected
        # by credits_notices being false in the same config blob.
        assert should_show_credit_notice(cfg, "signal", "credits.grant_spent") is True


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
