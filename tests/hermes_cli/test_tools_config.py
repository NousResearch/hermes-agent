"""Tests for hermes_cli.tools_config platform tool persistence."""

import logging
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from hermes_cli.nous_account import NousPortalAccountInfo, NousToolAccessInfo
from hermes_cli.nous_subscription import NousSubscriptionFeatures
from hermes_cli.tools_config import (
    _apply_toolset_change, _checklist_toolset_keys, _run_post_setup, _save_platform_tools, _toolset_has_keys,
    TOOL_CATEGORIES, _visible_providers, tools_command)
from tools.toolsets import _DEFAULT_OFF_TOOLSETS, _RECENTLY_SHIPPED_TOOLSETS, _get_platform_tools, CONFIGURABLE_TOOLSETS




def test_all_invalid_platform_toolsets_logs_runtime_warning(caplog):
    """#38798: an explicit platform config whose toolset names are all invalid
    (e.g. 'not-a-real-toolset' instead of 'hermes-cli') must warn at resolve
    time so an already-corrupted config is caught at runtime, not just during
    migration. (The legacy 'hermes' alias resolves via _LEGACY_TOOLSET_ALIASES
    since #41579, so it is no longer an invalid name.)"""
    import tools.toolsets as _tc
    # The runtime warning fires once per platform per process; clear the guard
    # so this test is deterministic regardless of prior resolutions.
    _tc._warned_invalid_platform_toolsets.discard("cli")
    config = {"platform_toolsets": {"cli": ["not-a-real-toolset"]}}

    with caplog.at_level(logging.WARNING, logger="tools.toolsets"):
        _get_platform_tools(config, "cli")

    warnings = [r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING]
    assert any("#38798" in m and "not-a-real-toolset" in m for m in warnings), warnings


@pytest.mark.parametrize("platform", ["teams", "google_chat", "homeassistant"])
def test_unloaded_plugin_platform_toolset_no_runtime_warning(caplog, platform):
    """Bundled and catalog plugin-platform entries are valid before plugin loading."""
    import tools.toolsets as _tc

    _tc._warned_invalid_platform_toolsets.discard(platform)
    config = {"platform_toolsets": {platform: [f"hermes-{platform}"]}}

    with caplog.at_level(logging.WARNING, logger="tools.toolsets"):
        _get_platform_tools(config, platform)

    assert not any("#38798" in r.getMessage() for r in caplog.records)


def test_partially_valid_platform_toolsets_no_runtime_warning(caplog):
    """When at least one configured toolset is valid, tools still resolve, so
    the runtime zero-tools warning must not fire (the migration-time check still
    flags the individual bad name)."""
    config = {"platform_toolsets": {"cli": ["hermes-cli", "bogus"]}}

    with caplog.at_level(logging.WARNING, logger="tools.toolsets"):
        _get_platform_tools(config, "cli")

    assert not any("#38798" in r.getMessage() for r in caplog.records)


def test_null_platform_toolsets_fall_back_to_platform_default():
    """A YAML ``platform:`` value is absent, not an explicit empty list."""
    config = {"platform_toolsets": {"cli": None}}

    enabled = _get_platform_tools(config, "cli", include_default_mcp_servers=False)
    default_enabled = _get_platform_tools(
        {}, "cli", include_default_mcp_servers=False
    )

    assert enabled == default_enabled


def test_explicit_empty_platform_toolsets_merge_no_mcp_servers():
    """An explicitly saved empty list means zero toolsets and no MCP merge."""
    config = {
        "mcp_servers": {"claudius": {"url": "http://x"}, "evil": {"url": "http://y"}},
        "platform_toolsets": {"cli": []},
    }

    assert _get_platform_tools(config, "cli") == set()

    config["platform_toolsets"]["cli"] = ["no_mcp"]
    assert _get_platform_tools(config, "cli") == set()


def test_explicit_empty_gateway_platform_toolsets_keep_mcp_controls():
    """Only the explicit empty list is zero: an absent key still gets every enabled server, a named
    server still narrows to itself, and a non-empty list still inherits the enabled servers."""
    servers = {"alpha": {"url": "http://x"}, "beta": {"url": "http://y"}}

    assert _get_platform_tools({"mcp_servers": servers, "platform_toolsets": {"email": []}}, "email") == set()
    assert {"alpha", "beta"} <= _get_platform_tools({"mcp_servers": servers}, "email")
    assert _get_platform_tools(
        {"mcp_servers": servers, "platform_toolsets": {"email": ["terminal", "alpha"]}}, "email",
    ) == {"terminal", "alpha"}
    assert _get_platform_tools(
        {"mcp_servers": servers, "platform_toolsets": {"email": ["terminal"]}}, "email",
    ) == {"terminal", "alpha", "beta"}


def test_enable_on_string_platform_toolsets_keeps_listed_entries():
    """#115866: `hermes tools enable` must operate on the selection a list-literal
    string encodes — not re-baseline it on the platform default, which silently
    dropped the user's default-off entries (video, video_gen) on write."""
    config = {"platform_toolsets": {"telegram": '["browser", "terminal", "video", "video_gen"]'}}

    with patch("hermes_cli.tools_config.save_config"):
        _apply_toolset_change(config, "telegram", ["computer_use"], "enable")

    saved = config["platform_toolsets"]["telegram"]
    assert isinstance(saved, list)
    assert {"browser", "terminal", "video", "video_gen", "computer_use"} <= set(saved)


def test_malformed_list_string_platform_toolsets_warns_then_falls_back(caplog):
    """A string that does not parse as a list falls back to the platform default
    loudly: one warning naming the expected shape, never a silent substitution (#115866)."""
    import tools.toolsets as tc

    config = {"platform_toolsets": {"cli": '["web", terminal'}}
    tc._warned_invalid_platform_toolsets.discard("cli")

    with caplog.at_level("WARNING", logger="tools.toolsets"):
        enabled = _get_platform_tools(config, "cli", include_default_mcp_servers=False)
    default_enabled = _get_platform_tools({}, "cli", include_default_mcp_servers=False)

    assert enabled == default_enabled
    assert [r for r in caplog.records if "platform_toolsets.cli" in r.getMessage()
            and "expected a YAML list" in r.getMessage()]








# ─── #35527: platform-restricted default-off toolsets (discord/discord_admin)
# are stripped by _DEFAULT_OFF_TOOLSETS even when the user explicitly opts in
# via the platform's native composite. The composite ``hermes-discord``
# contains both ``discord`` and ``discord_admin`` tools, so configuring it is
# an explicit opt-in that should survive the default-off strip. ───────────────


def test_discord_toolsets_do_not_leak_to_other_platforms():
    """Layer 4 (guard): discord/discord_admin are platform-restricted — they
    must never appear on a non-discord platform even when that platform is
    explicitly configured."""
    config = {"platform_toolsets": {"telegram": ["hermes-telegram", "discord"]}}
    enabled = _get_platform_tools(config, "telegram")
    assert "discord" not in enabled
    assert "discord_admin" not in enabled






def test_get_platform_tools_legacy_hermes_alias_expands():
    """Legacy ``"hermes"`` toolset name must expand to ``"hermes-cli"`` and
    ``"hermes-api-server"`` so that tools are not silently dropped.

    Regression test for issue #41579.
    """
    config = {"platform_toolsets": {"cli": ["hermes", "kanban"]}}

    enabled = _get_platform_tools(config, "cli", include_default_mcp_servers=False)

    # Must resolve to the same toolset as a plain "hermes-cli" config.
    reference = _get_platform_tools(
        {"platform_toolsets": {"cli": ["hermes-cli", "kanban"]}},
        "cli",
        include_default_mcp_servers=False,
    )
    assert enabled == reference
    # Sanity: something was actually enabled. ``kanban`` IS in _DEFAULT_OFF_TOOLSETS
    # on current main (#3d7f773bb4) but an explicitly listed name is an opt-in that
    # survives the subtraction, so disjointness no longer holds here.
    assert enabled


def test_toolset_has_keys_for_vision_accepts_codex_auth(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    (tmp_path / "auth.json").write_text(
        '{"active_provider":"openai-codex","providers":{"openai-codex":{"tokens":{"access_token": "codex-...oken","refresh_token": "codex-...oken"}}}}'
    )
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    monkeypatch.setattr(
        "agent.auxiliary_client.resolve_vision_provider_client",
        lambda: ("openai-codex", object(), "gpt-4.1"),
    )

    assert _toolset_has_keys("vision") is True


def _one_plugin_toolset(monkeypatch, key="homeassistant"):
    import tools.toolsets as _ts
    monkeypatch.setattr(_ts, "_plugin_toolset_view", lambda: ({key}, {}))
    monkeypatch.setattr(_ts, "_get_plugin_toolset_keys", lambda: {key})
    monkeypatch.setattr("hermes_cli.tools_config._get_plugin_toolset_keys", lambda: {key})


def test_a_save_that_never_offered_a_plugin_toolset_leaves_it_default_on(monkeypatch):
    """#165292: a save whose enabled set never included a default-on plugin toolset (a stale plugin
    cache, a builtin-only toggle) must not record it as known, or it reads as declined forever."""
    _one_plugin_toolset(monkeypatch)
    config = {}
    assert "homeassistant" in _get_platform_tools(config, "cli", include_default_mcp_servers=False)

    _save_platform_tools(config, "cli", {"web", "terminal"})
    _save_platform_tools(config, "cli", set(_get_platform_tools(config, "cli", include_default_mcp_servers=False)))

    assert "homeassistant" in _get_platform_tools(config, "cli", include_default_mcp_servers=False)


def test_an_offered_and_unchecked_plugin_toolset_stays_off_across_later_saves(monkeypatch, caplog):
    """A real opt-out (row shown, left unchecked) stays off, including through a later save that did
    not show the row, and logs a once-per-profile INFO diagnostic on ``tools.toolsets``."""
    import logging
    import tools.toolsets as _ts

    _one_plugin_toolset(monkeypatch)
    monkeypatch.setattr(_ts, "_warned_known_plugin_disabled", set())
    config = {}
    _save_platform_tools(config, "cli", {"web"}, offered_plugin_toolset_keys={"homeassistant"})
    _save_platform_tools(config, "cli", {"web", "terminal"})

    with caplog.at_level(logging.INFO, logger="tools.toolsets"):
        first = _get_platform_tools(config, "cli", include_default_mcp_servers=False)
        second = _get_platform_tools(config, "cli", include_default_mcp_servers=False)

    assert "homeassistant" not in first
    assert "homeassistant" not in second
    assert config["known_plugin_toolsets"]["cli"] == ["homeassistant"]
    matching = [
        r for r in caplog.records
        if r.name == "tools.toolsets" and r.levelno == logging.INFO
        and "known_plugin_toolsets.cli" in r.getMessage()
        and "homeassistant" in r.getMessage() and "platform_toolsets.cli" in r.getMessage()
    ]
    assert len(matching) == 1


def test_known_plugin_optout_diagnostic_is_profile_scoped_and_skips_default_off_or_unscoped(
    monkeypatch, caplog, tmp_path,
):
    """Multiplexed profiles deduplicate the hidden-plugin diagnostic independently via
    ``hermes_home_key()``, while default-off, platform-scoped, wildcard ``all``, and malformed
    ``known_plugin_toolsets`` shapes behave safely."""
    import logging
    import tools.toolsets as _ts
    from hermes_constants import reset_hermes_home_override, set_hermes_home_override

    monkeypatch.setattr(_ts, "_warned_known_plugin_disabled", set())
    monkeypatch.setattr(
        _ts,
        "_plugin_toolset_view",
        lambda: ({"homeassistant", "spotify", "tg_only"}, {"tg_only": frozenset({"telegram"})}),
    )
    monkeypatch.setattr(_ts, "_get_plugin_toolset_keys", lambda: {"homeassistant", "spotify", "tg_only"})
    config = {
        "platform_toolsets": {"cli": ["web"]},
        "known_plugin_toolsets": {"cli": ["homeassistant", "spotify", "tg_only"]},
    }

    profile_a, profile_b = tmp_path / "profile-a", tmp_path / "profile-b"
    profile_a.mkdir()
    profile_b.mkdir()

    def _optout_messages(records):
        return [
            r.getMessage() for r in records
            if r.name == "tools.toolsets" and r.levelno == logging.INFO
            and "known_plugin_toolsets." in r.getMessage()
        ]

    counts = []
    with caplog.at_level(logging.INFO, logger="tools.toolsets"):
        for home in (profile_a, profile_a, profile_b, profile_b):
            tok = set_hermes_home_override(home)
            try:
                enabled = _get_platform_tools(config, "cli", include_default_mcp_servers=False)
                assert not (enabled & {"homeassistant", "spotify", "tg_only"})
            finally:
                reset_hermes_home_override(tok)
            counts.append(len(_optout_messages(caplog.records)))

        assert counts == [1, 1, 2, 2]
        messages = _optout_messages(caplog.records)
        assert all("homeassistant" in m and "platform_toolsets.cli" in m for m in messages)
        assert not any("spotify" in m or "tg_only" in m for m in messages)

        # Wildcards ``all`` / ``*`` expose registered plugin tools via passthrough: no false opt-out log.
        for wildcard in ("all", "*"):
            monkeypatch.setattr(_ts, "_warned_known_plugin_disabled", set())
            caplog.clear()
            wildcard_cfg = {
                "platform_toolsets": {"cli": [wildcard]},
                "known_plugin_toolsets": {"cli": ["homeassistant"]},
            }
            assert wildcard in _get_platform_tools(wildcard_cfg, "cli", include_default_mcp_servers=False)
            assert _optout_messages(caplog.records) == []

    # Malformed known_plugin_toolsets shapes must not crash, flip mapping-key exclusions, or coerce non-strings.
    mapping_cfg = {"platform_toolsets": {"cli": ["web"]}, "known_plugin_toolsets": {"cli": {"homeassistant": False}}}
    assert "homeassistant" not in _get_platform_tools(mapping_cfg, "cli", include_default_mcp_servers=False)
    nested_cfg = {"platform_toolsets": {"cli": ["web"]}, "known_plugin_toolsets": {"cli": [["bad"], {"nested": 1}, "homeassistant"]}}
    assert "homeassistant" not in _get_platform_tools(nested_cfg, "cli", include_default_mcp_servers=False)
    scalar_cfg = {"platform_toolsets": {"cli": ["web"]}, "known_plugin_toolsets": "corrupt"}
    assert "homeassistant" in _get_platform_tools(scalar_cfg, "cli", include_default_mcp_servers=False)
    monkeypatch.setattr(_ts, "_plugin_toolset_view", lambda: ({"123"}, {}))
    monkeypatch.setattr(_ts, "_get_plugin_toolset_keys", lambda: {"123"})
    int_cfg = {"platform_toolsets": {"cli": ["web"]}, "known_plugin_toolsets": {"cli": [123]}}
    assert "123" in _get_platform_tools(int_cfg, "cli", include_default_mcp_servers=False)


def test_save_platform_tools_preserves_mcp_server_names():
    """Ensure MCP server names are preserved when saving platform tools.

    Regression test for https://github.com/NousResearch/hermes-agent/issues/1247
    """
    config = {
        "platform_toolsets": {
            "cli": ["web", "terminal", "time", "github", "custom-mcp-server"]
        }
    }

    new_selection = {"web", "browser"}

    with patch("hermes_cli.tools_config.save_config"):
        _save_platform_tools(config, "cli", new_selection)

    saved_toolsets = config["platform_toolsets"]["cli"]

    assert "time" in saved_toolsets
    assert "github" in saved_toolsets
    assert "custom-mcp-server" in saved_toolsets
    assert "web" in saved_toolsets
    assert "browser" in saved_toolsets
    assert "terminal" not in saved_toolsets






















def test_first_install_nous_auto_configures_video_gen(monkeypatch):
    """When a Nous subscriber checks video_gen in the toolset checklist,
    apply_nous_managed_defaults must write video_gen.provider and
    video_gen.use_gateway so the FAL plugin can route through the gateway
    at runtime.  Regression test for the bug where video_gen was marked as
    auto-configured but no config was actually written."""
    monkeypatch.setattr("tools.tool_backend_helpers.managed_nous_tools_enabled", lambda: True)
    config = {
        "model": {"provider": "nous"},
        "platform_toolsets": {"cli": []},
    }
    for env_var in (
        "VOICE_TOOLS_OPENAI_KEY",
        "OPENAI_API_KEY",
        "ELEVENLABS_API_KEY",
        "FIRECRAWL_API_KEY",
        "FIRECRAWL_API_URL",
        "KEENABLE_API_KEY",
        "TAVILY_API_KEY",
        "PARALLEL_API_KEY",
        "BROWSERBASE_API_KEY",
        "BROWSERBASE_PROJECT_ID",
        "BROWSER_USE_API_KEY",
        "FAL_KEY",
    ):
        monkeypatch.delenv(env_var, raising=False)

    monkeypatch.setattr(
        "hermes_cli.tools_config._prompt_toolset_checklist",
        lambda *args, **kwargs: ({"video_gen"}, set()),
    )
    monkeypatch.setattr("hermes_cli.tools_config.save_config", lambda config: None)
    monkeypatch.setattr(
        "hermes_cli.tools_config._get_enabled_platforms",
        lambda: ["cli"],
    )
    monkeypatch.setattr(
        "hermes_cli.nous_subscription.get_nous_portal_account_info",
        lambda *args, **kwargs: NousPortalAccountInfo(
            logged_in=True,
            source="jwt",
            fresh=False,
            paid_service_access=True,
        ),
    )

    configured = []
    monkeypatch.setattr(
        "hermes_cli.tools_config._configure_toolset",
        lambda ts_key, config: configured.append(ts_key),
    )

    tools_command(first_install=True, config=config)

    assert config["video_gen"]["provider"] == "nous"
    assert "use_gateway" not in config["video_gen"]
    # video_gen should NOT appear in the manual configure list — it's auto-configured
    assert "video_gen" not in configured

# ── Platform / toolset consistency ────────────────────────────────────────────


class TestPlatformToolsetConsistency:
    """Every platform in tools_config.PLATFORMS must have a matching toolset."""

    def test_all_platforms_have_toolset_definitions(self):
        """Each platform's default_toolset must exist in TOOLSETS."""
        from tools.toolsets import PLATFORMS
        from tools.toolsets import TOOLSETS

        for platform, meta in PLATFORMS.items():
            ts_name = meta["default_toolset"]
            assert ts_name in TOOLSETS, (
                f"Platform {platform!r} references toolset {ts_name!r} "
                f"which is not defined in toolsets.py"
            )

    def test_gateway_toolset_includes_all_messaging_platforms(self):
        """hermes-gateway includes list should cover all messaging platforms."""
        from tools.toolsets import PLATFORMS
        from tools.toolsets import TOOLSETS

        gateway_includes = set(TOOLSETS["hermes-gateway"]["includes"])
        # Exclude non-messaging platforms from the check
        non_messaging = {"cli", "api_server", "cron"}
        for platform, meta in PLATFORMS.items():
            if platform in non_messaging:
                continue
            ts_name = meta["default_toolset"]
            assert ts_name in gateway_includes, (
                f"Platform {platform!r} toolset {ts_name!r} missing from "
                f"hermes-gateway includes"
            )

    def test_skills_config_covers_tools_config_platforms(self):
        """skills_config.PLATFORMS should have entries for all gateway platforms."""
        from tools.toolsets import PLATFORMS as TOOLS_PLATFORMS
        from hermes_cli.skills_config import PLATFORMS as SKILLS_PLATFORMS

        non_messaging = {"api_server"}
        for platform in TOOLS_PLATFORMS:
            if platform in non_messaging:
                continue
            assert platform in SKILLS_PLATFORMS, (
                f"Platform {platform!r} in tools_config but missing from "
                f"skills_config PLATFORMS"
            )


def test_numeric_mcp_server_name_does_not_crash_sorted():
    """YAML parses bare numeric keys (e.g. ``12306:``) as int.

    _get_platform_tools must normalise them to str so that sorted()
    on the returned set never raises TypeError on mixed int/str.

    Regression test for https://github.com/NousResearch/hermes-agent/issues/6901
    """
    config = {
        "platform_toolsets": {"cli": ["web", 12306]},
        "mcp_servers": {
            12306: {"url": "https://example.com/mcp"},
            "normal-server": {"url": "https://example.com/mcp2"},
        },
    }

    enabled = _get_platform_tools(config, "cli")

    # All names must be str — no int leaking through
    assert all(isinstance(name, str) for name in enabled), (
        f"Non-string toolset names found: {enabled}"
    )
    assert "12306" in enabled

    # sorted() must not raise TypeError
    sorted(enabled)


@pytest.mark.parametrize("listed", ["dead", "mcp-dead"])
def test_a_saved_disabled_mcp_server_does_not_enable_every_other_server(listed):
    """A disabled server in a saved list matched nothing and fell through to ALL enabled servers.
    It is still the user's explicit server selection: it stays off, and no other server is added."""
    config = {
        "platform_toolsets": {"cli": ["terminal", listed]},
        "mcp_servers": {
            "dead": {"url": "https://example.com/dead", "enabled": False},
            "live": {"url": "https://example.com/live"},
        },
    }

    enabled = _get_platform_tools(config, "cli")

    assert "terminal" in enabled
    assert not {"dead", "mcp-dead", "live"} & enabled, enabled


# ─── Imagegen Backend Picker Wiring ────────────────────────────────────────







class TestChromiumPostSetup:
    """Cloud isolation, image ownership, and failed setup remain observable."""

    @pytest.fixture(autouse=True)
    def _stub_browser_use_install(self):
        with patch("hermes_cli.tools_config_post_setup._ensure_browser_use_cli") as stub:
            yield stub

    @pytest.mark.parametrize("failure", ["pm", "worker"])
    def test_install_failure_reports_error(self, failure, tmp_path):
        import pm

        error = (pm.InstallError("chromium", "fatal: network error") if failure == "pm"
                 else RuntimeError("worker exited unsuccessfully"))
        with patch("pm.ensure", side_effect=error), patch(
            "hermes_cli.browser_runtime.chromium_executable", return_value=None
        ), patch("hermes_cli.browser_runtime.BAKED_EXECUTABLE_FILE", tmp_path / "absent"), patch(
            "hermes_constants.is_termux", return_value=False
        ), patch("hermes_cli.tools_config_post_setup._print_warning") as warn, patch(
            "hermes_cli.tools_config_post_setup._print_info"
        ) as info:
            assert _run_post_setup("chromium") is False

        assert any(str(error) in c.args[0] for c in warn.call_args_list)
        assert any("hermes tools post-setup chromium" in c.args[0] for c in info.call_args_list)


class TestBrowserExecEngineCheckedForEveryBrowserRow:
    """browser-harness is browser_exec's engine for every browser row, so each hook confirms it."""

    @pytest.mark.parametrize("key", ["chromium", "browserbase", "lightpanda"])
    def test_browser_post_setup_attempts_cli_install(self, key):
        with patch("hermes_cli.tools_config_post_setup._ensure_browser_use_cli") as ensure, patch(
            "shutil.which", return_value=None
        ), patch("subprocess.run"), patch("pm.ensure"), patch(
            "hermes_cli.browser_runtime.chromium_executable", return_value=__file__
        ), patch("browser.lightpanda.find_lightpanda_binary", return_value=None):
            _run_post_setup(key)
        ensure.assert_called_once()

    def test_ensure_helper_missing_harness_is_non_fatal(self):
        """A missing harness must warn and point at `hermes update`, never raise."""
        from hermes_cli.tools_config import _ensure_browser_use_cli

        with patch("tools.browser_use_cli._find_cli", return_value=None), patch(
            "hermes_cli.tools_config_post_setup._print_warning"
        ) as warn, patch("hermes_cli.tools_config_post_setup._print_info") as info:
            _ensure_browser_use_cli()  # must not raise

        assert any("browser-harness" in c.args[0] for c in warn.call_args_list)
        assert any("hermes update" in c.args[0] for c in info.call_args_list)


class TestImagegenBackendRegistry:
    """IMAGEGEN_BACKENDS tags drive the model picker flow in tools_config."""



    def test_image_gen_providers_tagged_with_registered_backend(self):
        """Every hardcoded image_gen row must name a backend in IMAGEGEN_BACKENDS
        so _configure_provider can fire that backend's model picker."""
        from hermes_cli.tools_config import IMAGEGEN_BACKENDS, TOOL_CATEGORIES
        providers = TOOL_CATEGORIES["image_gen"]["providers"]
        for p in providers:
            assert p.get("imagegen_backend") in IMAGEGEN_BACKENDS, (
                f"{p['name']} missing a registered imagegen_backend tag"
            )


class TestImagegenModelPicker:
    """_configure_imagegen_model writes selection to config and respects
    curses fallback semantics (returns default when stdin isn't a TTY)."""

    def test_picker_writes_chosen_model_to_config(self):
        from hermes_cli.tools_config import _configure_imagegen_model
        config = {}
        # Force _prompt_choice to pick index 1 (second-in-ordered-list).
        with patch("hermes_cli.tools_config._prompt_choice", return_value=1):
            _configure_imagegen_model("fal", config)
        # ordered[0] == current (default klein), ordered[1] == first non-default
        from hermes_cli.tools_config import IMAGEGEN_BACKENDS
        catalog, default_model = IMAGEGEN_BACKENDS["fal"]["catalog_fn"]({})
        assert config["image_gen"]["model"] != default_model
        assert config["image_gen"]["model"] in catalog

    def test_picker_repairs_corrupt_config_section(self):
        """When image_gen is a non-dict (user-edit YAML), the picker should
        replace it with a fresh dict rather than crash."""
        from hermes_cli.tools_config import IMAGEGEN_BACKENDS, _configure_imagegen_model
        config = {"image_gen": "some-garbage-string"}
        with patch("hermes_cli.tools_config._prompt_choice", return_value=0):
            _configure_imagegen_model("fal", config)
        assert isinstance(config["image_gen"], dict)
        assert config["image_gen"]["model"] == IMAGEGEN_BACKENDS["fal"]["catalog_fn"]({})[1]

    def test_plugin_picker_falls_back_when_default_is_missing_from_catalog(self):
        """A stale cross-provider model must not become an unindexable row."""
        from hermes_cli.tools_config import _configure_imagegen_model_for_plugin

        catalog = {
            "openai/gpt-5.4-image-2": {"strengths": "quality"},
            "google/gemini-3-pro-image": {"strengths": "fallback"},
        }
        config = {"image_gen": {"model": "gpt-image-2-medium"}}
        with (
            patch(
                "hermes_cli.tools_config._plugin_image_gen_catalog",
                return_value=(catalog, "also-missing"),
            ),
            patch("hermes_cli.tools_config._prompt_choice", return_value=0),
        ):
            _configure_imagegen_model_for_plugin("openrouter", config)

        assert config["image_gen"]["model"] == "openai/gpt-5.4-image-2"






def test_get_effective_configurable_toolsets_dedupes_bundled_plugins():
    """A plugin toolset whose key is also a CONFIGURABLE_TOOLSETS entry must not
    be listed twice — otherwise `hermes tools` → "reconfigure existing" shows
    the same toolset two rows in a row.
    """
    from hermes_cli.tools_config import _get_effective_configurable_toolsets

    all_ts = _get_effective_configurable_toolsets()
    keys = [ts_key for ts_key, _, _ in all_ts]
    assert len(keys) == len(set(keys)), (
        f"duplicate toolset keys in effective list: "
        f"{[k for k in keys if keys.count(k) > 1]}"
    )






# Kanban now participates in the checklist: an explicit deselection must be
# both visible in the diff and durable in the platform selection.
def test_kanban_checklist_reports_and_persists_explicit_removal():
    config = {"platform_toolsets": {"telegram": ["kanban", "web", "terminal"]}}
    current = _get_platform_tools(config, "telegram", include_default_mcp_servers=False)
    universe = _checklist_toolset_keys("telegram")
    new_enabled = current - {"kanban"}
    assert ((current - new_enabled) & universe) == {"kanban"}
    with patch("hermes_cli.tools_config.save_config"):
        _save_platform_tools(config, "telegram", new_enabled)
    assert "kanban" not in _get_platform_tools(config, "telegram", include_default_mcp_servers=False)
    assert {"web", "terminal"} <= set(config["platform_toolsets"]["telegram"])


def test_vision_picker_custom_endpoint(tmp_path, monkeypatch):
    """Custom endpoint writes base_url+model to config and the key to env."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    import hermes_cli.tools_config as tc
    import hermes_cli.tools_config_providers as tcp
    from hermes_cli.config import load_config

    seq = iter([2])  # Custom OpenAI-compatible endpoint
    prompts = iter(["https://my.endpoint/v1", "sk-secret", "my-vision-model"])
    with patch.object(tc, "_prompt_choice", side_effect=lambda *a, **k: next(seq)), \
         patch.object(tcp, "_prompt", side_effect=lambda *a, **k: next(prompts)), \
         patch.object(tcp, "save_env_value") as save_env, \
         patch.object(tc, "_toolset_has_keys", return_value=False):
        tc._configure_vision_backend()

    v = load_config().get("auxiliary", {}).get("vision", {})
    assert v.get("base_url") == "https://my.endpoint/v1"
    assert v.get("model") == "my-vision-model"
    # provider pinned to "custom" so the resolver routes through base_url.
    assert v.get("provider") == "custom"
    save_env.assert_called_once_with("OPENAI_API_KEY", "sk-secret")




def test_visible_providers_reuses_logged_out_feature_snapshot(monkeypatch):
    from hermes_cli import tools_config

    account = NousPortalAccountInfo(
        logged_in=False,
        source="none",
        fresh=False,
        paid_service_access=None,
    )
    features = NousSubscriptionFeatures(
        subscribed=False,
        nous_auth_present=False,
        provider_is_nous=False,
        features={},
        account_info=account,
    )
    monkeypatch.setattr(
        tools_config,
        "get_nous_subscription_features",
        lambda *args, **kwargs: pytest.fail("feature snapshot was resolved again"),
    )

    providers = _visible_providers(
        TOOL_CATEGORIES["image_gen"], {}, features=features
    )

    assert any(
        provider.get("managed_nous_feature") == "image_gen"
        for provider in providers
    )


def test_visible_providers_reuses_pool_video_feature_snapshot(monkeypatch):
    from hermes_cli import tools_config

    account = NousPortalAccountInfo(
        logged_in=True,
        source="jwt",
        fresh=False,
        paid_service_access=False,
        tool_access=NousToolAccessInfo(
            enabled=True,
            coverage={"fal-video": False},
        ),
    )
    features = NousSubscriptionFeatures(
        subscribed=True,
        nous_auth_present=True,
        provider_is_nous=False,
        features={},
        account_info=account,
    )
    monkeypatch.setattr(
        tools_config,
        "get_nous_subscription_features",
        lambda *args, **kwargs: pytest.fail("feature snapshot was resolved again"),
    )

    providers = _visible_providers(
        TOOL_CATEGORIES["video_gen"], {}, features=features
    )

    assert not any(
        provider.get("managed_nous_feature") == "video_gen"
        for provider in providers
    )




# ── One managed image row ─────────────────────────────────────────────────────
#
# FAL, Krea and Portal models all live behind the single "Nous Subscription" row; the stored
# model id picks the gateway. Before, the Portal plugin rendered its own row that also wrote
# `provider: nous`, so two rows read active at once and the Portal pick generated on FAL.


def _managed_image_row() -> dict:
    return next(p for p in TOOL_CATEGORIES["image_gen"]["providers"] if p.get("managed_nous_feature") == "image_gen")


def test_exactly_one_image_row_is_active_for_a_managed_selection(monkeypatch):
    from hermes_cli import tools_config
    from hermes_cli.tools_config_providers import _plugin_image_gen_providers

    monkeypatch.setattr(
        tools_config, "get_nous_subscription_features",
        lambda config, **kwargs: SimpleNamespace(features={"image_gen": SimpleNamespace(managed_by_nous=True)}),
    )
    rows = TOOL_CATEGORIES["image_gen"]["providers"] + _plugin_image_gen_providers()
    for model in ("fal-ai/flux-2/klein/9b", "krea-2-medium", "google/gemini-3-pro-image"):
        config = {"image_gen": {"provider": "nous", "model": model}}
        active = [r["name"] for r in rows if tools_config._is_provider_active(r, config)]
        assert active == [_managed_image_row()["name"]], (model, active)


def test_gui_model_catalog_for_the_managed_row_spans_every_managed_gateway(monkeypatch):
    from hermes_cli import tools_config
    from hermes_cli.web_routers.tools import _resolve_toolset_model_plugin, _toolset_model_catalog
    from plugins.image_gen.krea import KREA_MODEL_IDS
    from tools.image_generation_catalog import FAL_MODELS

    paid = NousPortalAccountInfo(logged_in=True, source="jwt", fresh=False, paid_service_access=True)
    monkeypatch.setattr(
        tools_config, "get_nous_subscription_features",
        lambda *args, **kwargs: SimpleNamespace(features={}, account_info=paid))
    plugin = _resolve_toolset_model_plugin("image_gen", _managed_image_row())
    catalog, default_model = _toolset_model_catalog("image_gen", plugin, {})

    assert default_model in catalog and default_model in FAL_MODELS
    assert KREA_MODEL_IDS <= set(catalog)
    assert not any(mid.startswith("fal-ai/krea/") for mid in catalog), "Krea 2 must appear once, natively"


def test_pool_only_account_is_offered_fal_models_only(monkeypatch):
    from hermes_cli import tools_config
    from hermes_cli.tools_config_providers import _managed_image_catalog

    pool = NousPortalAccountInfo(
        logged_in=True, source="jwt", fresh=False, paid_service_access=False,
        tool_access=NousToolAccessInfo(enabled=True, coverage={"fal": True, "krea": False}))
    monkeypatch.setattr(
        tools_config, "get_nous_subscription_features",
        lambda *args, **kwargs: SimpleNamespace(features={}, account_info=pool))
    catalog, _ = _managed_image_catalog({})

    assert catalog and {meta["backend"] for meta in catalog.values()} == {"fal"}


# ── Toolsets that shipped after a platform's last `hermes tools` save ────────
#
# Saving the picker (or one toggle in the desktop Toolsets UI) replaces a
# platform's composite (``[hermes-cli]``) with a frozen explicit list, and
# nothing ever adds to that list — so a toolset shipped later stays off
# forever, while everyone still on the composite inherits it on upgrade.
# ``_RECENTLY_SHIPPED_TOOLSETS`` closes that gap for toolsets new enough that
# absence from a saved list cannot mean the user declined them.
#
# Every assertion here is a subset test against that set, which passes
# vacuously once it empties out — and empty is the steady state between
# releases. Skip loudly rather than going quietly green.
_requires_recently_shipped = pytest.mark.skipif(
    not _RECENTLY_SHIPPED_TOOLSETS,
    reason="no toolset is currently inside its first release",
)


def _saved_list_from_before(platform="cli"):
    """A saved explicit list as it looked before the new toolsets existed."""
    from hermes_cli.tools_config import (
        _CONFIG_ONLY_TOOLSETS,
        _toolset_allowed_for_platform,
    )

    return {
        "platform_toolsets": {
            platform: sorted(
                ts_key
                for ts_key, _, _ in CONFIGURABLE_TOOLSETS
                if ts_key not in _RECENTLY_SHIPPED_TOOLSETS
                and ts_key not in _DEFAULT_OFF_TOOLSETS
                and ts_key not in _CONFIG_ONLY_TOOLSETS
                and _toolset_allowed_for_platform(ts_key, platform)
            )
        }
    }


@_requires_recently_shipped
def test_saved_list_gains_toolsets_that_shipped_after_it_was_written():
    """The bug: a frozen list never gained a newly shipped toolset, so
    composite users got it on upgrade and picker users silently did not."""
    on_composite = _get_platform_tools(
        {"platform_toolsets": {"cli": ["hermes-cli"]}},
        "cli",
        include_default_mcp_servers=False,
    )
    on_saved_list = _get_platform_tools(
        _saved_list_from_before(), "cli", include_default_mcp_servers=False
    )

    assert _RECENTLY_SHIPPED_TOOLSETS <= (on_composite & on_saved_list)


@_requires_recently_shipped
def test_unchecking_the_new_toolset_sticks():
    """Saving records it as offered, so the next read reads absence as a
    decline instead of turning it back on."""
    config = {"platform_toolsets": {"cli": ["hermes-cli"]}}
    enabled = _get_platform_tools(config, "cli", include_default_mcp_servers=False)
    with patch("hermes_cli.tools_config.save_config"):
        _save_platform_tools(config, "cli", enabled - _RECENTLY_SHIPPED_TOOLSETS)

    reread = _get_platform_tools(config, "cli", include_default_mcp_servers=False)

    assert not (_RECENTLY_SHIPPED_TOOLSETS & reread)


@_requires_recently_shipped
def test_agent_disabled_toolsets_still_wins():
    """The other way to say no — a global suppression list applied last."""
    config = _saved_list_from_before()
    config["agent"] = {"disabled_toolsets": sorted(_RECENTLY_SHIPPED_TOOLSETS)}

    enabled = _get_platform_tools(config, "cli", include_default_mcp_servers=False)

    assert not (_RECENTLY_SHIPPED_TOOLSETS & enabled)


@_requires_recently_shipped
def test_agent_disabled_toolsets_json_array_string_form_still_wins():
    """#86661: the suppression list may arrive as a JSON-array string (e.g.
    `hermes config set agent.disabled_toolsets '["memory"]'`). It must be
    parsed, not treated as one dead toolset name that filters nothing."""
    config = _saved_list_from_before()
    import json as _json

    config["agent"] = {
        "disabled_toolsets": _json.dumps(sorted(_RECENTLY_SHIPPED_TOOLSETS))
    }

    enabled = _get_platform_tools(config, "cli", include_default_mcp_servers=False)

    assert not (_RECENTLY_SHIPPED_TOOLSETS & enabled)


@_requires_recently_shipped
def test_agent_disabled_toolsets_python_literal_string_form_still_wins():
    """Single-quoted Python-literal form (as written by some config editors)
    must resolve the same way as the JSON form."""
    config = _saved_list_from_before()
    quoted = ", ".join(repr(ts) for ts in sorted(_RECENTLY_SHIPPED_TOOLSETS))
    config["agent"] = {"disabled_toolsets": f"[{quoted}]"}

    enabled = _get_platform_tools(config, "cli", include_default_mcp_servers=False)

    assert not (_RECENTLY_SHIPPED_TOOLSETS & enabled)


def test_disabled_composite_display_matches_runtime_tool_selection():
    """Display/runtime parity: a toolset is listed as enabled iff the agent keeps
    at least one of its tools after the runtime's tool-level subtraction."""
    from tools.toolsets import _select_tool_names
    from tools.toolsets import resolve_toolset

    config = {
        "platform_toolsets": {"cli": ["hermes-cli"]},
        "agent": {"disabled_toolsets": ["debugging"]},
    }
    enabled = _get_platform_tools(config, "cli", include_default_mcp_servers=False)
    runtime = _select_tool_names(sorted(enabled), ["debugging"], quiet_mode=True)

    for name in ("terminal", "file", "web", "vision", "skills"):
        assert (name in enabled) == bool(set(resolve_toolset(name)) & runtime), name


@_requires_recently_shipped
def test_platforms_whose_composite_excludes_it_are_left_narrow():
    """Parity is the justification, so don't widen a deliberately small
    composite (hermes-acp, hermes-webhook) that never carried the toolset."""
    from tools.toolsets import TOOLSETS, resolve_toolset

    narrow = [
        platform
        for platform in ("acp", "webhook")
        if f"hermes-{platform}" in TOOLSETS
        and not any(
            set(resolve_toolset(ts, include_registry=False))
            <= set(resolve_toolset(f"hermes-{platform}"))
            for ts in _RECENTLY_SHIPPED_TOOLSETS
        )
    ]
    assert narrow, "expected a composite that excludes the new toolset"

    for platform in narrow:
        enabled = _get_platform_tools(
            _saved_list_from_before(platform),
            platform,
            include_default_mcp_servers=False,
        )
        assert not (_RECENTLY_SHIPPED_TOOLSETS & enabled), platform


# Regression for issue #81163 (Layer 2): an explicitly-listed plugin toolset
# in ``platform_toolsets.<platform>`` must survive the filter, not be dropped
# because it isn't a built-in CONFIGURABLE_TOOLSETS entry.


def test_explicit_plugin_toolset_admitted_in_platform_toolsets(monkeypatch):
    """When a plugin toolset key is explicitly listed under
    ``platform_toolsets.<platform>`` (alongside a composite like
    ``hermes-cli``), it MUST be admitted as a configurable key instead of
    being silently dropped by the has_explicit_config filter.

    Reproduces the second half of #81163: even after the eager register_tools
    fix lands, ``_get_platform_tools`` was filtering against
    ``CONFIGURABLE_TOOLSETS`` only, so plugin keys in the explicit list were
    excluded from ``enabled_toolsets``.
    """
    # Force a plugin toolset key to be present without depending on the a2a
    # plugin being installed on disk. _get_plugin_toolset_keys() calls
    # discover_plugins(); we patch its source so the test is hermetic.
    import hermes_cli.plugins as _plugins_mod
    import tools.toolsets as _tc_mod

    class _StubMgr:
        _plugin_tool_names = {"dplat_call"}

        def __getattr__(self, _name):
            return lambda *_a, **_kw: None

    monkeypatch.setattr(
        _plugins_mod, "get_plugin_toolsets",
        lambda: [("dplat_client", "Test", "test toolset")],
    )
    monkeypatch.setattr(
        _tc_mod, "_get_plugin_toolset_keys", lambda: {"dplat_client"},
    )
    # Discover_plugins must succeed silently under the stub.
    monkeypatch.setattr(_plugins_mod, "discover_plugins", lambda: None)
    # Resolve dplat_call inside the dplat_client toolset — _get_platform_tools
    # ends up calling resolve_toolset() which can fall back to the registry
    # for plugin-provided names. Patch resolve_toolset for "dplat_client".
    import tools.toolsets as _toolsets_mod

    original_resolve = _toolsets_mod.resolve_toolset

    def _resolve_with_plugin(ts_key, include_registry=True):
        if ts_key == "dplat_client":
            return ["dplat_call"]
        return original_resolve(ts_key, include_registry=include_registry)

    monkeypatch.setattr(_toolsets_mod, "resolve_toolset", _resolve_with_plugin)
    monkeypatch.setattr(
        _tc_mod, "resolve_toolset", _resolve_with_plugin,
        raising=False,
    )

    # An explicit platform_toolsets list with a plugin key alongside the
    # standard composite — exactly the "I want hermes-cli AND a2a in my CLI
    # session" config the issue's user was trying to write.
    config = {"platform_toolsets": {"cli": ["hermes-cli", "dplat_client"]}}

    enabled = _get_platform_tools(config, "cli")

    assert "dplat_client" in enabled, (
        "plugin toolset 'dplat_client' listed in platform_toolsets.cli was "
        "dropped by _get_platform_tools — Layer 2 of #81163 not fixed"
    )


def test_explicit_plugin_toolset_admitted_against_real_a2a_plugin(monkeypatch):
    """End-to-end Layer 2 regression: with the bundled a2a plugin enabled and
    a real config like ``platform_toolsets.cli: [hermes-cli, a2a]``, ``a2a``
    must appear in the resolved enabled toolset set. Before the fix, the
    filter dropped all non-CONFIGURABLE keys (a2a included)."""
    # Discover real plugins so _get_plugin_toolset_keys() sees the a2a key.
    # If the worktree lacks bundled plugin manifests, skip — this test
    # exercises real bundled state and is meaningless without it.
    from hermes_cli.plugins import discover_plugins, get_plugin_toolsets
    discover_plugins()
    plugin_ts_keys = {k for k, _, _ in get_plugin_toolsets()}
    if "a2a" not in plugin_ts_keys:
        pytest.skip("bundled a2a plugin not discoverable in this worktree")

    config = {"platform_toolsets": {"cli": ["hermes-cli", "a2a"]}}
    enabled = _get_platform_tools(config, "cli")
    assert "a2a" in enabled, (
        f"plugin-provided 'a2a' toolset dropped by _get_platform_tools "
        f"(Layer 2 of #81163); enabled={sorted(enabled)}"
    )


class TestLightpandaPostSetup:
    """The Lightpanda picker row: no Chromium, just the binary check."""

    @pytest.fixture(autouse=True)
    def _stub_browser_use_install(self):
        with patch("hermes_cli.tools_config_post_setup._ensure_browser_use_cli") as stub:
            yield stub

    def test_reports_binary_when_found(self, _stub_browser_use_install):
        from hermes_cli.tools_config import _run_post_setup

        with patch("browser.lightpanda.find_lightpanda_binary", return_value="/opt/lightpanda"), \
             patch("hermes_cli.tools_config_post_setup._print_success") as ok, \
             patch("hermes_cli.tools_config_post_setup._print_warning") as warn:
            _run_post_setup("lightpanda")
        _stub_browser_use_install.assert_called_once()
        assert "/opt/lightpanda" in ok.call_args.args[0]
        warn.assert_not_called()

    def test_prints_install_hint_when_missing(self):
        from hermes_cli.tools_config import _run_post_setup
        from browser.lightpanda import LIGHTPANDA_INSTALL_URL

        with patch("browser.lightpanda.find_lightpanda_binary", return_value=None), \
             patch("hermes_cli.tools_config_post_setup._print_warning") as warn, \
             patch("hermes_cli.tools_config_post_setup._print_info") as info:
            _run_post_setup("lightpanda")
        assert "not found" in warn.call_args.args[0]
        assert any(LIGHTPANDA_INSTALL_URL in c.args[0] for c in info.call_args_list)

    def test_post_setup_key_is_valid_and_readiness_gated(self):
        from hermes_cli.tools_config import (
            _POST_SETUP_INSTALLED,
            _POST_SETUP_READY,
            valid_post_setup_keys,
        )

        assert "lightpanda" in valid_post_setup_keys()
        with patch("browser.lightpanda.find_lightpanda_binary", return_value="/opt/lightpanda"):
            assert _POST_SETUP_READY["lightpanda"]() is True
        with patch("browser.lightpanda.find_lightpanda_binary", return_value=None):
            assert _POST_SETUP_READY["lightpanda"]() is False
        # Not in the forced-setup gate: a missing binary must not nag every
        # user who toggles the browser toolset.
        assert "lightpanda" not in _POST_SETUP_INSTALLED


class TestToolsetReadiness:
    """``_toolset_has_keys`` must report honest readiness: empty ``env_vars`` is not configured
    when the row actually needs an account login, and keyless rows still count."""

    @staticmethod
    def _features():
        return NousSubscriptionFeatures(
            subscribed=False, nous_auth_present=False, provider_is_nous=False, features={},
            account_info=NousPortalAccountInfo(logged_in=False, source="none", fresh=False, paid_service_access=None))

    @staticmethod
    def _logged_out(monkeypatch):
        from hermes_cli import auth, tools_config

        monkeypatch.setattr(tools_config, "get_env_value", lambda name: None)
        monkeypatch.setattr(auth, "get_codex_auth_status", lambda: {"logged_in": False})
        monkeypatch.setattr(auth, "get_xai_oauth_auth_status", lambda: {"logged_in": False})
        monkeypatch.setattr("tools.toolsets._xai_credentials_present", lambda: False)

    def test_logged_out_auth_rows_are_not_configured(self, monkeypatch):
        from hermes_cli import tools_config

        self._logged_out(monkeypatch)
        features = self._features()

        assert tools_config._toolset_has_keys("image_gen", {}, features=features) is False
        assert tools_config._toolset_has_keys("video_gen", {}, features=features) is False
        assert tools_config._toolset_has_keys("x_search", {}, features=features) is False

    def test_keyless_local_row_still_counts_as_configured(self, monkeypatch):
        from hermes_cli import tools_config

        self._logged_out(monkeypatch)

        # Edge TTS needs no key and no login, so the TTS toolset stays usable.
        assert tools_config._toolset_has_keys("tts", {}, features=self._features()) is True

    def test_alias_env_names_satisfy_provider_readiness(self, monkeypatch):
        from hermes_cli import tools_config
        from hermes_cli.tools_config_providers import provider_readiness_status

        row = next(p for p in TOOL_CATEGORIES["tts"]["providers"] if p["name"] == "OpenAI TTS")
        monkeypatch.setattr(tools_config, "get_env_value", lambda name: None)
        assert provider_readiness_status(row, {}) == "needs_keys"
        monkeypatch.setattr(tools_config, "get_env_value",
                            lambda name: "sk-test" if name == "OPENAI_API_KEY" else None)

        assert provider_readiness_status(row, {}) == "ready"

    def test_primary_voice_key_still_satisfies_readiness(self, monkeypatch):
        from hermes_cli import tools_config
        from hermes_cli.tools_config_providers import provider_readiness_status

        row = next(p for p in TOOL_CATEGORIES["tts"]["providers"] if p["name"] == "OpenAI TTS")
        monkeypatch.setattr(tools_config, "get_env_value",
                            lambda name: "set" if name == "VOICE_TOOLS_OPENAI_KEY" else None)

        assert provider_readiness_status(row, {}) == "ready"
