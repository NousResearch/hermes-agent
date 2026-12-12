"""Migration 59: the values a fleet v58 build left invalid are remediated, not warned about forever.

That build stamped its own remediations 58 before upstream's v58 (the voice default) used the
number, so homes it stamped 58 would skip a 58-numbered repair. The repairs therefore land at
59 and are stamp-independent like 46/50: a dead managed-Chromium pin is cleared (launches follow
Hermes's Chromium again) while a dead path to a browser the user installed themselves keeps its
pin; a removed ``human_delay.mode`` is rewritten to the value the loader was silently falling
back to; a timed ``session_reset`` surfaces the retirement notice in the migration warnings
without rewriting the block; config-only toolset names are dropped from saved
``platform_toolsets`` lists. The ``_config_version: 58`` homes below are exactly the stamps that
build wrote; driving the ladder from 58 exercises both the 58 → 59 pass and the
stamp-independent re-pass.
"""

import os
from unittest.mock import patch

import hermes_yaml as yaml
import pytest


def _run(home, text, from_ver=58):
    from tests.migration_helpers import run_migrations

    home.mkdir(parents=True, exist_ok=True)
    (home / "config.yaml").write_text(text, encoding="utf-8")
    results = {"env_added": [], "config_added": [], "warnings": []}
    with patch.dict(os.environ, {"HERMES_HOME": str(home)}, clear=False):
        run_migrations(from_ver, results, quiet=True)
    return results, yaml.safe_load((home / "config.yaml").read_text(encoding="utf-8"))


# --- (1) browser.executable_path ---------------------------------------------------------------


def test_dead_managed_chromium_pin_is_cleared(tmp_path):
    dead = str(tmp_path / "tools" / "chromium-1248" / "chrome-linux64" / "chrome")
    text = yaml.safe_dump({"_config_version": 58, "browser": {
        "executable_path": dead, "inactivity_timeout": 120}})

    results, config = _run(tmp_path / "stale-pin", text)

    assert "executable_path" not in config["browser"]
    assert config["browser"]["inactivity_timeout"] == 120
    assert any("browser.executable_path" in added for added in results["config_added"])


def test_live_managed_pin_survives(tmp_path):
    binary = tmp_path / "tools" / "chromium-1254" / "chrome-linux64" / "chrome"
    binary.parent.mkdir(parents=True)
    binary.write_text("#!/bin/sh\n", encoding="utf-8")
    text = yaml.safe_dump({"_config_version": 58, "browser": {"executable_path": str(binary)}})

    _results, config = _run(tmp_path / "live-pin", text)

    assert config["browser"]["executable_path"] == str(binary)


def test_dead_path_to_a_user_browser_keeps_its_pin(tmp_path):
    # No ``chromium-<rev>`` in the path: nothing says Hermes wrote it, so the migration does not
    # guess — the launch error names it for the user to fix or clear on purpose.
    dead = str(tmp_path / "browsers" / "my-chrome" / "chrome")
    text = yaml.safe_dump({"_config_version": 58, "browser": {"executable_path": dead}})

    _results, config = _run(tmp_path / "user-pin", text)

    assert config["browser"]["executable_path"] == dead


# --- (2) human_delay.mode ----------------------------------------------------------------------


@pytest.mark.parametrize("removed", ["typing", "fixed", "Typing", " stt-fast "])
def test_removed_delay_modes_are_rewritten_to_the_loaders_fallback(tmp_path, removed):
    text = yaml.safe_dump({"_config_version": 58, "human_delay": {
        "mode": removed, "min_ms": 800, "max_ms": 2500}})

    results, config = _run(tmp_path / "delay", text)

    assert config["human_delay"] == {"mode": "natural", "min_ms": 800, "max_ms": 2500}
    assert any("human_delay.mode" in added for added in results["config_added"])


@pytest.mark.parametrize("mode", ["off", "natural", "custom", "NATURAL", "Custom"])
def test_valid_delay_modes_are_left_alone(tmp_path, mode):
    text = yaml.safe_dump({"_config_version": 58, "human_delay": {"mode": mode}})

    results, config = _run(tmp_path / "valid-delay", text)

    assert config["human_delay"]["mode"] == mode
    assert results["config_added"] == []


# --- (3) session_reset (report-only) ------------------------------------------------------------


def test_timed_session_reset_is_reported_and_never_rewritten(tmp_path):
    block = {"mode": "both", "idle_minutes": 1440, "at_hour": 4}
    text = yaml.safe_dump({"_config_version": 58, "session_reset": block})

    with patch("hermes_cli.session_reset_retirement.reset_plugin_enabled", return_value=False):
        results, config = _run(tmp_path / "reset", text)

    assert config["session_reset"] == block
    assert results["config_added"] == []
    assert any("session_reset.mode: both is no longer applied" in warning
               and "hermes-session-reset-policy" in warning
               for warning in results["warnings"])


def test_nested_gateway_session_reset_is_reported_under_its_path(tmp_path):
    block = {"mode": "daily", "at_hour": 4}
    text = yaml.safe_dump({"_config_version": 58, "gateway": {"session_reset": block}})

    with patch("hermes_cli.session_reset_retirement.reset_plugin_enabled", return_value=False):
        results, _config = _run(tmp_path / "gw-reset", text)

    assert any("gateway.session_reset.mode: daily" in warning for warning in results["warnings"])


def test_session_reset_notice_is_skipped_when_the_plugin_is_enabled(tmp_path):
    text = yaml.safe_dump({"_config_version": 58, "session_reset": {"mode": "both"}})

    with patch("hermes_cli.session_reset_retirement.reset_plugin_enabled", return_value=True):
        results, _config = _run(tmp_path / "reset-plugin", text)

    assert results["warnings"] == []


def test_untimed_session_reset_gets_no_notice(tmp_path):
    text = yaml.safe_dump({"_config_version": 58, "session_reset": {"mode": "off"}})

    results, config = _run(tmp_path / "reset-off", text)

    assert config["session_reset"] == {"mode": "off"}
    assert results["warnings"] == []


# --- (4) platform_toolsets config-only names ----------------------------------------------------


def test_config_only_toolset_entries_are_dropped(tmp_path):
    text = yaml.safe_dump({"_config_version": 58, "platform_toolsets": {
        "cli": ["browser", "stt", "terminal"], "telegram": ["browser", "godseye"]}})

    results, config = _run(tmp_path / "toolsets", text)

    assert config["platform_toolsets"]["cli"] == ["browser", "terminal"]
    assert config["platform_toolsets"]["telegram"] == ["browser", "godseye"], \
        "no resolver guesses: only config-only names go"
    assert any("cli: stt" in added for added in results["config_added"])


def test_whitespace_padded_config_only_entry_is_dropped(tmp_path):
    text = yaml.safe_dump({"_config_version": 58, "platform_toolsets": {"cli": [" stt ", "web"]}})

    _results, config = _run(tmp_path / "padded", text)

    assert config["platform_toolsets"]["cli"] == ["web"]


def test_non_list_platform_value_is_left_for_validation(tmp_path):
    text = yaml.safe_dump({"_config_version": 58, "platform_toolsets": {"cli": None, "web": ["stt"]}})

    _results, config = _run(tmp_path / "shapes", text)

    assert config["platform_toolsets"]["cli"] is None, "validation reports the shape; the migration does not guess"
    assert config["platform_toolsets"]["web"] == []


# --- stamp behaviour ----------------------------------------------------------------------------


def test_second_pass_writes_nothing(tmp_path):
    text = yaml.safe_dump({
        "_config_version": 58,
        "browser": {"executable_path": str(tmp_path / "tools" / "chromium-1248" / "chrome")},
        "human_delay": {"mode": "typing"},
        "platform_toolsets": {"cli": ["browser", "stt"]},
    })

    _first, config = _run(tmp_path / "idem", text)
    second, config2 = _run(tmp_path / "idem", yaml.safe_dump(config), from_ver=59)

    assert second["config_added"] == [] and second["warnings"] == []
    assert config2 == config


def test_current_stamped_config_is_still_repaired(tmp_path):
    # 59 is stamp-independent: a home stamped at the current schema still gets the repairs
    # (this is the re-pass that catches a Managed Chromium rotation without a version bump).
    text = yaml.safe_dump({
        "_config_version": 59,
        "browser": {"executable_path": str(tmp_path / "tools" / "chromium-1248" / "chrome")},
        "human_delay": {"mode": "typing"},
    })

    results, config = _run(tmp_path / "current", text, from_ver=59)

    assert "executable_path" not in config["browser"]
    assert config["human_delay"]["mode"] == "natural"
    assert results["config_added"]


def test_clean_current_config_writes_nothing(tmp_path):
    # The 99% case: a clean current-stamped file stays untouched (the stamp-independence
    # must not turn every boot into a rewrite).
    text = yaml.safe_dump({"_config_version": 59, "human_delay": {"mode": "off"},
                           "browser": {"inactivity_timeout": 120}})

    results, config = _run(tmp_path / "clean", text, from_ver=59)

    assert results["config_added"] == [] and results["warnings"] == []
    assert config == {"_config_version": 59, "human_delay": {"mode": "off"},
                      "browser": {"inactivity_timeout": 120}}


def test_unversioned_current_schema_gets_the_remediations(tmp_path):
    # 59 is a legacy-key step: an unstamped file of current-schema content gets it too (and none
    # of the value-based steps, which decide by values an unstamped file's absence may not imply).
    import copy

    from hermes_cli.config_migrations import run_migrations

    doc = {"human_delay": {"mode": "typing"}, "platform_toolsets": {"cli": ["web", "stt"]}}
    results = {"env_added": [], "config_added": [], "warnings": []}
    with patch.dict(os.environ, {"HERMES_HOME": str(tmp_path / "unversioned")}, clear=False):
        config = run_migrations(0, results, quiet=True, config=copy.deepcopy(doc),
                                effects=[], unversioned=True)

    assert config["human_delay"]["mode"] == "natural"
    assert config["platform_toolsets"]["cli"] == ["web"]
    assert any("human_delay.mode" in added for added in results["config_added"])


# --- the editor stops offering removed values ---------------------------------------------------


def test_dashboard_editor_offers_only_valid_delay_modes():
    from hermes_cli.web_server_config import _SCHEMA_OVERRIDES

    options = _SCHEMA_OVERRIDES["human_delay.mode"]["options"]
    assert options == ["off", "natural", "custom"], "the editor must not write modes the loader rejects"
