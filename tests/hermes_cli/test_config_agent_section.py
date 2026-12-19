"""A non-mapping ``agent:`` section must not crash config loading (#144067).

``agent: fast`` / ``true`` / ``90`` / ``[max_turns]`` all died inside
``dict(config.get("agent") or {})`` with a raw ValueError/TypeError, taking
down every config-loading command — including ``hermes config show`` and
``hermes status``, the two a user needs to fix it. The malformed section is
now ignored with a warning naming the key and the value's type, and the
agent defaults apply.
"""

from __future__ import annotations

import os
import secrets
from pathlib import Path

import pytest

import hermes_cli.config as config_module
from hermes_cli.config import load_config


@pytest.fixture()
def isolated_home(tmp_path, monkeypatch):
    home = str(tmp_path)
    monkeypatch.setenv("HERMES_HOME", home)
    config_module._LOAD_CONFIG_CACHE.clear()
    config_module._RAW_CONFIG_CACHE.clear()
    yield home
    config_module._LOAD_CONFIG_CACHE.clear()
    config_module._RAW_CONFIG_CACHE.clear()


@pytest.mark.parametrize(
    "agent_spelling",
    ["fast", "true", "90", "[max_turns]"],
    ids=["string", "bool", "int", "list"],
)
def test_non_mapping_agent_section_is_ignored_with_warning(
    isolated_home, agent_spelling, caplog
):
    Path(os.path.join(isolated_home, "config.yaml")).write_text(
        f"agent: {agent_spelling}\n", encoding="utf-8"
    )

    with caplog.at_level("WARNING"):
        config = load_config()

    assert isinstance(config["agent"], dict)
    assert any("agent" in record.message for record in caplog.records)


def test_mapping_agent_section_still_loads(isolated_home):
    Path(os.path.join(isolated_home, "config.yaml")).write_text(
        "agent:\n  max_turns: 7\n", encoding="utf-8"
    )

    config = load_config()

    assert config["agent"]["max_turns"] == 7


def test_absent_agent_section_still_loads(isolated_home):
    Path(os.path.join(isolated_home, "config.yaml")).write_text(
        "display:\n  color: true\n", encoding="utf-8"
    )

    config = load_config()

    assert "max_turns" not in config  # unchanged default path


def test_legacy_root_max_turns_still_relocates(isolated_home):
    Path(os.path.join(isolated_home, "config.yaml")).write_text(
        "max_turns: 5\n", encoding="utf-8"
    )

    config = load_config()

    assert config["agent"]["max_turns"] == 5


def test_non_mapping_warning_does_not_echo_configuration_values(isolated_home, caplog):
    value = secrets.token_hex(24)
    Path(isolated_home, "config.yaml").write_text(f"agent: [{value}]\n", encoding="utf-8")
    with caplog.at_level("WARNING"):
        config = load_config()
    assert isinstance(config["agent"], dict)
    assert "agent" in caplog.text
    assert "list" in caplog.text
    assert value not in caplog.text


def _agent_section_after_load(home: str, text: str) -> dict:
    Path(home, "config.yaml").write_text(text, encoding="utf-8")
    config_module._LOAD_CONFIG_CACHE.clear()
    return load_config()["agent"]


@pytest.mark.parametrize("agent_spelling", ["fast", "true", "90", "[max_turns]", ""])
def test_malformed_agent_section_keeps_the_agent_defaults(isolated_home, agent_spelling):
    defaults = _agent_section_after_load(isolated_home, "display: {}\n")
    assert _agent_section_after_load(isolated_home, f"agent: {agent_spelling}\n") == defaults


def test_root_max_turns_still_relocates_beside_a_malformed_agent_section(isolated_home):
    assert _agent_section_after_load(isolated_home, "agent: fast\nmax_turns: 5\n")["max_turns"] == 5


def test_effective_loader_serves_a_malformed_agent_section_as_a_mapping(isolated_home):
    """Gateway, TUI and cron read ``agent`` through ``load_user_config_effective`` and index it."""
    from hermes_cli.config_effective import load_user_config_effective

    Path(isolated_home, "config.yaml").write_text("agent: fast\nmodel:\n  default: x/y\n", encoding="utf-8")
    config = load_user_config_effective()
    assert config["agent"] == {}
    assert config["model"]["default"] == "x/y"


def test_migrate_config_rewrites_a_malformed_agent_section_as_a_mapping(isolated_home):
    config_path = Path(isolated_home, "config.yaml")
    config_path.write_text("agent: fast\nmodel:\n  default: x/y\n", encoding="utf-8")
    config_module.migrate_config(interactive=False, quiet=True)
    saved = config_module.read_user_config_raw(config_path)
    assert saved.get("agent", {}) == {}  # the defaults are not frozen into the file
    assert saved["model"]["default"] == "x/y"


def test_one_malformed_section_warns_once_across_both_loaders(isolated_home, caplog):
    """The CLI reads the file through load_config() and load_user_config_effective()."""
    from hermes_cli.config_effective import load_user_config_effective

    Path(isolated_home, "config.yaml").write_text(f"agent: {secrets.token_hex(8)}\n", encoding="utf-8")
    with caplog.at_level("WARNING"):
        load_config()
        load_user_config_effective()
    assert sum("'agent' section" in record.getMessage() for record in caplog.records) == 1


def test_saving_over_a_malformed_agent_section_does_not_freeze_the_defaults(isolated_home):
    """``agent: fast`` is not a user setting for every ``agent.*`` default: a later default change
    must still reach this user, so a save writes no ``agent`` defaults block."""
    config_path = Path(isolated_home, "config.yaml")
    config_path.write_text("agent: fast\nmodel:\n  default: x/y\n", encoding="utf-8")

    config_module.save_config(load_config())

    saved = config_module.read_user_config_raw(config_path)
    assert saved.get("agent", {}) == {}, saved.get("agent")
    assert saved["model"]["default"] == "x/y"


def test_backup_recovery_keeps_the_agent_defaults(isolated_home):
    """A fresh process recovering a broken file from a good copy that held ``agent: fast`` gets the
    agent defaults, as a normal load of that copy does."""
    config_path = Path(isolated_home, "config.yaml")
    config_path.write_text("agent: fast\nmodel:\n  default: x/y\n", encoding="utf-8")
    expected = load_config()["agent"]  # also leaves the good copy in backups/config/
    config_path.write_text("model: [unclosed\n", encoding="utf-8")
    config_module._LOAD_CONFIG_CACHE.clear()
    config_module._LAST_EXPANDED_CONFIG_BY_PATH.clear()

    recovered = load_config()

    assert recovered["agent"] == expected
    assert recovered["model"]["default"] == "x/y"
