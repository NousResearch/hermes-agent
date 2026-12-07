"""Migration 56→57: delegation.max_iterations defaults to unlimited (like agent.max_turns).

Contract: a ``250`` left behind by the old default (seeded by the config template, or raised from 50
by step 36) is dropped so the child budget follows the unlimited default; any other value is the
user's cap and survives. Driven through ``run_migrations`` against a temp home.
"""

import os
from unittest.mock import patch

import hermes_yaml as yaml
import pytest


def _run(home, value):
    from hermes_cli.config_migrations import run_migrations

    home.mkdir()
    (home / "config.yaml").write_text(
        yaml.safe_dump({"_config_version": 56, "delegation": {"max_iterations": value, "max_concurrent_children": 4}}),
        encoding="utf-8")
    with patch.dict(os.environ, {"HERMES_HOME": str(home)}, clear=False):
        run_migrations(56, {"env_added": [], "config_added": [], "warnings": []}, quiet=True)
    return yaml.safe_load((home / "config.yaml").read_text(encoding="utf-8"))["delegation"]


def test_the_old_default_250_is_dropped_and_children_run_unlimited(tmp_path):
    from agent.subagents.config import _get_max_iterations
    from hermes_cli.config import TURN_LIMIT_UNLIMITED

    home = tmp_path / "seeded"
    section = _run(home, 250)
    assert "max_iterations" not in section and section["max_concurrent_children"] == 4
    with patch.dict(os.environ, {"HERMES_HOME": str(home)}):
        assert _get_max_iterations() == TURN_LIMIT_UNLIMITED


@pytest.mark.parametrize("value", [60, 500, "unlimited"])
def test_a_user_cap_survives(tmp_path, value):
    assert _run(tmp_path / "pinned", value)["max_iterations"] == value


def test_the_example_config_shape_migrates_to_a_loadable_file_keeping_its_comments(tmp_path):
    """#164823: in the shipped example ``max_iterations: 250`` was the only live key of a
    ``delegation:`` block full of commented-out options. Dropping it left a bare ``{}`` at column 0
    under those comments and the next start ran on defaults, ignoring the whole config.yaml."""
    from hermes_cli.config_migrations import run_migrations

    home = tmp_path / "example"
    home.mkdir()
    above = '  # backend: "default"     # Strategy routing each task\n                            # else the parent\'s route.\n'
    below = "  # max_spawn_depth: 1      # Delegation tree depth cap\n\n# === Display ===\n"
    (home / "config.yaml").write_text(
        f"_config_version: 56\ndelegation:\n{above}  max_iterations: 250       # per child\n{below}"
        "display:\n  compact: false\n", encoding="utf-8")
    with patch.dict(os.environ, {"HERMES_HOME": str(home)}, clear=False):
        run_migrations(56, {"env_added": [], "config_added": [], "warnings": []}, quiet=True)

    text = (home / "config.yaml").read_text(encoding="utf-8")
    loaded = yaml.safe_load(text)
    assert (loaded["delegation"], loaded["display"]) == ({}, {"compact": False})
    assert f"delegation: {{}}\n{above}{below}display:" in text
