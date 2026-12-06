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
