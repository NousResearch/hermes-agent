"""The configuration layer — parsing, defaults, and the validation errors an
operator must see. The coverage baseline put schema.py at 48%; the interesting
behavior is all pure: what from_dict does with the shapes YAML can actually
contain, and what validation refuses.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from autoschedule.config.schema import (
    AutoScheduleConfig,
    ProjectConfig,
    load_autoschedule_config,
    validate_autoschedule_config,
)


# --- parsing ---------------------------------------------------------------


def test_empty_dict_yields_the_documented_defaults():
    config = AutoScheduleConfig.from_dict({})

    assert config.enabled is True
    assert config.mode == "autonomous_with_approval"
    assert config.scan_interval_minutes == 15
    assert config.max_concurrent_jobs == 4
    assert config.projects == []


def test_nested_configs_are_parsed():
    config = AutoScheduleConfig.from_dict(
        {
            "enabled": False,
            "mode": "planning_only",
            "scan_interval_minutes": 5,
            "prioritize": {"security": False, "deadlines": False},
            "execution": {"allow_shell": False},
            "verification": {"require_tests": False},
            "budget": {"daily_budget": 1.5},
        }
    )

    assert config.enabled is False
    assert config.mode == "planning_only"
    assert config.scan_interval_minutes == 5
    assert config.prioritize.security is False
    assert config.execution.allow_shell is False
    assert config.verification.require_tests is False
    assert config.budget.daily_budget == 1.5


def test_projects_parse_from_dicts():
    config = AutoScheduleConfig.from_dict(
        {"projects": [{"path": "/tmp/one", "priority": 20}, {"path": "/tmp/two"}]}
    )

    assert [p.path for p in config.projects] == ["/tmp/one", "/tmp/two"]
    assert config.projects[0].priority == 20
    assert config.projects[1].priority == 5  # default


def test_non_dict_project_entries_are_skipped():
    """A YAML list can hold strings; a string project is not a project."""
    config = AutoScheduleConfig.from_dict(
        {"projects": ["skip-me", {"path": "/tmp/real"}]}
    )

    assert [p.path for p in config.projects] == ["/tmp/real"]


def test_unknown_top_level_keys_are_tolerated():
    """Forward/typo tolerance at the TOP level (data.get, not **data)."""
    config = AutoScheduleConfig.from_dict({"unknown_future_key": 42})

    assert config.enabled is True  # defaults intact, no crash


def test_unknown_nested_key_raises_a_hard_error():
    """FINDING (pinned here): top-level is tolerant, but a nested typo (e.g.
    'securty' under prioritize) crashes with a bare dataclass TypeError —
    the config layer's one rough edge, documented by this test."""
    with pytest.raises(TypeError):
        AutoScheduleConfig.from_dict({"prioritize": {"securty": True}})


# --- round-trip --------------------------------------------------------------


def test_to_dict_from_dict_round_trip():
    original = AutoScheduleConfig.from_dict(
        {
            "mode": "fully_autonomous",
            "max_concurrent_jobs": 9,
            "projects": [{"path": "/tmp/x", "priority": 33}],
        }
    )

    restored = AutoScheduleConfig.from_dict(original.to_dict())

    assert restored.mode == "fully_autonomous"
    assert restored.max_concurrent_jobs == 9
    assert restored.projects[0].priority == 33
    assert restored.verification.require_tests == original.verification.require_tests


# --- validation ---------------------------------------------------------------


def test_defaults_validate_clean():
    assert validate_autoschedule_config(AutoScheduleConfig()) == []


def test_bad_intervals_are_reported():
    config = AutoScheduleConfig(scan_interval_minutes=0, planning_interval_minutes=-1)

    errors = validate_autoschedule_config(config)

    assert any("scan_interval_minutes" in e for e in errors)
    assert any("planning_interval_minutes" in e for e in errors)


def test_invalid_mode_is_reported():
    config = AutoScheduleConfig(mode="yolo")

    errors = validate_autoschedule_config(config)

    assert any("Invalid mode" in e for e in errors)


def test_each_valid_mode_passes():
    for mode in ("fully_autonomous", "autonomous_with_approval", "planning_only"):
        config = AutoScheduleConfig(mode=mode)
        assert validate_autoschedule_config(config) == []


def test_project_path_must_exist(tmp_path):
    missing = AutoScheduleConfig(projects=[ProjectConfig(path="/definitely/not/here")])
    present = AutoScheduleConfig(projects=[ProjectConfig(path=str(tmp_path))])

    assert any(
        "path does not exist" in e for e in validate_autoschedule_config(missing)
    )
    assert validate_autoschedule_config(present) == []


def test_project_priority_range_is_enforced(tmp_path):
    config = AutoScheduleConfig(
        projects=[ProjectConfig(path=str(tmp_path), priority=101)]
    )

    errors = validate_autoschedule_config(config)

    assert any("priority must be 0-100" in e for e in errors)


def test_negative_budgets_are_reported():
    config = AutoScheduleConfig()
    config.budget.daily_budget = -1
    config.budget.monthly_budget = -2

    errors = validate_autoschedule_config(config)

    assert any("daily_budget" in e for e in errors)
    assert any("monthly_budget" in e for e in errors)


def test_negative_max_job_cost_is_reported():
    config = AutoScheduleConfig()
    config.execution.max_job_cost = -0.5

    errors = validate_autoschedule_config(config)

    assert any("max_job_cost" in e for e in errors)


# --- the loader ----------------------------------------------------------------


def test_load_returns_a_config_even_without_a_home_config(tmp_path, monkeypatch):
    """No autoschedule section must yield the defaults, not a crash."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))

    config = load_autoschedule_config()

    assert isinstance(config, AutoScheduleConfig)
    assert config.enabled is True
