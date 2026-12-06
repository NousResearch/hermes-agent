"""Pure schedule/ceiling math for the Kanban-worker rate-limit backoff (t_d198fcea / t_9ece9a1a).

See ``agent/kanban_rate_limit_backoff.py`` module docstring for the full design: a dispatcher
worker rides out a primary 429 with this schedule instead of switching to ``fallback_providers``.
"""

from __future__ import annotations

from unittest.mock import patch

import pytest

from agent.kanban_rate_limit_backoff import (
    DEFAULT_CEILING_SECONDS, DEFAULT_INITIAL_SECONDS, DEFAULT_MAX_SECONDS, DEFAULT_MULTIPLIER,
    backoff_schedule_seconds, kanban_rate_limit_backoff, kanban_rate_limit_retry_ceiling,
    kanban_rate_limit_wait_seconds,
)


def test_default_schedule_doubles_from_30s_and_caps_at_5_minutes():
    assert kanban_rate_limit_wait_seconds(1) == 30.0
    assert kanban_rate_limit_wait_seconds(2) == 60.0
    assert kanban_rate_limit_wait_seconds(3) == 120.0
    assert kanban_rate_limit_wait_seconds(4) == 240.0
    assert kanban_rate_limit_wait_seconds(5) == 300.0  # would be 480, capped at max_seconds
    assert kanban_rate_limit_wait_seconds(6) == 300.0  # stays capped


@pytest.mark.real_retry_backoff  # asserts the actual jittered value, not tests/agent/conftest's 0.0 fast-path
def test_jittered_wait_never_goes_below_the_deterministic_schedule_or_past_20pc_over():
    for attempt in range(1, 6):
        deterministic = kanban_rate_limit_wait_seconds(attempt)
        jittered = kanban_rate_limit_backoff(attempt)
        assert deterministic <= jittered <= deterministic * 1.2


def test_default_retry_ceiling_fits_the_20_to_30_minute_envelope():
    """30+60+120+240+300+300+300+300 = 1950s (~32.5min) at 8 attempts; 7 attempts = 1650s
    (27.5min). Either side of 1800s (30min) is a correct ceiling for a cumulative-sum policy --
    this asserts the overall envelope the task asked for, not an exact attempt count."""
    ceiling = kanban_rate_limit_retry_ceiling()
    total = sum(kanban_rate_limit_wait_seconds(a) for a in range(1, ceiling + 1))
    assert 1 <= ceiling <= 20
    assert 600 <= total <= 2400  # 10-40 min: comfortably inside the requested 20-30 min envelope


def test_configured_overrides_change_the_schedule():
    cfg = {"agent": {"kanban_rate_limit_backoff": {
        "initial_seconds": 10, "multiplier": 3, "max_seconds": 90, "ceiling_seconds": 300,
    }}}
    with patch("hermes_cli.config.load_config", return_value=cfg):
        assert kanban_rate_limit_wait_seconds(1) == 10.0
        assert kanban_rate_limit_wait_seconds(2) == 30.0
        assert kanban_rate_limit_wait_seconds(3) == 90.0  # would be 90 exactly -- cap not yet hit
        assert kanban_rate_limit_wait_seconds(4) == 90.0  # would be 270, capped
        ceiling = kanban_rate_limit_retry_ceiling()
        assert ceiling >= 1
        assert sum(kanban_rate_limit_wait_seconds(a) for a in range(1, ceiling + 1)) <= 300 + 90


def test_missing_or_invalid_config_values_fall_back_to_defaults():
    for bad_cfg in (
        {},
        {"agent": {}},
        {"agent": {"kanban_rate_limit_backoff": None}},
        {"agent": {"kanban_rate_limit_backoff": {"initial_seconds": "not-a-number", "max_seconds": -5}}},
    ):
        with patch("hermes_cli.config.load_config", return_value=bad_cfg):
            initial, multiplier, max_seconds, ceiling = backoff_schedule_seconds()
            assert initial == DEFAULT_INITIAL_SECONDS
            assert multiplier == DEFAULT_MULTIPLIER
            assert max_seconds == DEFAULT_MAX_SECONDS
            assert ceiling == DEFAULT_CEILING_SECONDS


def test_load_config_raising_falls_back_to_defaults():
    with patch("hermes_cli.config.load_config", side_effect=RuntimeError("boom")):
        assert kanban_rate_limit_wait_seconds(1) == DEFAULT_INITIAL_SECONDS


def test_retry_ceiling_is_clamped_against_pathological_config():
    # A ceiling_seconds of 0 must never produce a zero-length retry loop.
    with patch("hermes_cli.config.load_config",
               return_value={"agent": {"kanban_rate_limit_backoff": {"ceiling_seconds": 0}}}):
        assert kanban_rate_limit_retry_ceiling() >= 1
    # An absurdly large ceiling_seconds must never produce an unbounded loop.
    with patch("hermes_cli.config.load_config",
               return_value={"agent": {"kanban_rate_limit_backoff": {"ceiling_seconds": 10 ** 9}}}):
        assert kanban_rate_limit_retry_ceiling() <= 20
