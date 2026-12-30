"""Regression tests for persisted automation state codecs."""

import pytest


@pytest.mark.parametrize(
    ("state_name", "expected_fields"),
    [
        ("GoalState", {"status": "paused", "goal": ""}),
        ("HeartbeatState", {"status": "paused", "prompt": "", "interval_seconds": 0}),
        ("LoopState", {"status": "paused", "prompt": ""}),
    ],
)
@pytest.mark.parametrize("raw", ["{bad", "[]"])
def test_corrupt_automation_state_loads_paused_defaults(state_name, expected_fields, raw):
    from session_rules import automation

    state = getattr(automation, state_name).from_json(raw)

    for field, expected in expected_fields.items():
        assert getattr(state, field) == expected
