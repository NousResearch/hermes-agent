"""Regression tests for persisted automation state codecs."""

import pytest


@pytest.mark.parametrize("state_name", ["GoalState", "HeartbeatState", "LoopState"])
@pytest.mark.parametrize("raw", ["{bad", "[]"])
def test_corrupt_automation_state_is_non_actionable(state_name, raw):
    from session_rules import automation

    assert getattr(automation, state_name).from_json(raw) is None


@pytest.mark.parametrize(
    ("state_name", "raw"),
    [
        ("GoalState", '{"turns_used":{"x":1}}'),
        ("HeartbeatState", '{"interval_seconds":"bad"}'),
        ("LoopState", '{"interval_seconds":"bad"}'),
    ],
)
def test_invalid_automation_state_fields_are_non_actionable(state_name, raw):
    from session_rules import automation

    assert getattr(automation, state_name).from_json(raw) is None


@pytest.mark.parametrize(
    ("state_cls", "raw"),
    [
        ("goal", '{bad'),
        ("goal", '{"turns_used":{"x":1}}'),
        ("heartbeat", '[]'),
        ("heartbeat", '{"interval_seconds":"bad"}'),
    ],
)
def test_cli_automation_decoders_reject_corrupt_state(state_cls, raw):
    if state_cls == "goal":
        from hermes_cli.goals.manager import GoalState

        decoder = GoalState
    else:
        from hermes_cli.heartbeat import HeartbeatState

        decoder = HeartbeatState

    assert decoder.from_json(raw) is None
