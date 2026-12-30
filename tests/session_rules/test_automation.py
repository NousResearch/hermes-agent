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


@pytest.mark.parametrize(
    ("manager_cls", "raw"),
    [
        (manager_cls, raw)
        for manager_cls, raw in (
            ("goal", "{bad"),
            ("goal", "[]"),
            ("goal", '{"turns_used":{"x":1}}'),
            ("heartbeat", "{bad"),
            ("heartbeat", "[]"),
            ("heartbeat", '{"interval_seconds":"bad"}'),
            ("loop", "{bad"),
            ("loop", "[]"),
            ("loop", '{"interval_seconds":"bad"}'),
        )
    ],
)
def test_gateway_manager_adoption_rejects_corrupt_state(manager_cls, raw):
    from hermes_cli.gateway_automation import (
        GatewayGoalManager,
        GatewayHeartbeatManager,
        GatewayLoopManager,
    )

    manager_type = {
        "goal": GatewayGoalManager,
        "heartbeat": GatewayHeartbeatManager,
        "loop": GatewayLoopManager,
    }[manager_cls]
    manager = manager_type("corrupt", connection=None, load=False)

    assert manager._adopt(raw) is None
    assert manager.state is None
