"""Worker reserialization must preserve the CLI goal resume boundary."""

from hermes_cli.goals.manager import GoalState as CliGoal
from session_rules.automation import GoalState


def test_worker_roundtrip_preserves_blocker_and_evidence():
    goal = CliGoal(
        goal="Publish", status="paused", last_verdict="needs_user",
        blocker_since=12.5, blocker_seq=0, blocker_checks=2,
        next_blocker_check_at=21.5, blocker_verify_pending=True,
        criteria_initialized=True, evidence={"published": ["release log"]},
    )
    restored = CliGoal.from_json(GoalState.from_json(goal.to_json()).to_json())
    assert restored == goal


def test_legacy_goal_has_no_pending_check():
    goal = GoalState.from_json('{"goal":"Publish"}')
    assert goal.blocker_seq is None
    assert not goal.blocker_verify_pending
    assert not goal.criteria_initialized
    assert not goal.evidence
