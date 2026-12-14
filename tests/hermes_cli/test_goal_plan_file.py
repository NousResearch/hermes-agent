"""/goal planfile: a linked plan file is the authority each progress check re-reads."""

from unittest.mock import patch

from hermes_cli.goal_command import dispatch_goal_command
from hermes_cli.goals.manager import GoalManager


def _goal_with_plan(tmp_path, monkeypatch, session_id):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("TERMINAL_CWD", raising=False)
    plan = tmp_path / "training-plan.md"
    plan.write_text("Tuesday: 5 km easy\n", encoding="utf-8")
    mgr = GoalManager(session_id=session_id)
    dispatch_goal_command(mgr, "Run the half marathon in March", authorize_gate=lambda: None)
    result = dispatch_goal_command(mgr, "planfile training-plan.md", authorize_gate=lambda: None)
    assert not result.error, result.output
    return mgr, plan


def test_each_progress_check_reads_the_plans_current_revision(tmp_path, monkeypatch):
    mgr, plan = _goal_with_plan(tmp_path, monkeypatch, "plan-revision-sid")
    first = mgr.next_continuation_prompt()
    assert str(plan) in first and "changed" not in first

    # Tuesday's plan changes after the session started; a fresh manager (new process) sees it too.
    plan.write_text("Tuesday: rest day (sore calf)\n", encoding="utf-8")
    second = GoalManager(session_id="plan-revision-sid").next_continuation_prompt()
    old_revision = first.split("revision ", 1)[1].split()[0]
    new_revision = second.split("revision ", 1)[1].split()[0]
    assert new_revision != old_revision
    assert f"changed since the last check (was {old_revision})" in second
    # The plan is named, never pasted: the agent re-reads the file itself.
    assert "rest day" not in second and "5 km" not in second


def test_a_missing_plan_pauses_the_goal_and_asks_instead_of_guessing(tmp_path, monkeypatch):
    mgr, plan = _goal_with_plan(tmp_path, monkeypatch, "plan-missing-sid")
    plan.unlink()
    # Even a judge that calls the goal done cannot complete it while its plan is gone.
    with patch("hermes_cli.goals.manager.judge_goal", return_value=("done", "week logged", False, None, False)):
        decision = mgr.evaluate_after_turn("Step 4: checked this week's plan and logged progress.")
    assert (decision["status"], decision["should_continue"]) == ("paused", False)
    assert str(plan) in decision["message"] and "not rebuild it from memory" in decision["message"]

    # Resuming with the file still gone starts no turn: the user is asked for the plan instead.
    resumed = dispatch_goal_command(mgr, "resume", authorize_gate=lambda: None)
    assert resumed.prompt is None and str(plan) in resumed.output
    assert GoalManager(session_id="plan-missing-sid").state.status == "paused"

    # Once the plan is back, resume continues from its current revision.
    plan.write_text("Tuesday: rest day (sore calf)\n", encoding="utf-8")
    resumed = dispatch_goal_command(mgr, "resume", authorize_gate=lambda: None)
    assert resumed.prompt and str(plan) in resumed.prompt and "unavailable" not in resumed.prompt
