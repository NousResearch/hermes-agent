"""A needs-user blocker's judge sees the assistant turn that asked (its options and recommendation),
so a concise reply like "REC" or "do all rec" resolves the choice instead of burning the three
blocker checks and parking the goal (#180545). Strictness is untouched: the judge may only accept
what that turn offered, and a reply that does not resolve the blocker still keeps the goal paused."""
import pytest

from hermes_cli.goals import manager as goals

OPTIONS_TURN = (
    "Pick a deploy target:\n"
    "1. Staging (recommended) - fast, mirrors production config\n"
    "2. Production - needs a change window\n"
    "Reply with the number or 'REC' for my recommendation."
)


def _pause(monkeypatch, session_id="goal-blocker-context"):
    monkeypatch.setattr(goals, "judge_goal",
                        lambda *a, **k: ("needs_user", "waiting on you: pick a deploy target", False, None, False))
    mgr = goals.GoalManager(session_id=session_id)
    mgr.set("ship the release")
    decision = mgr.evaluate_after_turn(OPTIONS_TURN)
    assert decision["verdict"] == "needs_user"
    return mgr


def test_the_pause_captures_the_asking_turn(monkeypatch):
    mgr = _pause(monkeypatch, "goal-ctx-capture")
    assert "Staging (recommended)" in (mgr.state.blocker_context or "")
    assert "Production" in (mgr.state.blocker_context or "")


def test_concise_reply_is_judged_against_the_options(monkeypatch):
    mgr = _pause(monkeypatch, "goal-ctx-rec")
    seen = {}

    def judge(goal, last_response, **kwargs):
        seen["prompt"], seen["evidence"] = goal, last_response
        return "done", "the reply accepts the recommended option", False, None, False

    monkeypatch.setattr(goals, "judge_goal", judge)

    decision = mgr.evaluate_after_turn("", user_initiated=True, user_message="REC")

    assert "The assistant turn that asked this" in seen["evidence"]
    assert "Staging (recommended)" in seen["evidence"]
    assert "REC" in seen["evidence"]
    assert "never infer" in seen["prompt"]
    assert decision["status"] == "active"
    assert decision["verdict"] == "cleared"


def test_a_reply_that_resolves_nothing_still_parks(monkeypatch):
    mgr = _pause(monkeypatch, "goal-ctx-miss")
    monkeypatch.setattr(goals, "judge_goal",
                        lambda *a, **k: ("needs_user", "the reply does not pick a deploy target", False, None, False))

    decision = mgr.evaluate_after_turn("", user_initiated=True, user_message="REC TILL DONE")

    assert decision["status"] == "paused"
    assert mgr.awaiting_user()


def test_a_pause_without_context_keeps_the_old_evidence(monkeypatch):
    """States persisted before `blocker_context` existed (or a needs_user pause with an empty turn)
    judge exactly as before: no context block, reply only."""
    monkeypatch.setattr(goals, "judge_goal",
                        lambda *a, **k: ("needs_user", "waiting on you: approve the window", False, None, False))
    mgr = goals.GoalManager(session_id="goal-ctx-legacy")
    mgr.set("ship the release")
    mgr.evaluate_after_turn("")
    assert mgr.awaiting_user()
    seen = {}

    def judge(goal, last_response, **kwargs):
        seen["evidence"] = last_response
        return "done", "approved", False, None, False

    monkeypatch.setattr(goals, "judge_goal", judge)
    mgr.evaluate_after_turn("", user_initiated=True, user_message="go ahead")
    assert "The assistant turn that asked this" not in seen["evidence"]
    assert seen["evidence"] == "User's reply:\ngo ahead"
