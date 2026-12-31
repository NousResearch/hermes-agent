"""The judge must receive every authoritative criterion, even in long goals."""

import time
from types import SimpleNamespace

import pytest

from hermes_cli.goals import manager as goals


@pytest.mark.parametrize("surface", ["goal", "contract", "subgoals", "contract_subgoals"])
def test_judge_preserves_complete_criteria(monkeypatch, surface):
    marker = "MANDATORY_FINAL_ACCEPTANCE_CRITERION"
    long_text = "A required acceptance condition. " * 170 + marker
    goal = long_text if surface == "goal" else "Finish the work"
    contract = (
        goals.GoalContract(verification=long_text, stop_when="Stop on unavailable authority")
        if surface in {"contract", "contract_subgoals"} else None
    )
    subgoals = [long_text] if surface in {"subgoals", "contract_subgoals"} else None
    captured = []

    def capture(_call, _system, prompt, _timeout):
        captured.append(prompt)
        return '{"verdict":"continue","reason":"test"}'

    monkeypatch.setattr(goals, "_call_goal_judge_llm", capture)
    goals.judge_goal(goal, "Work remains", contract=contract, subgoals=subgoals, timeout=1)

    assert len(captured) == 1
    assert long_text in captured[0]
    if contract:
        assert contract.render_block() in captured[0]
    if subgoals:
        assert captured[0].count(marker) == (2 if contract else 1)


def test_response_preview_remains_bounded(monkeypatch):
    captured = []

    def capture(_call, _system, prompt, _timeout):
        captured.append(prompt)
        return '{"verdict":"continue","reason":"test"}'

    monkeypatch.setattr(goals, "_call_goal_judge_llm", capture)
    response = "X" * (goals._JUDGE_RESPONSE_SNIPPET_CHARS * 2)
    goals.judge_goal("Finish the work", response, timeout=1)
    assert response not in captured[0]
    assert "X" * (goals._JUDGE_RESPONSE_SNIPPET_CHARS // 3) in captured[0]


def test_drafted_contract_is_based_on_the_complete_objective(monkeypatch):
    captured = []
    monkeypatch.setattr(goals, "_call_goal_judge_llm", lambda _call, _system, prompt, _timeout: captured.append(prompt) or "{}")
    objective = "A required acceptance condition. " * 170 + "MANDATORY_FINAL_ACCEPTANCE_CRITERION"
    goals.draft_contract(objective, timeout=1)
    assert objective in captured[0]


@pytest.mark.parametrize("surface", ["goal", "loop"])
@pytest.mark.parametrize("limit, status", [(12_000, "done"), (100, "paused")])
def test_goal_too_long_for_the_judge_is_shortened_once_then_paused(tmp_path, monkeypatch, surface, limit, status):
    """A context overflow never goes away by working on: no further paid turn may run on it."""
    from hermes_cli.loops import LoopManager
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    goals._DB_CACHE.clear()
    prompts = []

    def judge(*, messages, **_kw):
        prompts.append(messages[1]["content"])
        if len(prompts[-1]) > limit:
            error = RuntimeError("This model's maximum context length is exceeded")
            error.status_code, error.body = 400, {"error": {"code": "context_length_exceeded"}}
            raise error
        content = '{"verdict": "done", "reason": "all there"}'
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content))])

    monkeypatch.setattr("agent.auxiliary_client.call_llm", judge)
    text = "FIRST_CRITERION " + "A required acceptance condition. " * 600 + "LAST_CRITERION"
    if surface == "goal":
        manager = goals.GoalManager(session_id="long")
        manager.set(text)
        decision = manager.evaluate_after_turn("All of it is finished")
        assert decision["should_continue"] is False
    else:
        manager = LoopManager(session_id="long")
        manager.set("check the build", interval_seconds=300, until=text).next_due_at = time.time() - 1
        manager.fire_tick()
        decision = manager.complete_tick("All of it is finished")
    goals._DB_CACHE.clear()
    assert decision["status"] == status
    assert [text in prompt for prompt in prompts] == [True, False]
    assert "FIRST_CRITERION" in prompts[1] and "LAST_CRITERION" in prompts[1]
    if status == "paused":
        assert "auxiliary.goal_judge" in decision["message"] and "unachievable" not in decision["message"]
