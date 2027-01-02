"""#170166: every kanban judgment uses the worker's route as of its latest turn, on both worker paths."""

from types import SimpleNamespace

import pytest

from agent import auxiliary_client as aux
from hermes_cli.goals import kanban_loop


def _cli_worker(tmp_path, monkeypatch):
    from hermes_cli import kanban_db as kb
    from hermes_cli.cli_single_query import _run_kanban_goal_loop_q
    from hermes_cli.kanban_db_connect import connect_closing

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    kb.init_db()
    with connect_closing() as conn:
        task_id = kb.create_task(conn, title="ship it", assignee="default")
        kb.claim_task(conn, task_id)
    monkeypatch.setenv("HERMES_KANBAN_TASK", task_id)
    monkeypatch.delenv("HERMES_KANBAN_RUN_ID", raising=False)
    agent = SimpleNamespace(provider="first")
    agent._current_main_runtime = lambda: {"provider": agent.provider, "model": "m"}

    def turn(prompt):
        agent.provider = "fallback"  # the turn fell back to another provider
        return "still working"

    return lambda: _run_kanban_goal_loop_q(SimpleNamespace(agent=agent), "started", run_turn=turn)


def _gateway_worker(tmp_path, monkeypatch):
    from gateway import session_kanban
    from tests.gateway.test_session_kanban_turn_recovery import _Agent, _claimed_frame

    _, _, frame = _claimed_frame(tmp_path, monkeypatch, goal_mode=True)

    class Agent(_Agent):
        provider = "first"

        def _current_main_runtime(self):
            return {"provider": self.provider, "model": "m"}

        def run_conversation(self, message, conversation_history=None, turn_author=None):
            if self.calls:
                self.provider = "fallback"  # the second (goal-loop) turn fell back
            return super().run_conversation(message, conversation_history, turn_author)

    done = {"completed": True, "final_response": "still working"}
    return lambda: session_kanban.run_worker_turns(Agent([done, done]), frame, [])


@pytest.mark.parametrize("worker", [_cli_worker, _gateway_worker], ids=["cli", "gateway"])
def test_kanban_judge_follows_the_workers_route_after_each_turn(tmp_path, monkeypatch, worker):
    run = worker(tmp_path, monkeypatch)
    judged_on = []

    def judge(goal, response, **kwargs):
        judged_on.append(aux._normalize_main_runtime(None).get("provider"))
        return ("continue" if len(judged_on) == 1 else "blocked"), "r", False, None, False

    monkeypatch.setattr(kanban_loop, "judge_goal", judge)

    run()

    assert judged_on == ["first", "fallback"]
