"""A spend-ceiling stop on a LATER turn of a ``hermes chat -Q`` run still decides the exit.

The first turn can finish under budget and a follow-up (handed-back /steer, Kanban goal turn) can
reach the ceiling. That later stop must exit 5/6 with its ``spend_ceiling:`` stderr record, and a
goal worker must stop continuing instead of nudging a stopped agent.
"""

from __future__ import annotations

import json
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import patch

import pytest

import cli
from agent.spend_ceiling import SPEND_CEILING_EXIT_CODE

_STOP = {"stop": "ceiling", "ceiling_usd": 0.5, "estimated_usd": 0.51, "overshoot_usd": 0.01, "model_calls": 3}


@pytest.fixture(autouse=True)
def _plain_env(monkeypatch):
    for name in ("HERMES_KANBAN_GOAL_MODE", "HERMES_KANBAN_TASK", "HERMES_KANBAN_RUN_ID", "HERMES_TURN_AUTHOR"):
        monkeypatch.delenv(name, raising=False)


def _ok(text, steer=None):
    result = {"final_response": text, "messages": [{"role": "assistant", "content": text}], "completed": True}
    if steer:
        result["pending_steer"] = steer
    return result


def _stopped():
    return {"final_response": "Spend ceiling reached", "messages": [], "completed": False,
            "spend_ceiling": dict(_STOP)}


def _run(script):
    seen: list = []
    script = list(script)

    def run_conversation(**kwargs):
        seen.append(kwargs["user_message"])
        return script.pop(0) if script else _ok("extra turn")

    agent = SimpleNamespace(run_conversation=run_conversation, session_id="s-1")
    with patch("agent.kanban_turn_recovery.recover_failed_kanban_turns", lambda *a, **k: None), \
            pytest.raises(SystemExit) as exc:
        cli._run_quiet_single_query(SimpleNamespace(agent=agent, conversation_history=[], session_id="s-1"), "hello")
    return exc.value.code, seen


def _ceiling_lines(err):
    return [json.loads(line.split(": ", 1)[1]) for line in err.splitlines() if line.startswith("spend_ceiling: ")]


def test_steer_follow_up_that_hits_the_ceiling_keeps_the_report_and_exit(capsys):
    code, seen = _run([_ok("first answer", "and also this"), _stopped()])
    assert seen == ["hello", "and also this"]
    assert code == SPEND_CEILING_EXIT_CODE
    assert _ceiling_lines(capsys.readouterr().err) == [_STOP]


def test_quiet_goal_worker_stopped_by_the_ceiling_exits_6_and_stops_continuing(monkeypatch, capsys):
    monkeypatch.setenv("HERMES_KANBAN_TASK", "t_goal")
    monkeypatch.setenv("HERMES_KANBAN_GOAL_MODE", "1")
    from hermes_cli import kanban_db, kanban_db_connect
    from hermes_cli.goals import kanban_loop

    @contextmanager
    def _conn(*_a, **_k):
        yield None

    monkeypatch.setattr(kanban_db_connect, "connect_closing", _conn)
    monkeypatch.setattr(kanban_db, "get_task", lambda _c, _t: SimpleNamespace(title="goal", body="", goal_max_turns=5))
    monkeypatch.setattr(kanban_db, "goal_run_status", lambda *_a: "running")
    monkeypatch.setattr(kanban_db, "block_task", lambda *_a, **_k: None)
    monkeypatch.setattr(kanban_loop, "judge_goal", lambda *_a: ("continue", "keep going", False, False, False))

    code, seen = _run([_ok("first answer"), _stopped()])
    assert len(seen) == 2, f"goal loop kept nudging a ceiling-stopped worker: {seen}"
    assert code == SPEND_CEILING_EXIT_CODE
    assert _ceiling_lines(capsys.readouterr().err) == [_STOP]
