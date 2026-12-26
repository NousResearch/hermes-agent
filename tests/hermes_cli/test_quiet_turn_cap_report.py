"""``hermes chat -Q`` names a turn that stopped on its tool-calling iteration cap.

A capped wake of another seat exits rc=1 while everything the turn wrote before the cap is
already persisted, so a caller reading only the exit code books total failure and has to mine
the target's ``agent.log`` for the reason. The quiet driver says it on stderr beside the
``session_id:`` line, and the turn report a spawner books the delivery from carries the typed
reason. (The ``--stream-json`` result record gets the same field from #134665.)
"""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

import cli
from hermes_cli.quiet_single_query import TURN_REPORT_FILE_ENV

CAP = "max_iterations_reached(30/30)"


@pytest.fixture(autouse=True)
def _plain_one_shot_env(monkeypatch):
    monkeypatch.delenv("HERMES_KANBAN_GOAL_MODE", raising=False)
    monkeypatch.delenv("HERMES_KANBAN_TASK", raising=False)
    monkeypatch.delenv(TURN_REPORT_FILE_ENV, raising=False)


def _drive(monkeypatch, result, *, report_path=None):
    """Run one quiet one-shot over *result*; returns the process exit code."""
    if report_path is not None:
        monkeypatch.setenv(TURN_REPORT_FILE_ENV, str(report_path))
    agent = SimpleNamespace(run_conversation=lambda **kwargs: dict(result), session_id="s-1")
    with pytest.raises(SystemExit) as exc:
        cli._run_quiet_single_query(
            SimpleNamespace(agent=agent, conversation_history=[], session_id="s-1"), "handoff",
        )
    return exc.value.code


def test_capped_turn_names_the_reason_on_stderr(monkeypatch, capsys):
    """rc=1 with the answer on stdout, and the cap named on stderr instead of only in agent.log."""
    code = _drive(monkeypatch, {"final_response": "stamp landed; bookkeeping left", "completed": False,
                                "turn_exit_reason": CAP})

    captured = capsys.readouterr()
    assert code == 1
    assert captured.out.strip() == "stamp landed; bookkeeping left"  # stdout stays the answer alone
    assert f"turn_exit_reason: {CAP}" in captured.err
    assert "--max-turns" in captured.err  # names the flag that sizes the budget


def test_completed_turn_reports_no_cap(monkeypatch, capsys):
    code = _drive(monkeypatch, {"final_response": "done", "turn_exit_reason": "text_response(finish_reason=stop)"})

    captured = capsys.readouterr()
    assert code == 0
    assert captured.out.strip() == "done"
    assert "turn_exit_reason:" not in captured.err


def test_turn_report_carries_the_reason(monkeypatch, tmp_path):
    """A spawner that books the turn from the report file reads the cap without parsing logs."""
    report = tmp_path / "turn.json"

    code = _drive(monkeypatch, {"final_response": "partial", "completed": False, "turn_exit_reason": CAP},
                  report_path=report)

    record = json.loads(report.read_text())
    assert code == 1
    assert record["exit_code"] == 1
    assert record["turn_exit_reason"] == CAP
