"""Board fallback for the kanban worker stop guard (#165251).

Context compression prunes old ``messages``, so the assistant/tool pair that
carried ``kanban_complete`` (or another terminal handoff) can be gone by the
time the turn-end guard runs. The board still knows: ``task_runs.outcome`` for
this worker's task is durable. These tests pin that the guard reads it, skips
the nudge when a handoff is already recorded, and degrades to today's nudge
(never to an exception) when the board cannot be read.
"""

from __future__ import annotations

import pytest

from agent import kanban_stop
from agent.kanban_stop import build_kanban_stop_nudge, session_called_kanban_terminal

TASK_ID = "t_165251"


@pytest.fixture
def worker(monkeypatch):
    """Dispatcher-owned kanban worker with the nudge enabled."""
    for var in ("HERMES_KANBAN_TASK", "HERMES_KANBAN_STOP_NUDGE"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("HERMES_KANBAN_TASK", TASK_ID)
    return monkeypatch


# Transcript after compression pruned the terminal call: only prose is left.
PRUNED_MESSAGES = [
    {"role": "user", "content": "work kanban task"},
    {"role": "assistant", "content": "Done — I completed the card and reported the result."},
]


def _recorded_reader(monkeypatch, value):
    calls = []

    def _reader(task_id):
        calls.append(task_id)
        return value

    monkeypatch.setattr(kanban_stop, "board_handoff_already_recorded", _reader, raising=False)
    return calls


def _exploding_reader(monkeypatch):
    monkeypatch.setattr(
        kanban_stop,
        "board_handoff_already_recorded",
        lambda task_id: (_ for _ in ()).throw(AssertionError("board must not be read")),
        raising=False,
    )


# ── The reported bug: durable handoff + pruned transcript ⇒ no nudge ─────────


def test_no_nudge_when_board_handoff_survives_pruned_transcript(temp_board, monkeypatch):
    """End-to-end issue shape: terminal call pruned, terminal outcome durable on the board."""
    kb, kbc = temp_board
    with kbc.connect_closing() as conn:
        done = kb.create_task(conn, title="done", assignee="worker")
        kb.claim_task(conn, done)
        assert kb.complete_task(conn, done, summary="handed off", force=True) is True
    monkeypatch.setenv("HERMES_KANBAN_TASK", done)
    monkeypatch.delenv("HERMES_KANBAN_STOP_NUDGE", raising=False)

    assert session_called_kanban_terminal(PRUNED_MESSAGES) is False
    assert build_kanban_stop_nudge(messages=PRUNED_MESSAGES, attempts=0) is None
    assert kanban_stop.board_handoff_already_recorded(done) is True


def test_nudge_when_board_has_no_terminal_outcome(worker):
    """``crashed``/``None``-style outcomes leave the guard doing its job."""
    _recorded_reader(worker, False)

    nudge = build_kanban_stop_nudge(messages=PRUNED_MESSAGES, attempts=0)

    assert nudge is not None
    assert "kanban_complete" in nudge and TASK_ID in nudge


def test_reader_exception_degrades_to_nudge(worker, tmp_path):
    """A broken board must not raise and must not silence the guard."""
    # ``kanban.db`` as a directory: resolving the path succeeds, opening it cannot.
    (tmp_path / "kanban.db").mkdir()
    worker.setenv("HERMES_KANBAN_HOME", str(tmp_path))
    worker.delenv("HERMES_KANBAN_DB", raising=False)
    worker.delenv("HERMES_KANBAN_BOARD", raising=False)

    assert kanban_stop.board_handoff_already_recorded(TASK_ID) is False
    assert build_kanban_stop_nudge(messages=PRUNED_MESSAGES, attempts=0) is not None


def test_board_not_read_when_transcript_already_has_terminal_call(worker):
    """Cheap in-memory detector wins; the board is the fallback, not the default."""
    _exploding_reader(worker)
    messages = [
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "1",
                    "type": "function",
                    "function": {"name": "kanban_complete", "arguments": "{}"},
                }
            ],
        },
        {"role": "tool", "name": "kanban_complete", "tool_call_id": "1", "content": "done"},
    ]

    assert build_kanban_stop_nudge(messages=messages) is None


def test_board_not_read_when_nudge_disabled(worker):
    worker.setenv("HERMES_KANBAN_STOP_NUDGE", "0")
    _exploding_reader(worker)

    assert build_kanban_stop_nudge(messages=PRUNED_MESSAGES) is None


def test_board_not_read_when_attempt_budget_exhausted(worker):
    _exploding_reader(worker)

    assert build_kanban_stop_nudge(messages=PRUNED_MESSAGES, attempts=2, max_attempts=2) is None


# ── Reader against a real temporary board ───────────────────────────────────


@pytest.fixture
def temp_board(tmp_path, monkeypatch):
    """Isolated board under ``HERMES_KANBAN_HOME`` with the real schema."""
    for var in ("HERMES_KANBAN_DB", "HERMES_KANBAN_BOARD"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("HERMES_KANBAN_HOME", str(tmp_path))
    from hermes_cli import kanban_db, kanban_db_connect

    kanban_db_connect.init_db()
    return kanban_db, kanban_db_connect


def test_reader_reports_terminal_run_outcome(temp_board):
    kb, kbc = temp_board
    assert kanban_stop.board_handoff_already_recorded(TASK_ID) is False  # nothing on the board yet

    with kbc.connect_closing() as conn:
        done = kb.create_task(conn, title="done", assignee="worker")
        kb.claim_task(conn, done)
        assert kb.complete_task(conn, done, summary="handed off", force=True) is True

        crashed = kb.create_task(conn, title="crashed", assignee="worker")
        kb.claim_task(conn, crashed)
        kb._end_run(conn, crashed, outcome="crashed", status="crashed", error="boom")

    assert kanban_stop.board_handoff_already_recorded(done) is True
    assert kanban_stop.board_handoff_already_recorded(crashed) is False


def test_nudge_when_board_run_crashed(temp_board, monkeypatch):
    """A run that died without a handoff keeps today's nudge, end to end."""
    kb, kbc = temp_board
    with kbc.connect_closing() as conn:
        crashed = kb.create_task(conn, title="crashed", assignee="worker")
        kb.claim_task(conn, crashed)
        kb._end_run(conn, crashed, outcome="crashed", status="crashed", error="boom")

    monkeypatch.setenv("HERMES_KANBAN_TASK", crashed)
    monkeypatch.delenv("HERMES_KANBAN_STOP_NUDGE", raising=False)

    assert kanban_stop.board_handoff_already_recorded(crashed) is False
    nudge = build_kanban_stop_nudge(messages=PRUNED_MESSAGES, attempts=0)
    assert nudge is not None and crashed in nudge


def test_nudge_when_board_run_has_no_outcome_yet(temp_board, monkeypatch):
    """A claimed run still in flight (``outcome`` NULL) is not a handoff."""
    kb, kbc = temp_board
    with kbc.connect_closing() as conn:
        running = kb.create_task(conn, title="running", assignee="worker")
        kb.claim_task(conn, running)

    monkeypatch.setenv("HERMES_KANBAN_TASK", running)
    monkeypatch.delenv("HERMES_KANBAN_STOP_NUDGE", raising=False)

    assert kanban_stop.board_handoff_already_recorded(running) is False
    assert build_kanban_stop_nudge(messages=PRUNED_MESSAGES, attempts=0) is not None


def test_reader_false_for_unknown_task(temp_board):
    assert kanban_stop.board_handoff_already_recorded(TASK_ID) is False


def test_reader_missing_board_is_false_and_creates_nothing(tmp_path, monkeypatch):
    for var in ("HERMES_KANBAN_DB", "HERMES_KANBAN_BOARD"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("HERMES_KANBAN_HOME", str(tmp_path))

    assert kanban_stop.board_handoff_already_recorded(TASK_ID) is False
    assert not (tmp_path / "kanban.db").exists()
