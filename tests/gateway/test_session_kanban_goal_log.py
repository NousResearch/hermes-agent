"""A goal_mode Kanban worker on the gateway path records its per-turn verdicts.

The gateway (managed worker) path runs the goal loop in-process, not through the
one-shot CLI worker, so the loop's own ``log`` callback was never wired: the
per-turn verdicts were dropped and the card read as "running but silent". The
verdict lines belong in the card's own worker log — the file ``hermes kanban log
<card>`` reads — which is NOT where a ``print`` from a managed worker lands (its
stdout is the binary frame channel; its stderr is drained into the profile's
managed-worker.log).
"""
from __future__ import annotations

import json

from gateway import session_kanban


class _Agent:
    session_id = "s1"

    def __init__(self, results):
        self.results = list(results)
        self._session_db = self

    def get_messages_as_conversation(self, _sid, **_kwargs):
        return [{"role": "user", "content": "from-store"}]

    def run_conversation(self, message, conversation_history=None, turn_author=None):
        return self.results.pop(0)


def _context(tmp_path, task_id="t_goallog"):
    return {
        "db": str(tmp_path / "kanban.db"),
        "task_id": task_id,
        "run_id": 1,
        "claim_lock": "lock",
        "skills": [],
        "context": "",
        "goal_mode": True,
        "goal_text": "g",
        "goal_max_turns": 3,
        "board": "default",
    }


def test_card_log_writer_appends_verdicts_to_the_card_log(tmp_path, monkeypatch):
    """The writer appends to the exact file ``hermes kanban log`` reads."""
    from hermes_cli import kanban_db as kb

    monkeypatch.setenv("HERMES_KANBAN_HOME", str(tmp_path))
    monkeypatch.delenv("HERMES_KANBAN_DB", raising=False)
    context = _context(tmp_path)
    write = session_kanban._card_log_writer(context)
    assert write is not None

    write("kanban goal loop: turn 1/3 verdict=continue reason=r")
    write("kanban goal loop: turn 2/3 verdict=done reason=d")

    expected = kb.worker_log_path(context["task_id"], board=context["board"])
    assert expected.exists(), "the card log must exist after a write"
    text = expected.read_text(encoding="utf-8")
    assert "verdict=continue" in text and "verdict=done" in text
    # Append-only: a second write never truncates the first.
    assert text.count("kanban goal loop:") == 2


def test_card_log_writer_redacts_secrets(tmp_path, monkeypatch):
    """A judge reason quoting a secret must not write the secret to disk."""
    from hermes_cli import kanban_db as kb

    monkeypatch.setenv("HERMES_KANBAN_HOME", str(tmp_path))
    monkeypatch.delenv("HERMES_KANBAN_DB", raising=False)
    context = _context(tmp_path, task_id="t_redact")
    write = session_kanban._card_log_writer(context)

    secret = "sk-ant-api03-" + "A" * 95
    write(f"kanban goal loop: verdict=continue reason=key {secret}")

    expected = kb.worker_log_path(context["task_id"], board=context["board"])
    text = expected.read_text(encoding="utf-8")
    assert secret not in text, "the secret must not reach the card log"
    assert "verdict=continue" in text


def test_card_log_writer_never_raises_on_an_unwritable_log(tmp_path, monkeypatch):
    """A log that cannot be written must not take down the goal loop."""
    from hermes_cli import kanban_db as kb

    monkeypatch.setenv("HERMES_KANBAN_HOME", str(tmp_path))
    monkeypatch.delenv("HERMES_KANBAN_DB", raising=False)
    context = _context(tmp_path, task_id="t_broken")
    write = session_kanban._card_log_writer(context)
    assert write is not None

    def _boom(*_a, **_k):
        raise OSError("disk full")

    monkeypatch.setattr("pathlib.Path.mkdir", _boom)
    write("kanban goal loop: verdict=continue")  # must not raise


def test_goal_loop_receives_a_log_callback(tmp_path, monkeypatch):
    """The goal loop is called WITH a log callback (the root-cause fix).

    ``_run_task_turns`` is called directly: ``run_worker_turns`` first imports
    ``gateway.session_managed_worker`` → ``agent.managed_worker`` → ``hermes_bootstrap``,
    which reads the payload manifest under the real Hermes home (a checkout that lives
    inside ``~/.hermes`` trips the suite's own real-home IO guard). That import is
    unrelated to this behaviour, so the test drives the goal-loop wiring directly.
    """
    from hermes_cli import kanban_db as kb

    monkeypatch.setenv("HERMES_KANBAN_HOME", str(tmp_path))
    monkeypatch.delenv("HERMES_KANBAN_DB", raising=False)
    monkeypatch.setattr("agent.skill_commands.build_preloaded_skills_prompt", lambda *a, **k: ("", [], []))
    context = _context(tmp_path, task_id="t_wired")
    seen = {}

    def _fake_loop(**kwargs):
        seen.update(kwargs)
        return {"outcome": "completed_by_worker", "turns_used": 1, "reason": ""}

    monkeypatch.setattr("hermes_cli.goals.run_kanban_goal_loop", _fake_loop)
    monkeypatch.setattr("hermes_cli.goals.DEFAULT_MAX_TURNS", 20)
    # The status/block helpers touch the board; the loop never calls them here.
    monkeypatch.setattr("hermes_cli.kanban_db_connect.connect_closing", lambda *a, **k: _NullConn())
    monkeypatch.setattr("hermes_cli.kanban_db.goal_run_status", lambda *a, **k: "running")

    agent = _Agent([{"completed": True, "final_response": "done"}])
    frame = {"text": "work", "policy": {"kanban_json": json.dumps(context)}}
    session_kanban._run_task_turns(agent, frame, [], context)

    assert "log" in seen, "the goal loop must receive a log callback"
    assert callable(seen["log"])
    # And it writes to the card log.
    seen["log"]("kanban goal loop: turn 1/3 verdict=continue reason=r")
    expected = kb.worker_log_path(context["task_id"], board=context["board"])
    assert "verdict=continue" in expected.read_text(encoding="utf-8")


def test_judge_verdict_lines_reach_the_card_log(tmp_path, monkeypatch):
    """End-to-end: with the REAL goal loop, the per-turn judge verdict lines land
    in the card log.

    This is the acceptance line the pilot card checks for (``hermes kanban log``
    must show ``kanban goal loop: turn N/M verdict=...``). The judge is stubbed so
    no model is called; only the loop's own logging path is under test.
    """
    from hermes_cli import kanban_db as kb
    from hermes_cli.goals import kanban_loop

    monkeypatch.setenv("HERMES_KANBAN_HOME", str(tmp_path))
    monkeypatch.delenv("HERMES_KANBAN_DB", raising=False)
    monkeypatch.setattr("agent.skill_commands.build_preloaded_skills_prompt", lambda *a, **k: ("", [], []))
    context = _context(tmp_path, task_id="t_verdict")

    # The card is still running, so the loop reaches the judge instead of exiting
    # on the terminal-status check.
    monkeypatch.setattr("hermes_cli.kanban_db_connect.connect_closing", lambda *a, **k: _NullConn())
    monkeypatch.setattr("hermes_cli.kanban_db.goal_run_status", lambda *a, **k: "running")
    monkeypatch.setattr("hermes_cli.kanban_db.block_task", lambda *a, **k: None)
    # The judge says "not done" once, then "done": two judged turns, two verdict lines.
    verdicts = iter([("continue", "not yet", False, None, False), ("done", "finished", False, None, False)])
    monkeypatch.setattr(kanban_loop, "judge_goal", lambda *a, **k: next(verdicts))

    agent = _Agent([{"completed": True, "final_response": "first answer"},
                    {"completed": True, "final_response": "second answer"}])
    frame = {"text": "work", "policy": {"kanban_json": json.dumps(context)}}
    session_kanban._run_task_turns(agent, frame, [], context)

    expected = kb.worker_log_path(context["task_id"], board=context["board"])
    text = expected.read_text(encoding="utf-8")
    assert "kanban goal loop: turn 1/3 verdict=continue reason=not yet" in text
    assert "kanban goal loop: turn 2/3 verdict=done reason=finished" in text


class _NullConn:
    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        return False
