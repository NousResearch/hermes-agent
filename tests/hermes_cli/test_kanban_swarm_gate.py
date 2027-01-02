"""A swarm's final write-up waits for a recorded pass; a failed check goes back to the worker at fault."""

from __future__ import annotations

from pathlib import Path

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_dispatch as kbd
from hermes_cli import kanban_swarm_gate as swarm_gate
from hermes_cli import profiles
from hermes_cli.kanban_swarm import SwarmWorkerSpec, create_swarm, swarm_root_of

PASS = {"gate": "pass"}


@pytest.fixture
def conn(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    kb.init_db()
    with kbc.connect_closing() as c:
        yield c


def _swarm(conn, **options):
    return create_swarm(
        conn, goal="ship it", workers=[SwarmWorkerSpec("a", "w1", "w1"), SwarmWorkerSpec("b", "w2", "w2")],
        verifier_assignee="checker", synthesizer_assignee="writer", created_by="owner", **options)


def _finish(conn, task_id, metadata=None):
    task = kb.claim_task(conn, task_id)
    assert task is not None
    return kb.complete_task(conn, task_id, summary="done", metadata=metadata, expected_run_id=task.current_run_id)


def _fail(task_id, finding="no numbers"):
    return {"gate": "fail", "findings": [{"task_id": task_id, "finding": finding}]}


def _statuses(conn, *ids):
    return [kb.get_task(conn, i).status for i in ids]


def _to_check(conn, **options):
    s = _swarm(conn, **options)
    for worker in s.worker_ids:
        assert _finish(conn, worker)
    return s


def test_only_a_recorded_pass_releases_the_write_up(conn):
    s = _to_check(conn)
    with pytest.raises(ValueError, match="needs a verdict"):
        _finish(conn, s.verifier_id)
    assert _statuses(conn, s.verifier_id, s.synthesizer_id) == ["running", "todo"]
    # Clean-up of old events must not turn the check back into an ordinary card.
    conn.execute("UPDATE task_events SET created_at = 1")
    conn.execute("UPDATE tasks SET status = 'done' WHERE id = ?", (s.verifier_id,))
    assert kb.gc_events(conn, older_than_seconds=1) > 0
    conn.execute("UPDATE tasks SET status = 'running' WHERE id = ?", (s.verifier_id,))
    run = kb.get_task(conn, s.verifier_id).current_run_id
    with pytest.raises(ValueError, match="needs a verdict"):
        kb.complete_task(conn, s.verifier_id, summary="looks fine", expected_run_id=run)
    assert kb.complete_task(conn, s.verifier_id, summary="checked", metadata=PASS, expected_run_id=run)
    assert _statuses(conn, s.verifier_id, s.synthesizer_id) == ["done", "ready"]


def test_failed_check_is_dispatched_to_the_named_worker_then_stops_at_the_limit(conn, monkeypatch):
    s = _to_check(conn, repair_rounds=1)
    good, bad = s.worker_ids
    # An hour-long hold after success, or one for an open pull request, must not park the repair.
    conn.execute("DELETE FROM task_events WHERE task_id = ? AND kind = 'promoted'", (bad,))
    assert _finish(conn, s.verifier_id, _fail(bad, "https://github.com/o/r/pull/7 has no numbers"))
    assert _statuses(conn, good, bad, s.verifier_id, s.synthesizer_id) == ["done", "ready", "todo", "todo"]
    assert "has no numbers" in kb.build_worker_context(conn, bad)

    spawned = []
    monkeypatch.setattr(profiles, "profile_exists", lambda name: True)
    kbd.dispatch_once(conn, spawn_fn=lambda task, *a, **k: spawned.append(task.id))
    assert spawned == [bad]
    assert kb.complete_task(conn, bad, summary="numbers added", expected_run_id=kb.get_task(conn, bad).current_run_id)

    assert _finish(conn, s.verifier_id, _fail(bad, "numbers are wrong"))
    assert _statuses(conn, good, bad, s.verifier_id, s.synthesizer_id) == ["done", "done", "blocked", "todo"]
    assert "numbers are wrong" in kb.list_comments(conn, s.root_id)[-1].body


def test_a_repair_leaves_follow_up_cards_alone(conn):
    s = _to_check(conn)
    bad = s.worker_ids[1]
    sent, busy = (kb.create_task(conn, title=t, assignee="a", parents=[bad]) for t in ("notify", "prepare"))
    assert _finish(conn, sent)
    run = kb.claim_task(conn, busy).current_run_id

    assert _finish(conn, s.verifier_id, _fail(bad))
    assert _statuses(conn, bad, sent, busy, s.synthesizer_id) == ["ready", "done", "running", "todo"]
    assert kb.get_task(conn, busy).current_run_id == run
    # The running one may finish while its parent is being repaired.
    assert kb.complete_task(conn, busy, summary="prepared", expected_run_id=run)
    assert _finish(conn, bad)
    kb.recompute_ready(conn)
    assert _statuses(conn, bad, sent, busy, s.verifier_id) == ["done", "done", "done", "ready"]


@pytest.mark.parametrize("verdict", [None, {"gate": "fail"}])
def test_a_check_closed_by_an_older_hermes_stops_once_and_can_go_on(conn, monkeypatch, verdict):
    s = _to_check(conn)
    with monkeypatch.context() as older:  # it completes the card without asking, then readies the writer
        older.setattr(swarm_gate, "settle_verdict", lambda *a, **k: False)
        assert _finish(conn, s.verifier_id, verdict)
    conn.execute("UPDATE tasks SET status = 'ready' WHERE id = ?", (s.synthesizer_id,))

    assert kb.claim_task(conn, s.synthesizer_id) is None
    for _ in range(3):
        kb.recompute_ready(conn)
    assert _statuses(conn, s.verifier_id, s.synthesizer_id) == ["blocked", "todo"]
    stops = [c.body for c in kb.list_comments(conn, s.root_id) if "Swarm stopped" in c.body]
    assert len(stops) == 1 and "without a recorded pass" in stops[0] and s.verifier_id in stops[0]

    assert kb.unblock_task(conn, s.verifier_id)
    assert _finish(conn, s.verifier_id, PASS)
    assert _statuses(conn, s.verifier_id, s.synthesizer_id) == ["done", "ready"]
    assert kb.claim_task(conn, s.synthesizer_id)


def test_a_verdict_needs_the_live_run_and_names_real_workers(conn, monkeypatch):
    s = _to_check(conn, repair_rounds=0)
    run = kb.claim_task(conn, s.verifier_id).current_run_id
    with pytest.raises(ValueError, match=s.worker_ids[0]):
        kb.complete_task(conn, s.verifier_id, summary="no", metadata=_fail("t_nope"), expected_run_id=run)
    monkeypatch.setattr(kb, "_claim_is_live", lambda row: row["status"] == "running")
    with pytest.raises(kb.LiveClaimError):
        kb.complete_task(conn, s.verifier_id, summary="no", metadata=_fail(s.worker_ids[0]))
    assert _statuses(conn, *s.worker_ids, s.verifier_id) == ["done", "done", "running"]
    # No repair rounds allowed: the first failure stops the swarm.
    assert kb.complete_task(conn, s.verifier_id, summary="no", metadata=_fail(s.worker_ids[0]), expected_run_id=run)
    assert _statuses(conn, *s.worker_ids, s.verifier_id) == ["done", "done", "blocked"]


def test_a_swarm_from_before_the_check_still_finishes(conn):
    s = _swarm(conn)
    conn.execute("DELETE FROM task_events WHERE kind = 'swarm_gate_contract'")
    for card in (*s.worker_ids, s.verifier_id, s.synthesizer_id):
        assert _finish(conn, card)
        kb.recompute_ready(conn)
    assert _statuses(conn, s.synthesizer_id) == ["done"]


def test_every_card_of_a_swarm_reads_the_shared_posts(conn):
    s = _swarm(conn)
    kb.add_comment(conn, s.root_id, "a", "the API moved to v2")
    for card in (*s.worker_ids, s.verifier_id, s.synthesizer_id):
        assert swarm_root_of(conn, card) == s.root_id
        assert "the API moved to v2" in kb.build_worker_context(conn, card)
    kb.add_comment(conn, s.root_id, "default", "use the staging key", origin="user")
    context = kb.build_worker_context(conn, s.verifier_id)
    assert "comment from the user, signed `default`" in context  # never as another worker's words
    assert "comment from worker `a`" in context
    follow_up = kb.create_task(conn, title="outside the swarm", parents=[s.synthesizer_id])
    assert swarm_root_of(conn, follow_up) is None


def test_every_stop_stays_blocked_and_both_ways_out_work(conn):
    s = _to_check(conn, repair_rounds=0)
    bad = s.worker_ids[0]
    assert _finish(conn, s.verifier_id, _fail(bad))
    assert kb.unblock_task(conn, s.verifier_id)
    assert _finish(conn, s.verifier_id, _fail(bad))  # the same cause again: an ordinary card goes to triage
    for _ in range(2):
        kb.recompute_ready(conn)
        assert _statuses(conn, s.verifier_id, s.synthesizer_id) == ["blocked", "todo"]
    assert not kb.unblock_task(conn, s.verifier_id)  # repeated: only a person may move it on
    assert kb.unblock_task(conn, s.verifier_id, allow_loop_parked=True)
    assert _finish(conn, s.verifier_id, _fail(bad))
    assert kb.complete_task(conn, s.verifier_id, summary="good enough", metadata=PASS)
    assert _statuses(conn, s.verifier_id, s.synthesizer_id) == ["done", "ready"]


def test_an_edit_neither_removes_nor_creates_a_pass(conn, monkeypatch):
    s = _to_check(conn)
    assert _finish(conn, s.verifier_id, PASS)
    assert kb.edit_task(conn, s.verifier_id, result="corrected", metadata={"ticket": 42, "gate": "fail"})
    assert kb.latest_run(conn, s.verifier_id).metadata == {"ticket": 42, "gate": "pass"}
    assert kb.claim_task(conn, s.synthesizer_id)

    other = _to_check(conn)
    with monkeypatch.context() as older:
        older.setattr(swarm_gate, "settle_verdict", lambda *a, **k: False)
        assert _finish(conn, other.verifier_id)
    conn.execute("UPDATE tasks SET status = 'done' WHERE id = ?", (other.verifier_id,))
    assert kb.edit_task(conn, other.verifier_id, result="fine", metadata=PASS)
    assert kb.claim_task(conn, other.synthesizer_id) is None
