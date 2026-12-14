"""Board-enforced swarm gates: verdict contract, repair routing, verifier groups
and the quiet-swarm check on dispatch ticks."""

from __future__ import annotations

from pathlib import Path

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_dispatch as kbd
from hermes_cli.kanban_swarm import SwarmWorkerSpec, create_swarm

PASS = {"gate": "pass"}


@pytest.fixture
def conn(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    kb.init_db()
    with kbc.connect() as c:
        yield c


def _swarm(conn, *specs, repair_rounds=2):
    return create_swarm(
        conn, goal="ship it", workers=[SwarmWorkerSpec(p, t, t, review_group=g) for p, t, g in specs],
        verifier_assignee="checker", synthesizer_assignee="writer", created_by="owner",
        repair_rounds=repair_rounds,
    )


def _finish(conn, task_id):
    assert kb.claim_task(conn, task_id) is not None
    assert kb.complete_task(conn, task_id, summary=f"{task_id} evidence",
                            expected_run_id=kb.get_task(conn, task_id).current_run_id)


def _verdict(conn, task_id, metadata):
    return kb.complete_task(conn, task_id, summary="review", metadata=metadata,
                            expected_run_id=kb.get_task(conn, task_id).current_run_id)


def _status(conn, task_id):
    return kb.get_task(conn, task_id).status


def test_only_a_current_pass_releases_synthesis_and_plain_cards_are_unchanged(conn):
    plain = kb.create_task(conn, title="ordinary", assignee="x")
    assert kb.complete_task(conn, plain, summary="no verdict needed")

    s = _swarm(conn, ("a", "w1", None), ("b", "w2", None))
    for w in s.worker_ids:
        _finish(conn, w)
    assert kb.claim_task(conn, s.verifier_id) is not None

    with pytest.raises(kb.SwarmGateError, match="gate"):
        _verdict(conn, s.verifier_id, None)
    assert (_status(conn, s.verifier_id), _status(conn, s.synthesizer_id)) == ("running", "todo")

    # A worker re-completes while the review runs: that pass reviewed stale evidence.
    with kb.write_txn(conn):
        conn.execute("UPDATE tasks SET status='ready' WHERE id=?", (s.worker_ids[0],))
    _finish(conn, s.worker_ids[0])
    with pytest.raises(kb.SwarmGateError, match="requeued"):
        _verdict(conn, s.verifier_id, PASS)
    assert (_status(conn, s.verifier_id), _status(conn, s.synthesizer_id)) == ("ready", "todo")

    assert kb.claim_task(conn, s.verifier_id) is not None
    assert _verdict(conn, s.verifier_id, PASS)
    assert _status(conn, s.synthesizer_id) == "ready"
    reviewed = kb.latest_run(conn, s.verifier_id).metadata["reviewed_runs"]
    assert set(reviewed) == set(s.worker_ids) and all(reviewed.values())


def test_failing_verdict_repairs_only_its_owner_then_escalates_to_review(conn):
    s = _swarm(conn, ("a", "w1", None), ("b", "w2", None), ("c", "w3", None), repair_rounds=1)
    for w in s.worker_ids:
        _finish(conn, w)
    bad = s.worker_ids[1]
    fail = {"gate": "fail", "findings": [{"task_id": bad, "finding": "no benchmark numbers"}]}

    assert kb.claim_task(conn, s.verifier_id) is not None
    with pytest.raises(kb.SwarmGateError, match="findings"):
        _verdict(conn, s.verifier_id, {"gate": "fail", "findings": [{"task_id": "t_nope", "finding": "x"}]})
    with pytest.raises(kb.SwarmRepairRouted) as routed:
        _verdict(conn, s.verifier_id, fail)
    assert list(routed.value.routed) == [bad] and not routed.value.escalated
    assert [_status(conn, w) for w in s.worker_ids] == ["done", "ready", "done"]
    assert "no benchmark numbers" in kb.list_comments(conn, bad)[-1].body
    assert (_status(conn, s.verifier_id), _status(conn, s.synthesizer_id)) == ("todo", "todo")

    _finish(conn, bad)
    kb.recompute_ready(conn)
    assert kb.claim_task(conn, s.verifier_id) is not None
    with pytest.raises(kb.SwarmRepairRouted) as again:
        _verdict(conn, s.verifier_id, fail)
    assert again.value.escalated
    verifier = kb.get_task(conn, s.verifier_id)
    assert (verifier.status, verifier.assignee) == ("review", "owner")
    assert [_status(conn, w) for w in s.worker_ids] == ["done", "done", "done"]
    assert _status(conn, s.synthesizer_id) == "todo"


def test_groups_review_independently_and_synthesis_needs_every_group(conn):
    s = _swarm(conn, ("a", "fast", "g1"), ("b", "slow", "g2"))
    v1, v2 = s.verifier_ids
    assert set(kb.parent_ids(conn, s.synthesizer_id)) == {v1, v2}

    _finish(conn, s.worker_ids[0])
    kb.recompute_ready(conn)
    assert (_status(conn, v1), _status(conn, v2)) == ("ready", "todo")  # review starts early
    assert kb.claim_task(conn, v1) is not None
    assert _verdict(conn, v1, PASS)
    assert _status(conn, s.synthesizer_id) == "todo"  # g2 still missing

    _finish(conn, s.worker_ids[1])
    kb.recompute_ready(conn)
    assert kb.claim_task(conn, v2) is not None
    assert kb.block_task(conn, v2, reason="evidence insufficient", kind="needs_input")
    assert _status(conn, s.synthesizer_id) == "todo"  # a failed group holds synthesis too

    with pytest.raises(ValueError, match="every worker names a review group"):
        _swarm(conn, ("a", "x", "g1"), ("b", "y", None))


def test_quiet_swarm_alerts_once_without_spawning_and_approval_pause_stays_quiet(conn):
    spawns: list[str] = []

    def fake_spawn(task, workspace, board=None):
        spawns.append(task.id)

    s = _swarm(conn, ("a", "w1", None))
    _finish(conn, s.worker_ids[0])
    kb.recompute_ready(conn)
    assert kb.claim_task(conn, s.verifier_id) is not None
    assert kb.block_task(conn, s.verifier_id, reason="missing evidence: no logs", kind="needs_input")

    first = kbd.dispatch_once(conn, spawn_fn=fake_spawn)
    second = kbd.dispatch_once(conn, spawn_fn=fake_spawn)
    assert spawns == [] and second.stalled_swarms == []
    [alert] = first.stalled_swarms
    assert alert["root"] == s.root_id and alert["owner"] == "owner"
    [edge] = alert["blocking"]
    assert (edge["task"], edge["owner"], edge["reason"]) == (s.verifier_id, "checker", "missing evidence: no logs")
    assert [e.kind for e in kb.list_events(conn, s.root_id)].count("swarm_stalled") == 1

    paused = _swarm(conn, ("a", "w9", None))
    _finish(conn, paused.worker_ids[0])
    kb.recompute_ready(conn)
    assert kb.claim_task(conn, paused.verifier_id) is not None
    ok = kb.request_review(conn, paused.verifier_id, summary="needs a human look", reviewer="owner",
                           expected_run_id=kb.get_task(conn, paused.verifier_id).current_run_id)
    assert ok
    res = kbd.dispatch_once(conn, spawn_fn=fake_spawn)
    assert [a["root"] for a in res.stalled_swarms] == []
