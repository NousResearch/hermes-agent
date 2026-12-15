"""A dead gateway's interruption must not sticky-trip every card in one tick.

Regression for the 2026-12-15 12:32 vectra-wargame board crash wave: ``systemd-oomd``
SIGKILLed the gateway (pid 2407467, 13.6G cgroup, ``Failed with result 'oom-kill'``) at
12:32:14, killing every worker scope under it. Five managed kanban attempts settled
``terminal``/``interrupted`` in its wake. On the next dispatcher tick
``_account_crashes`` saw five identical error fingerprints (``pid N not alive [owner
admission settled interrupted]`` — identical because ``_error_fingerprint`` strips the
pid and the error is only the owner's clause), called it ``is_systemic`` and tripped
each card with ``failure_limit=1`` + sticky — five cards ``gave_up`` in one tick for a
fault none of them caused, including a card with an active WIP worktree.

The exemption is PER CARD: the owner settled the admission ``terminal``/``interrupted``
and its process is gone, so the host stopped the attempt and the identical fingerprints
describe the host's death, not a shared task fault. Each crash still charges its own
card's ``consecutive_failures`` (the A3 contract in ``test_kanban_managed_worker_loss``),
so the normal failure limit still bounds a repeatedly failing card — nothing here can
retry unbounded.

Shapes that keep tripping systemically:

* a wave under a LIVE gateway (the owner's own disposition — an unattended-loss
  settle, a cooperative stop, a restart drain);
* ``failed`` admissions (the attempt's own result, not an interruption);
* identical errors with no owner evidence (a genuine shared fault);
* any card's own failure limit, wave or not.
"""

from __future__ import annotations

import json
import os

import pytest

from hermes_cli import kanban_db_dispatch as kbd
from hermes_cli import kanban_owner_recovery as kor
from tests.fixtures.storage_seed import seed_admission, seed_session
from tests.hermes_cli import test_kanban_owner_receipt_reclaim as base


@pytest.fixture
def board(tmp_path, monkeypatch):
    """The same scratch board + admission ledger the owner-receipt suite seeds."""
    monkeypatch.setenv("HERMES_KANBAN_CRASH_GRACE_SECONDS", "0")
    scratch = base._Board(tmp_path)
    yield scratch
    scratch.close()


def _dead(board, tid, *, owner_pid=None, admission=("terminal", "interrupted"), **kw):
    """One dead attempt with its OWN session (a session FIFOs one admission at a time,
    so the wave's cards each need their own or their admissions never settle)."""
    sid = f"sess-{tid}"
    seed_session(board.store, sid, "cli")
    run = board.dead_attempt(tid, owner_pid=owner_pid, admission=None, **kw)
    if admission:
        # Re-point the seeded receipt at this card's session before seeding its admission.
        board.conn.execute(
            "UPDATE task_events SET payload = json_set(payload, '$.session_id', ?) "
            "WHERE task_id = ? AND kind = 'owner_admitted'", (sid, tid))
        request_id = json.loads(board.conn.execute(
            "SELECT payload FROM task_events WHERE task_id = ? AND kind = 'owner_admitted'",
            (tid,)).fetchone()[0])["request_id"]
        seed_admission(board.store, sid, request_id, *admission)
        board.conn.commit()
    return run


def _wave(board, count=5, **kw):
    """``count`` dead attempts under one (dead by default) owner."""
    return [f"t_wave{i}" for i in range(count) for _ in [_dead(board, f"t_wave{i}", **kw)]]


def _kinds(board, tid):
    return [r[0] for r in board.conn.execute(
        "SELECT kind FROM task_events WHERE task_id = ? ORDER BY id", (tid,))]


def _run_meta(board, tid):
    run = board.conn.execute(
        "SELECT outcome, metadata FROM task_runs WHERE task_id = ? ORDER BY id DESC LIMIT 1",
        (tid,)).fetchone()
    return run["outcome"], json.loads(run["metadata"] or "{}")


def _gave_up(board, tid):
    row = board.conn.execute(
        "SELECT payload FROM task_events WHERE task_id = ? AND kind = 'gave_up'", (tid,)).fetchone()
    return json.loads(row[0]) if row else None


def test_a_dead_gateways_interruption_wave_is_not_sticky_tripped(board):
    tids = _wave(board)
    assert kbd.detect_crashed_workers(board.conn) == tids
    for tid in tids:
        row = board.state(tid)
        assert row["status"] == "ready", tid            # retryable, not blocked
        assert row["consecutive_failures"] == 1, tid     # A3: still charged
        assert "gave_up" not in _kinds(board, tid)
        assert "owner admission settled interrupted" in row["last_failure_error"]
        outcome, meta = _run_meta(board, tid)
        assert outcome == "crashed"
        assert meta.get("attempt_note") == "owner admission settled interrupted"
        assert meta.get("owner_interrupted") is True
        assert meta.get("dead_owner_pid") is not None


def test_a_single_dead_gateway_interruption_also_skips_only_the_systemic_trip(board):
    """The exemption is per card; with one card the systemic trip would not fire anyway,
    so the observable contract is the durable evidence on the crashed run."""
    tid = "t_solo"
    _dead(board, tid)
    assert kbd.detect_crashed_workers(board.conn) == [tid]
    row = board.state(tid)
    assert row["status"] == "ready"
    assert row["consecutive_failures"] == 1
    _, meta = _run_meta(board, tid)
    assert meta.get("owner_interrupted") is True


def test_a_wave_at_the_cards_own_limit_still_blocks_without_sticky(board):
    """The wave skips the SYSTEMIC trip, not the card's own failure-limit trip."""
    tids = _wave(board, count=3)
    for tid in tids:
        board.conn.execute(
            "UPDATE tasks SET consecutive_failures = ? WHERE id = ?",
            (kbd.DEFAULT_FAILURE_LIMIT - 1, tid))
    board.conn.commit()
    assert kbd.detect_crashed_workers(board.conn) == tids
    for tid in tids:
        row = board.state(tid)
        assert row["status"] == "blocked"
        assert row["consecutive_failures"] == kbd.DEFAULT_FAILURE_LIMIT
        payload = _gave_up(board, tid)
        assert payload is not None
        assert payload["limit_source"] == "dispatcher"
        assert payload["effective_limit"] == kbd.DEFAULT_FAILURE_LIMIT
        assert "sticky" not in payload
        assert payload.get("dead_gateway_interruption") is True


def test_a_wave_under_a_live_gateway_still_trips_systemically(board):
    """A surviving owner's settled ``interrupted`` is its disposition, not a host death."""
    tids = _wave(board, owner_pid=os.getpid())
    assert kor.dead_owner_pid(board.conn, tids[0]) is None
    assert kbd.detect_crashed_workers(board.conn) == tids
    for tid in tids:
        assert board.state(tid)["consecutive_failures"] == 1
        assert "gave_up" in _kinds(board, tid)
        _, meta = _run_meta(board, tid)
        assert meta.get("owner_interrupted") is True
        assert "dead_owner_pid" not in meta


def test_a_wave_spread_across_two_dead_owners_still_exempts_both(board):
    """Two gateways dying in one tick is still infrastructure, per card: no shared
    single-owner requirement, so a real host-wide OOM cannot trip either group."""
    tids = _wave(board, count=4)
    _dead(board, "t_other_owner", owner_pid=3_990_001)
    tids = tids + ["t_other_owner"]
    assert kbd.detect_crashed_workers(board.conn) == tids
    for tid in tids:
        assert "gave_up" not in _kinds(board, tid)
        assert board.state(tid)["consecutive_failures"] == 1


def test_a_failed_admission_keeps_its_systemic_trip(board):
    """A settled ``failed`` admission is the attempt's own result, not an interruption,
    so a group of identical such crashes still trips systemically. They carry a different
    attempt note than the wave cards, so the group is seeded from ``failed`` cards only."""
    tids = [f"t_failed{i}" for i in range(3)]
    for tid in tids:
        _dead(board, tid, admission=("terminal", "failed"))
    assert kbd.detect_crashed_workers(board.conn) == tids
    for tid in tids:
        payload = _gave_up(board, tid)
        assert payload is not None and payload.get("sticky") is True
        _, meta = _run_meta(board, tid)
        assert meta.get("owner_interrupted") is not True
        assert "dead_owner_pid" not in meta


def test_identical_crashes_without_owner_evidence_still_trip_systemically(board):
    """The guard does not weaken the breaker: no owner record means a real shared fault."""
    tids = ["t_plain0", "t_plain1", "t_plain2"]
    for tid in tids:
        board.dead_attempt(tid, admission=None)
        board.conn.execute(
            "DELETE FROM task_events WHERE task_id = ? AND kind = 'owner_admitted'", (tid,))
    board.conn.commit()
    assert kbd.detect_crashed_workers(board.conn) == tids
    for tid in tids:
        assert "gave_up" in _kinds(board, tid)


def test_a_wave_with_a_live_worker_leaves_it_running_and_exempts_the_rest(board):
    """A live pid is never swept, and does not poison the wave for the dead cards."""
    tids = _wave(board, count=3)
    _dead(board, "t_live", worker_pid=os.getpid(),
          worker_fingerprint=kbd._process_fingerprint(os.getpid()))
    assert kbd.detect_crashed_workers(board.conn) == tids
    for tid in tids:
        assert board.state(tid)["consecutive_failures"] == 1
        assert "gave_up" not in _kinds(board, tid)
    assert board.state("t_live")["status"] == "running"


def test_two_cards_under_one_dead_owner_still_exempt_both(board):
    """Below the systemic threshold nothing trips anyway; the wave evidence is recorded."""
    tids = _wave(board, count=2)
    assert kbd.detect_crashed_workers(board.conn) == tids
    for tid in tids:
        assert board.state(tid)["consecutive_failures"] == 1
        assert "gave_up" not in _kinds(board, tid)
