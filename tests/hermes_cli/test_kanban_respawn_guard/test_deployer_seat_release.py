"""The deployer seat's work item IS the open PR (t_9dbdf1af).

Ship-chain starvation, measured twice on the hermes-agent board (t_5f1679d2
rounds 3-4, t_624b33f2): after the decider's ``VERDICT: go`` hand-off the card
is ``ready`` with ``assignee = ops`` and a fresh PR-quoting verdict comment.
The ``active_pr`` guard — a duplicate-work signal for the IMPLEMENTER seat —
refused to dispatch the very seat whose entire job is to merge that open PR,
holding the card for hours with CI green and verdict go.

These tests pin the release rule: while the card sits in the deployer seat
(the latest ``deployer_handoff`` event names the current assignee and no later
seat-exit transition has moved the card on), neither ``recent_success`` (the
reviewer's completed run is not recent proof FOR THE DEPLOYER) nor
``active_pr`` may guard it. Everything else keeps precedence: quota /
infrastructure cooldowns still hold a seat card (the spawn would die anyway),
and the attach backoff still dampens a deployer that cannot reach its owner.
The regression arm asserts the guard still fires for the classes it
legitimately gates: an implementer card with a live PR and no hand-off.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_dispatch as kbd
from hermes_cli import reviewer_roles as rr

PR_URL = "https://github.com/elight/hermes-agent/pull/278"

SEAT_YAML = """\
kanban:
  reviewer_roles:
    version: 2
    roles:
      decider:
        profile: principal-engineer
        prompt_file: docs/pipeline-prompts/decider.md
      deployer:
        profile: ops
        prompt_file: docs/pipeline-prompts/deployer.md
"""


@pytest.fixture
def kanban_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    kb.init_db()
    return home


@pytest.fixture
def conn(tmp_path):
    c = kbc.connect(tmp_path / "kanban.db")
    yield c
    c.close()


@pytest.fixture
def seat(tmp_path, monkeypatch):
    """Activate the seat table (decider=principal-engineer, deployer=ops)."""
    path = tmp_path / "base-config.yaml"
    path.write_text(SEAT_YAML, encoding="utf-8")
    monkeypatch.setattr(rr, "base_home_config_path", lambda: path)
    yield path


def _backdate_completed_runs(conn, tid: str, seconds: int) -> None:
    """Move every completed run outside the 1 h ``recent_success`` window.

    This isolates ``active_pr`` (24 h PR-comment window) from ``recent_success``
    exactly as the field sequence did: the starved ticks at t_5f1679d2 were all
    booked ``active_pr``, an hour+ after the reviewer's completed run.
    """
    with kb.write_txn(conn):
        conn.execute(
            "UPDATE task_runs SET ended_at = ended_at - ?, started_at = started_at - ? "
            "WHERE task_id = ? AND outcome = 'completed'",
            (seconds, seconds, tid),
        )


def _hand_off(conn, *, title="Ship the thing") -> str:
    """Full real lifecycle: builder -> review -> decider VERDICT: go with the
    PR URL. Leaves the card ``ready``, ``assignee = ops``, PR-quoting verdict
    comment + ``deployer_handoff`` event both fresh."""
    tid = kb.create_task(conn, title=title, assignee="builder")
    kb.add_comment(conn, tid, "builder", "deliverable: none")
    kb.claim_task(conn, tid, claimer="builder:1")
    task = kb.get_task(conn, tid)
    assert kb.request_review(
        conn, tid, summary="implemented + verified", reviewer="principal-engineer",
        expected_run_id=task.current_run_id,
    ) is True
    claimed = kb.claim_review_task(conn, tid, claimer="principal-engineer:1", ttl_seconds=300)
    assert claimed is not None
    assert kb.complete_task(
        conn, tid,
        summary=f"[principal-engineer] VERDICT: go\nShip {PR_URL}; green at head.",
        expected_run_id=claimed.current_run_id,
    ) is True
    task = kb.get_task(conn, tid)
    assert task.status == "ready" and task.assignee == "ops"  # fixture self-check
    return tid


def _crash_runs_without_admission(conn, tid: str, n: int = 2) -> None:
    now = int(time.time())
    for _ in range(n):
        # Same-second stamps: the two-row lookup orders (ended_at DESC, id
        # DESC), so these land as the latest two runs over any same-second
        # hand-off runs, exactly as back-to-back attach-fail retries would.
        conn.execute(
            "INSERT INTO task_runs (task_id, profile, status, outcome, started_at, ended_at) "
            "VALUES (?, 'ops', 'crashed', 'crashed', ?, ?)",
            (tid, now, now),
        )
    conn.commit()


# ---------------------------------------------------------------------------
# The defect: a deployer-seat card with the reviewed PR open must NOT be held
# ---------------------------------------------------------------------------

def test_seat_card_is_not_guarded_fresh(conn, seat) -> None:
    """Right after the hand-off the guard answers None even though BOTH hold
    signals are fresh: the reviewer's completed run (``recent_success`` window)
    and the PR-quoting verdict comment (``active_pr`` window)."""
    tid = _hand_off(conn)
    assert kbd.check_respawn_guard(conn, tid, lane="ready") is None


def test_active_pr_specifically_lifted_for_the_seat(conn, seat) -> None:
    """The measured starvation shape: the reviewer's completed run has aged out
    of the success window but the PR comment is inside its 24 h window. Without
    the fix the guard books ``active_pr`` — the t_5f1679d2 hold, replayed."""
    tid = _hand_off(conn)
    _backdate_completed_runs(conn, tid, 7200)  # 2 h: past recent_success, inside PR window
    assert kbd.check_respawn_guard(conn, tid, lane="ready") is None


def test_dispatch_once_spawns_the_deployer_seat_with_open_pr(kanban_home, seat, monkeypatch) -> None:
    """Integration leg: one dispatcher tick after a real VERDICT: go hand-off
    SPAWNS the ops deployer run — no ``respawn_guarded`` tick at all."""
    import hermes_cli.profiles as profmod

    monkeypatch.setattr(profmod, "profile_exists", lambda name: True)
    monkeypatch.setattr(kbd, "_default_spawn", lambda task, workspace, board=None: 999001)
    with kbc.connect() as conn:
        tid = _hand_off(conn)
        res = kbd.dispatch_once(conn, dry_run=False)
        assert (tid, "ops", 999001) in res.spawned or tid in [s[0] for s in res.spawned]
        assert dict(res.respawn_guarded).get(tid) is None
        assert conn.execute(
            "SELECT COUNT(*) AS n FROM task_events WHERE task_id = ? AND kind = 'respawn_guarded'",
            (tid,)).fetchone()["n"] == 0
        assert kb.get_task(conn, tid).status == "running"


# ---------------------------------------------------------------------------
# Regression arms: active_pr still gates what it legitimately gates
# ---------------------------------------------------------------------------

def test_active_pr_still_gates_an_implementer_card(conn, seat) -> None:
    """No hand-off event -> the seat release must not fire, even with the seat
    table active: the open PR still means 'a worker already opened this PR'."""
    tid = kb.create_task(conn, title="implement the thing", assignee="worker")
    kb.add_comment(conn, tid, "worker", f"Opened {PR_URL}")
    assert kbd.check_respawn_guard(conn, tid, lane="ready") == "active_pr"


def test_seat_exit_transition_rearms_the_pr_guard(conn, seat) -> None:
    """The seat is a state, not a tattoo. After a real ``assigned`` hand-off
    moves the card off the deployer seat AND a fresh PR comment arrives (the
    new seat pushed to the branch), the hold applies again exactly as before."""
    tid = _hand_off(conn)
    _backdate_completed_runs(conn, tid, 7200)
    assert kb.reassign_task(conn, tid, "builder") is True
    kb.add_comment(conn, tid, "builder", f"Gate refused; {PR_URL} still open, fixing.")
    assert kbd.check_respawn_guard(conn, tid, lane="ready") == "active_pr"


def test_malformed_handoff_payload_does_not_release(conn, seat) -> None:
    """Fail closed: a deployer_handoff event whose payload names no deployer
    keeps every hold armed exactly as before the fix."""
    tid = _hand_off(conn)
    _backdate_completed_runs(conn, tid, 7200)
    with kb.write_txn(conn):
        conn.execute(
            "UPDATE task_events SET payload = '{}' "
            "WHERE task_id = ? AND kind = 'deployer_handoff'", (tid,))
    assert kbd.check_respawn_guard(conn, tid, lane="ready") == "active_pr"


def test_handoff_naming_another_profile_does_not_release(conn, seat) -> None:
    """Fail closed on mismatch too: the hand-off names ``ops`` but the card is
    no longer ops's (assignee mutated away from the seat without a transition
    event — legacy/edge state). The release is keyed on the seat state, not on
    any hand-off ever having existed."""
    tid = _hand_off(conn)
    _backdate_completed_runs(conn, tid, 7200)
    with kb.write_txn(conn):
        conn.execute("UPDATE tasks SET assignee = 'builder' WHERE id = ?", (tid,))
    assert kbd.check_respawn_guard(conn, tid, lane="ready") == "active_pr"


# ---------------------------------------------------------------------------
# Precedence controls: the seat release does not pierce the other walls
# ---------------------------------------------------------------------------

def test_attach_backoff_still_holds_the_seat(conn, seat) -> None:
    """Two consecutive owner-less crash deaths of the DEPLOYER still get the
    45 s attach backoff — the seat release replaces the implementer-seat holds
    (steps 3/4), it does not bypass the spawn-death dampener."""
    tid = _hand_off(conn)
    _backdate_completed_runs(conn, tid, 7200)
    _crash_runs_without_admission(conn, tid)
    assert kbd.check_respawn_guard(conn, tid, lane="ready") == "attach_backoff"


def test_rate_limit_cooldown_still_holds_the_seat(conn, seat, monkeypatch) -> None:
    """Quota walls are seat-blind: a fresh ``rate_limited`` latest run holds a
    seat card too (the deployer spawn would die the same death)."""
    monkeypatch.setattr(kb, "_resolve_rate_limit_cooldown_seconds", lambda: 300)
    tid = _hand_off(conn)
    now = int(time.time())
    conn.execute(
        "INSERT INTO task_runs (task_id, profile, status, outcome, started_at, ended_at) "
        "VALUES (?, 'ops', 'rate_limited', 'rate_limited', ?, ?)", (tid, now, now))
    conn.commit()
    assert kbd.check_respawn_guard(conn, tid, lane="ready") == "rate_limit_cooldown"
