"""O4 — mandatory checkpoints and bounded per-task runtimes.

Contract (plan Phase 2, Tasks 5-6):
* default caps: code 45 min, review/audit 20 min, research 45 min; an explicit
  ``max_runtime_seconds`` wins verbatim;
* a structured ``## Checkpoint`` comment (changed_files / checks_run / blockers /
  next_step / diff_state) is the worker's durable trace; malformed ones don't count;
* the dispatcher emits deduped ``checkpoint_due`` (50 %) then ``checkpoint_overdue``
  (80 %) when the worker has no checkpoint, and ``checkpoint_seen`` when one exists;
* a timeout with a checkpoint parks the card typed and sticky (no blind retry);
  without one the card returns to its lane and the resume brief mandates a disk
  inventory before any edit.

The tests use a temporary HERMES_HOME/board only — they never touch the real board.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import pytest

from hermes_cli import kanban as kanban_cli
from hermes_cli import kanban_checkpoint as kcp
from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_dispatch as kbd
from hermes_cli.kanban_parser import build_parser


CHECKPOINT_BODY = """## Checkpoint
- changed_files: ["hermes_cli/kanban_checkpoint.py", "tests/hermes_cli/test_kanban_checkpoint_policy.py"]
- checks_run: ["pytest tests/hermes_cli/test_kanban_checkpoint_policy.py -q -> 12 passed"]
- blockers: []
- next_step: run the full kanban lane and request review
- diff_state: sale
"""


@pytest.fixture
def kanban_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    kb.init_db()
    return home


@pytest.fixture(autouse=True)
def _no_owner_pause(monkeypatch: pytest.MonkeyPatch):
    """The timeout bookkeeping under test is not the owner-admission gate."""
    import hermes_cli.kanban_owner_recovery as kor

    monkeypatch.setattr(kor, "owner_reclaim_blocked", lambda conn, tid, **kw: False)
    monkeypatch.setattr(kor, "owner_reclaim_blocked_after_kill",
                        lambda conn, tid, signalled: False)


def _create(conn, title="t", *, max_runtime=None, body="") -> str:
    tid = kb.create_task(conn, title=title, assignee="worker", body=body,
                         max_runtime_seconds=max_runtime)
    with kb.write_txn(conn):
        conn.execute("UPDATE tasks SET status = 'ready' WHERE id = ?", (tid,))
    return tid


def _claim(conn, tid: str) -> int:
    claimed = kb.claim_task(conn, tid, claimer="worker")
    assert claimed is not None, "claim failed"
    return int(claimed.current_run_id)


def _task(conn, tid: str):
    task = kb.get_task(conn, tid)
    assert task is not None, f"task {tid} missing"
    return task


def _events(conn, tid: str, kind: str) -> list[dict]:
    rows = conn.execute(
        "SELECT id, run_id, payload FROM task_events WHERE task_id = ? AND kind = ? "
        "ORDER BY id ASC",
        (tid, kind),
    ).fetchall()
    return [json.loads(row["payload"] or "{}") for row in rows]


def _claim_one(conn, tid: str, lane: str) -> None:
    """Claim+spawn one card through the real dispatch path (no preflight gate).

    This is the seam the reviewer flagged: the default cap must be derived from
    the dispatch lane, not from the post-claim task status.
    """
    row = kbd._lane_rows(conn, lane)[0]
    result = kbd.DispatchResult()
    spawned = kbd._claim_and_spawn_lane_row(
        conn, row, "worker", result,
        lane=lane, ttl_seconds=None, board=None, failure_limit=3,
        spawn_fn=lambda task, workspace: 0,
        per_profile_cap_for=None, per_profile_running={},
    )
    assert spawned, "claim/spawn did not complete"


# ---------------------------------------------------------------------------
# Runtime defaults (Task 5)
# ---------------------------------------------------------------------------


def test_runtime_defaults_by_card_type():
    assert kcp.runtime_limit(None, "ready", "do the thing") == (2700, "default:code")
    assert kcp.runtime_limit(None, "review", "review the diff") == (1200, "default:review")
    assert kcp.runtime_limit(None, "ready", "research the upstream API and write a survey") == (
        2700, "default:research"
    )
    # audit-labelled ready cards share the review cap (Task 5), and "exploration"
    # must match the research stem, not just the bare word "explor" (round-2 defect 3).
    assert kcp.runtime_limit(None, "ready", "audit lecture seule du diff") == (
        1200, "default:review"
    )
    assert kcp.runtime_limit(None, "ready", "exploration de l'API") == (
        2700, "default:research"
    )
    assert kcp.runtime_limit(None, "ready", "exploring the surface") == (
        2700, "default:research"
    )


def test_runtime_explicit_wins_verbatim():
    # 90 min is only reachable with an explicit cap on the card.
    assert kcp.runtime_limit(5400, "ready", "x") == (5400, "explicit")
    assert kcp.runtime_limit(600, "review", "x") == (600, "explicit")


def test_runtime_invalid_explicit_falls_back_to_default():
    assert kcp.runtime_limit(0, "ready", "x") == (2700, "default:code")
    assert kcp.runtime_limit(-5, "ready", "x") == (2700, "default:code")
    assert kcp.runtime_limit(None, "review", "x") == (1200, "default:review")


# ---------------------------------------------------------------------------
# Claim path (round-2 defect 1): the cap is derived from the dispatch lane,
# never from the post-claim status (which is already 'running').
# ---------------------------------------------------------------------------


def test_claim_path_applies_review_default_on_the_real_dispatch_path(kanban_home: Path):
    with kbc.connect_closing() as conn:
        tid = _create(conn, "review the diff", body="review the diff carefully")
        with kb.write_txn(conn):
            conn.execute("UPDATE tasks SET status = 'review' WHERE id = ?", (tid,))
        _claim_one(conn, tid, "review")

        row = _task(conn, tid)
        assert row.status == "running"
        # Regression: the old code passed claimed.status ('running') and gave
        # review cards the code default (2700).
        assert row.max_runtime_seconds == 1200
        defaults = _events(conn, tid, "runtime_default_applied")
        assert len(defaults) == 1
        assert defaults[0]["limit_seconds"] == 1200
        assert defaults[0]["source"] == "default:review"


def test_claim_path_applies_20min_default_to_an_audit_labelled_ready_card(kanban_home: Path):
    with kbc.connect_closing() as conn:
        tid = _create(conn, "audit", body="audit lecture seule du diff, aucune modification")
        _claim_one(conn, tid, "ready")

        row = _task(conn, tid)
        assert row.max_runtime_seconds == 1200
        defaults = _events(conn, tid, "runtime_default_applied")
        assert len(defaults) == 1
        assert defaults[0]["source"] == "default:review"


# ---------------------------------------------------------------------------
# Checkpoint parsing
# ---------------------------------------------------------------------------


def test_parse_checkpoint_accepts_the_documented_shape():
    parsed = kcp.parse_checkpoint(CHECKPOINT_BODY)
    assert parsed is not None
    assert parsed["changed_files"] == [
        "hermes_cli/kanban_checkpoint.py",
        "tests/hermes_cli/test_kanban_checkpoint_policy.py",
    ]
    assert parsed["checks_run"] == ["pytest tests/hermes_cli/test_kanban_checkpoint_policy.py -q -> 12 passed"]
    assert parsed["blockers"] == []
    assert parsed["next_step"] == "run the full kanban lane and request review"
    assert parsed["diff_state"] == "sale"


def test_parse_checkpoint_accepts_delimited_and_english_aliases():
    parsed = kcp.parse_checkpoint(
        "## Checkpoint\n"
        "- changed_files: a.py, b.py\n"
        "- checks_run: pytest -q\n"
        "- blockers: none\n"
        "- next_step: continue\n"
        "- diff_state: clean\n"
    )
    assert parsed is not None
    assert parsed["changed_files"] == ["a.py", "b.py"]
    assert parsed["blockers"] == []
    assert parsed["diff_state"] == "propre"


def test_parse_checkpoint_rejects_missing_fields_and_unknown_diff_state():
    missing = "## Checkpoint\n- next_step: x\n- diff_state: sale\n"
    assert kcp.parse_checkpoint(missing) is None
    bad_state = CHECKPOINT_BODY.replace("diff_state: sale", "diff_state: sideways")
    assert kcp.parse_checkpoint(bad_state) is None
    empty_step = CHECKPOINT_BODY.replace("- next_step: run the full kanban lane and request review",
                                       "- next_step:   ")
    assert kcp.parse_checkpoint(empty_step) is None
    assert kcp.parse_checkpoint("just a note, no checkpoint") is None


# ---------------------------------------------------------------------------
# Dispatcher events (Tasks 5-2)
# ---------------------------------------------------------------------------


def test_checkpoint_tick_emits_due_then_overdue_deduped(kanban_home: Path):
    with kbc.connect_closing() as conn:
        tid = _create(conn, "long run", max_runtime=1000)
        run_id = _claim(conn, tid)
        started = int(_task(conn, tid).started_at) - 600  # 60 % of the cap
        with kb.write_txn(conn):
            conn.execute("UPDATE task_runs SET started_at = ? WHERE id = ?", (started, run_id))

        kbd._checkpoint_tick(conn)
        due = _events(conn, tid, "checkpoint_due")
        assert len(due) == 1 and due[0]["threshold_percent"] == 50
        assert _events(conn, tid, "checkpoint_overdue") == []

        # same run, later tick: no duplicates
        with kb.write_txn(conn):
            conn.execute("UPDATE task_runs SET started_at = ? WHERE id = ?",
                         (started - 300, run_id))
        kbd._checkpoint_tick(conn)
        assert len(_events(conn, tid, "checkpoint_due")) == 1
        overdue = _events(conn, tid, "checkpoint_overdue")
        assert len(overdue) == 1 and overdue[0]["threshold_percent"] == 80

        # a third tick stays quiet
        kbd._checkpoint_tick(conn)
        assert len(_events(conn, tid, "checkpoint_due")) == 1
        assert len(_events(conn, tid, "checkpoint_overdue")) == 1


def test_checkpoint_tick_emits_seen_once_and_suppresses_alerts(kanban_home: Path):
    with kbc.connect_closing() as conn:
        tid = _create(conn, "long run", max_runtime=1000)
        run_id = _claim(conn, tid)
        started = int(_task(conn, tid).started_at) - 900
        with kb.write_txn(conn):
            conn.execute("UPDATE task_runs SET started_at = ? WHERE id = ?", (started, run_id))
            kb.add_comment(conn, tid, "worker", CHECKPOINT_BODY)

        kbd._checkpoint_tick(conn)
        seen = _events(conn, tid, "checkpoint_seen")
        assert len(seen) == 1 and seen[0]["checkpoint_id"] > 0
        assert _events(conn, tid, "checkpoint_due") == []
        assert _events(conn, tid, "checkpoint_overdue") == []

        # a later tick does not re-emit seen for the same checkpoint
        kbd._checkpoint_tick(conn)
        assert len(_events(conn, tid, "checkpoint_seen")) == 1


def test_malformed_checkpoint_does_not_count(kanban_home: Path):
    with kbc.connect_closing() as conn:
        tid = _create(conn, "long run", max_runtime=1000)
        run_id = _claim(conn, tid)
        started = int(_task(conn, tid).started_at) - 900
        with kb.write_txn(conn):
            conn.execute("UPDATE task_runs SET started_at = ? WHERE id = ?", (started, run_id))
            kb.add_comment(conn, tid, "worker", "## Checkpoint\n- next_step: x\n")  # missing fields

        kbd._checkpoint_tick(conn)
        assert _events(conn, tid, "checkpoint_seen") == []
        assert len(_events(conn, tid, "checkpoint_overdue")) == 1


def test_tick_ignores_checkpoint_from_a_previous_attempt(kanban_home: Path):
    with kbc.connect_closing() as conn:
        tid = _create(conn, "retry without checkpoint", max_runtime=2000)
        _claim(conn, tid)
        kb.add_comment(conn, tid, "worker", CHECKPOINT_BODY)
        kb._end_run(conn, tid, outcome="timed_out", status="timed_out",
                    error="simulated first attempt")
        with kb.write_txn(conn):
            conn.execute(
                "UPDATE tasks SET status = 'ready', current_run_id = NULL, claim_lock = NULL "
                "WHERE id = ?",
                (tid,),
            )
        run2 = _claim(conn, tid)

        # The run-1 checkpoint predates run 2, which is at 90 % of its cap:
        # the tick must alert on the missing current-run checkpoint, not show
        # the stale one as seen (round-2 defect 2).
        checkpoint_id = kb.list_comments(conn, tid)[-1].id
        now = int(time.time())
        with kb.write_txn(conn):
            conn.execute("UPDATE task_comments SET created_at = ? WHERE id = ?",
                         (now - 3000, checkpoint_id))
            conn.execute("UPDATE task_runs SET started_at = ? WHERE id = ?",
                         (now - 1800, run2))

        kbd._checkpoint_tick(conn)

        assert _events(conn, tid, "checkpoint_seen") == []
        due = _events(conn, tid, "checkpoint_due")
        assert len(due) == 1 and due[0]["threshold_percent"] == 50
        overdue = _events(conn, tid, "checkpoint_overdue")
        assert len(overdue) == 1 and overdue[0]["threshold_percent"] == 80


def test_tick_ignores_checkpoint_that_predates_the_previous_run_end(kanban_home: Path):
    """Literal round-2 probe: a checkpoint written before the claim, with the
    new run backdated to 90 % of the cap. It must not count as this run's
    checkpoint even though the backdated start precedes it."""
    with kbc.connect_closing() as conn:
        tid = _create(conn, "retry stale checkpoint", max_runtime=1000)
        _claim(conn, tid)
        kb.add_comment(conn, tid, "worker", CHECKPOINT_BODY)
        checkpoint_id = kb.list_comments(conn, tid)[-1].id
        # Attempt 1's checkpoint, then attempt 1 ends, then attempt 2 is
        # claimed and backdated to 90 % of its cap.
        with kb.write_txn(conn):
            conn.execute("UPDATE task_comments SET created_at = ? WHERE id = ?",
                         (int(time.time()) - 200, checkpoint_id))
        kb._end_run(conn, tid, outcome="timed_out", status="timed_out",
                    error="simulated first attempt")
        with kb.write_txn(conn):
            conn.execute(
                "UPDATE tasks SET status = 'ready', current_run_id = NULL, claim_lock = NULL "
                "WHERE id = ?",
                (tid,),
            )
        run2 = _claim(conn, tid)
        with kb.write_txn(conn):
            conn.execute("UPDATE task_runs SET started_at = ? WHERE id = ?",
                         (int(time.time()) - 900, run2))

        kbd._checkpoint_tick(conn)

        assert _events(conn, tid, "checkpoint_seen") == []
        assert len(_events(conn, tid, "checkpoint_due")) == 1
        assert len(_events(conn, tid, "checkpoint_overdue")) == 1


def test_evaluate_without_started_at_scopes_to_the_current_run(kanban_home: Path):
    with kbc.connect_closing() as conn:
        tid = _create(conn, "evaluate scoping", max_runtime=2000)
        run_id = _claim(conn, tid)
        kb.add_comment(conn, tid, "worker", CHECKPOINT_BODY)

        # Checkpoint predates the current run; the default (no started_at) must
        # read the run row's start instead of falling back to the latest
        # checkpoint from any attempt (round-2 defect 2).
        checkpoint_id = kb.list_comments(conn, tid)[-1].id
        now = int(time.time())
        with kb.write_txn(conn):
            conn.execute("UPDATE task_comments SET created_at = ? WHERE id = ?",
                         (now - 3000, checkpoint_id))
            conn.execute("UPDATE task_runs SET started_at = ? WHERE id = ?",
                         (now - 2000, run_id))

        events = kcp.evaluate(conn, tid, run_id, 2000, now=now)
        assert [kind for kind, _ in events] == ["checkpoint_due", "checkpoint_overdue"]


# ---------------------------------------------------------------------------
# Timeout with / without a checkpoint (Task 5 step 2)
# ---------------------------------------------------------------------------


def _killable_running(conn, tid: str, *, max_runtime: int, started_offset: int):
    """Claim a task and simulate a live worker past the cap.

    The pid is this test process (never signalled: the harness forbids spawning
    children, and the stale fingerprint makes the dispatcher treat it as a
    recycled PID and skip the kill) — the point is the timeout bookkeeping and
    the checkpoint branch, not the signal delivery.
    """
    run_id = _claim(conn, tid)
    stale_fingerprint = "0:0"
    started = int(_task(conn, tid).started_at) - started_offset
    with kb.write_txn(conn):
        conn.execute("UPDATE task_runs SET started_at = ? WHERE id = ?", (started, run_id))
        conn.execute(
            "UPDATE tasks SET max_runtime_seconds = ?, worker_pid = ?, worker_started_at = ?, "
            "claim_lock = ? WHERE id = ?",
            (max_runtime, os.getpid(), stale_fingerprint, kb._host_prefix() + "test", tid),
        )
    return run_id


def test_timeout_with_checkpoint_and_blockers_blocks_typed_and_sticky(kanban_home: Path):
    with kbc.connect_closing() as conn:
        tid = _create(conn, "long run", max_runtime=1000)
        _killable_running(conn, tid, max_runtime=1000, started_offset=1100)
        body = CHECKPOINT_BODY.replace("- blockers: []", "- blockers: [provider 429]")
        kb.add_comment(conn, tid, "worker", body)

        kbd.enforce_max_runtime(conn, signal_fn=lambda pid, sig: None)

        row = _task(conn, tid)
        assert row.status == "blocked"
        assert row.block_kind == "needs_input"
        assert _events(conn, tid, "timed_out"), "the timeout itself must still be recorded"
        blocked = _events(conn, tid, "blocked")
        assert blocked and blocked[-1]["kind"] == "needs_input"
        payloads = _events(conn, tid, "checkpoint_timeout_blocked")
        assert payloads and payloads[-1]["block_kind"] == "needs_input"
        for field in ("ro_action", "summary_simple", "options", "recommendation",
                      "consequence_if_delayed"):
            assert field in payloads[-1], field
        assert "provider 429" in payloads[-1]["summary_simple"]

        # sticky: the promotion pass must not re-queue it blindly
        kb.recompute_ready(conn)
        assert _task(conn, tid).status == "blocked"


def test_timeout_with_checkpoint_without_blockers_uses_transient(kanban_home: Path):
    with kbc.connect_closing() as conn:
        tid = _create(conn, "long run", max_runtime=1000)
        _killable_running(conn, tid, max_runtime=1000, started_offset=1100)
        kb.add_comment(conn, tid, "worker", CHECKPOINT_BODY)  # blockers: []

        kbd.enforce_max_runtime(conn, signal_fn=lambda pid, sig: None)

        row = _task(conn, tid)
        assert row.status == "blocked"
        assert row.block_kind == "transient"  # technical, resumable from the checkpoint
        payloads = _events(conn, tid, "checkpoint_timeout_blocked")
        assert payloads and payloads[-1]["block_kind"] == "transient"
        assert "next_step" in payloads[-1] and payloads[-1]["diff_state"] == "sale"


def test_timeout_without_checkpoint_returns_to_lane_and_keeps_retryable(kanban_home: Path):
    with kbc.connect_closing() as conn:
        tid = _create(conn, "long run", max_runtime=1000)
        _killable_running(conn, tid, max_runtime=1000, started_offset=1100)

        kbd.enforce_max_runtime(conn, signal_fn=lambda pid, sig: None)

        row = _task(conn, tid)
        assert row.status == "ready"
        assert row.block_kind is None
        assert _events(conn, tid, "checkpoint_timeout_blocked") == []
        # the retryable path is intact: it can be claimed again
        assert kb.claim_task(conn, tid, claimer="worker") is not None


def test_timeout_with_prior_run_checkpoint_blocks_and_labels_provenance(kanban_home: Path):
    with kbc.connect_closing() as conn:
        tid = _create(conn, "long run", max_runtime=1000)
        _claim(conn, tid)
        kb.add_comment(conn, tid, "worker", CHECKPOINT_BODY)
        kb._end_run(conn, tid, outcome="timed_out", status="timed_out",
                    error="simulated first attempt")
        with kb.write_txn(conn):
            conn.execute(
                "UPDATE tasks SET status = 'ready', current_run_id = NULL, claim_lock = NULL "
                "WHERE id = ?",
                (tid,),
            )
        _killable_running(conn, tid, max_runtime=1000, started_offset=1100)

        # The only checkpoint predates the timed-out attempt (run 2 started
        # 1100s ago): the tick must not treat it as current, and the timeout
        # must still block — labelled as a previous attempt (round-2 defect 2).
        checkpoint_id = kb.list_comments(conn, tid)[-1].id
        now = int(time.time())
        with kb.write_txn(conn):
            conn.execute("UPDATE task_comments SET created_at = ? WHERE id = ?",
                         (now - 2000, checkpoint_id))

        kbd.enforce_max_runtime(conn, signal_fn=lambda pid, sig: None)

        row = _task(conn, tid)
        assert row.status == "blocked"
        assert row.block_kind == "transient"  # the checkpoint lists no blockers
        payloads = _events(conn, tid, "checkpoint_timeout_blocked")
        assert payloads and payloads[-1]["checkpoint_from_current_run"] is False
        assert payloads[-1]["checkpoint_id"] == checkpoint_id
        blocked = _events(conn, tid, "blocked")
        assert blocked and blocked[-1]["kind"] == "transient"
        assert "previous attempt" in blocked[-1]["reason"]


# ---------------------------------------------------------------------------
# Resume brief (Task 6 step 3)
# ---------------------------------------------------------------------------


def _second_attempt_context(conn, tid: str) -> str:
    """Run 1 ended timed_out; the card is claimed again for run 2."""
    run1 = _claim(conn, tid)
    # The resume brief reads the dispatcher's admission marker, not just the run.
    kb._append_event(conn, tid, "owner_admitted", {"session_id": "test-session"}, run_id=run1)
    kb._end_run(conn, tid, outcome="timed_out", status="timed_out",
                error="elapsed 1100s > limit 1000s")
    with kb.write_txn(conn):
        conn.execute("UPDATE tasks SET status = 'ready', claim_lock = NULL WHERE id = ?", (tid,))
    assert kb.claim_task(conn, tid, claimer="worker") is not None
    return kb.build_worker_context(conn, tid)


def test_resume_brief_with_checkpoint_names_next_step(kanban_home: Path):
    with kbc.connect_closing() as conn:
        tid = _create(conn, "long run", max_runtime=1000)
        kb.add_comment(conn, tid, "worker", CHECKPOINT_BODY)
        context = _second_attempt_context(conn, tid)
        assert "## Reprise bornée" in context
        assert "next_step: run the full kanban lane and request review" in context
        assert "diff_state=sale" in context
        assert "git status" in context


def test_resume_brief_without_checkpoint_forces_disk_inventory(kanban_home: Path):
    with kbc.connect_closing() as conn:
        tid = _create(conn, "long run", max_runtime=1000)
        context = _second_attempt_context(conn, tid)
        assert "## Reprise bornée" in context
        assert "inventaire disque obligatoire" in context
        assert "Ne reprends pas les edits à l'aveugle" in context


# ---------------------------------------------------------------------------
# CLI write path
# ---------------------------------------------------------------------------


def test_cli_checkpoint_validates_and_appends(kanban_home: Path):
    with kbc.connect_closing() as conn:
        tid = _create(conn, "cli checkpoint")
    root = argparse.ArgumentParser()
    parser = build_parser(root.add_subparsers(dest="cmd"))
    args = parser.parse_args([
        "checkpoint", tid,
        "--changed-files", "a.py",
        "--checks-run", "pytest -q",
        "--next-step", "re-run the suite",
        "--diff-state", "sale",
    ])
    from hermes_cli import kanban as kanban_cli

    assert kanban_cli.kanban_command(args) == 0
    with kbc.connect_closing() as conn:
        comments = kb.list_comments(conn, tid)
    assert comments and kcp.parse_checkpoint(comments[-1].body or "") is not None


def test_cli_checkpoint_refuses_unknown_diff_state(kanban_home: Path):
    with kbc.connect_closing() as conn:
        tid = _create(conn, "cli checkpoint bad")
    root = argparse.ArgumentParser()
    parser = build_parser(root.add_subparsers(dest="cmd"))
    with pytest.raises(SystemExit) as exc:
        parser.parse_args(["checkpoint", tid, "--next-step", "x", "--diff-state", "sideways"])
    assert exc.value.code == 2
    with kbc.connect_closing() as conn:
        assert kb.list_comments(conn, tid) == []