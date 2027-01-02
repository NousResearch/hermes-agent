"""Review stops use reviewer verdicts, not retries, comments or DAG depth."""

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc


@pytest.fixture
def conn(tmp_path):
    db = kbc.connect(tmp_path / "kanban.db")
    try:
        yield db
    finally:
        db.close()


def submit(conn, tid, digit, **metadata):
    run = kb.claim_task(conn, tid)
    assert run
    if digit:
        metadata["candidate_zip_sha256"] = digit * 64
    assert kb.request_review(conn, tid, reviewer="qa", summary="candidate", metadata=metadata,
                             expected_run_id=run.current_run_id)
    return kb.claim_review_task(conn, tid).current_run_id


def reject(conn, tid, digit, **metadata):
    run = submit(conn, tid, digit, **metadata)
    assert kb.request_changes(conn, tid, reason="rollback ordering", expected_run_id=run) == (True, "builder")
    return kb.get_task(conn, tid).status


def test_third_rejection_sticks(conn):
    tid = kb.create_task(conn, title="Build", assignee="builder")
    assert [reject(conn, tid, n) for n in "123"] == ["ready", "ready", "blocked"]
    assert kb.recompute_ready(conn) == 0
    task = kb.get_task(conn, tid)
    assert task.block_kind == "needs_input"
    assert task.assignee == "builder" and task.current_run_id is None
    events = kb.list_events(conn, tid)
    assert len([e for e in events if e.kind == "changes_requested"]) == 3
    reason = next(e.payload["reason"] for e in events if e.kind == "blocked")
    assert "rollback ordering" in reason and all(n * 64 in reason for n in "123")
    assert not kb.unblock_task(conn, tid, allow_loop_parked=True)
    assert not kb.promote_task(conn, tid, actor="operator")[0]
    assert not kb.schedule_task(conn, tid)
    assert not kb.claim_task(conn, tid)


def authorize(conn, tid):
    return kb.unblock_task(conn, tid, allow_loop_parked=True, owner="operator",
                           clean_replacement="Start from the original input")


def test_shared_lineage_not_shared_dependencies(conn):
    root = kb.create_task(conn, title="Build", assignee="builder")
    assert reject(conn, root, "1") == "ready"
    assert kb.complete_task(conn, root, summary="Deliver to child reviews")
    first, second, other = [kb.create_task(conn, title="QA", parents=[root], assignee="builder") for _ in range(3)]
    assert reject(conn, first, "2", review_for=root) == "ready"
    assert reject(conn, other, "a") == "ready"
    assert reject(conn, second, "3", review_for=root) == "blocked"
    assert not kb.claim_task(conn, first)
    assert reject(conn, other, "b") == "ready"
    stop = next(e.payload for e in kb.list_events(conn, second) if e.kind == "blocked")
    assert all(n * 64 in stop["reason"] for n in "123") and "a" * 64 not in stop["reason"]
    assert authorize(conn, second)
    assert not kb.claim_task(conn, first)
    run = submit(conn, second, "4")  # no need to restate the review edge
    assert kb.complete_task(conn, second, summary="Approved", expected_run_id=run)
    assert reject(conn, first, "5") == "ready"  # approval resets the streak


def test_one_replacement_not_a_fresh_budget(conn):
    tid = kb.create_task(conn, title="Build", assignee="builder")
    for digit in "123":
        reject(conn, tid, digit)
    assert not kb.unblock_task(conn, tid, owner="operator", clean_replacement="Decision")
    assert not kb.unblock_task(conn, tid, allow_loop_parked=True, owner="operator", clean_replacement="   ")
    assert authorize(conn, tid) and not authorize(conn, tid)
    assert not kb.complete_task(conn, tid, summary="Skip review")
    for metadata in ({}, {"commit": "1" * 8}, {"candidate_sha256": "2" * 64}, {"candidate_sha256": "abcdef0"}):
        assert not kb.request_review(conn, tid, reviewer="qa", metadata=metadata)
    assert kb.request_review(conn, tid, reviewer="qa", metadata={"commit": "abcdef0"})
    assert not kb.reopen_review_task(conn, tid)
    run = kb.claim_review_task(conn, tid).current_run_id
    assert not kb.request_review(conn, tid, expected_run_id=run, metadata={"commit": "123abcd"})
    assert kb.request_changes(conn, tid, expected_run_id=run, reason="repro", defect_class="ordering")[0]
    assert kb.get_task(conn, tid).status == "blocked"
    stops = [e.payload for e in kb.list_events(conn, tid) if e.kind == "blocked"]
    assert len(stops) == 2 and "R4 abcdef0" in stops[-1]["reason"] and "ordering" in stops[-1]["reason"]
    assert not kb.unblock_task(conn, tid)


def test_stale_run_and_missing_evidence(conn):
    tid = kb.create_task(conn, title="Build", assignee="builder")
    assert reject(conn, tid, None) == "ready"
    assert reject(conn, tid, None) == "ready"
    run = submit(conn, tid, None)
    assert not kb.request_changes(conn, tid, reason="stale", expected_run_id=run - 1)[0]
    assert kb.request_changes(conn, tid, reason="missing input", expected_run_id=run)[0]
    assert not kb.request_changes(conn, tid, reason="duplicate", expected_run_id=run)[0]
    stop = next(e.payload for e in kb.list_events(conn, tid) if e.kind == "blocked")
    assert stop["reason"].count("unverified") == 3
    assert kb.latest_run(conn, tid).outcome == "changes_requested"


def test_cannot_retarget_lineage(conn):
    parent = kb.create_task(conn, title="Other", assignee="builder")
    assert kb.complete_task(conn, parent, summary="done")
    tid = kb.create_task(conn, title="Build", assignee="builder", parents=[parent])
    assert not kb.request_review(conn, tid, metadata={"review_for": "missing"})
    assert reject(conn, tid, "1") == "ready"
    assert not kb.request_review(conn, tid, metadata={"review_for": parent})


def test_failed_stop_write_rolls_back_the_verdict(conn):
    import sqlite3

    tid = kb.create_task(conn, title="Build", assignee="builder")
    for digit in "12":
        reject(conn, tid, digit)
    run = submit(conn, tid, "3")
    conn.execute("CREATE TEMP TRIGGER fail_stop BEFORE INSERT ON task_events WHEN NEW.kind='blocked' "
                 "BEGIN SELECT RAISE(ABORT, 'no room'); END")
    with pytest.raises(sqlite3.IntegrityError, match="no room"):
        kb.request_changes(conn, tid, reason="ordering", expected_run_id=run)
    task = kb.get_task(conn, tid)
    assert task.current_run_id == run and task.status == "running"
    assert len([e for e in kb.list_events(conn, tid) if e.kind == "changes_requested"]) == 2
    assert not any(e.kind == "review_stopped" for e in kb.list_events(conn, tid))


def test_cli_person_only(conn, monkeypatch):
    import argparse
    from contextlib import nullcontext

    from hermes_cli import kanban, kanban_parser

    tid = kb.create_task(conn, title="Build", assignee="builder")
    for digit in "123":
        reject(conn, tid, digit)
    monkeypatch.setattr(kbc, "connect_closing", lambda: nullcontext(conn))
    monkeypatch.delenv("HERMES_KANBAN_TASK", raising=False)
    parser = kanban_parser.build_parser(argparse.ArgumentParser().add_subparsers())
    args = parser.parse_args(["unblock", tid, "--clean-replacement", "Rebuild from original"])
    monkeypatch.setattr(kanban, "_acts_for_a_person", lambda: False)
    assert kanban._cmd_unblock(args) != 0
    monkeypatch.setattr(kanban, "_acts_for_a_person", lambda: True)
    assert kanban._cmd_unblock(parser.parse_args(["unblock", tid])) != 0
    assert kanban._cmd_unblock(args) == 0
    assert kb.get_task(conn, tid).status == "ready"
    assert "Rebuild from original" in kb.list_comments(conn, tid)[-1].body
