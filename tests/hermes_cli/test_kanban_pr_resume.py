"""Explicit resume and completed-dependency PR references must not strand ready work."""
from pathlib import Path

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_dispatch as dispatch


@pytest.fixture
def board(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setattr("hermes_cli.profiles.profile_exists", lambda name: True)
    monkeypatch.setattr("hermes_cli.config.load_config", lambda *a, **kw: {})
    kb.init_db()
    with kbc.connect() as conn:
        yield conn


def test_explicit_unblock_after_dependency_citation_resumes_once(board):
    tid = kb.create_task(board, title="Rebaseline after migration", assignee="dev")
    kb.claim_task(board, tid)
    kb.add_comment(board, tid, author="infra", body="Migration merged https://github.com/example/infra/pull/170")
    kb.block_task(board, tid, reason="Waiting for migration", kind="needs_input")
    # Make the ordering unambiguous without sleeping; production timestamps are seconds.
    with kb.write_txn(board):
        board.execute("UPDATE task_comments SET created_at=created_at-10 WHERE task_id=?", (tid,))
    assert dispatch.check_respawn_guard(board, tid) == "active_pr"
    assert kb.unblock_task(board, tid)
    assert dispatch.check_respawn_guard(board, tid) is None
    spawned = []
    first = dispatch.dispatch_once(board, spawn_fn=lambda task, workspace, board=None: spawned.append(task.id))
    second = dispatch.dispatch_once(board, spawn_fn=lambda task, workspace, board=None: spawned.append(task.id))
    assert [row[0] for row in first.spawned] == [tid]
    assert not second.spawned
    assert spawned == [tid]
    task = kb.get_task(board, tid)
    assert task is not None and task.status == "running"
    assert board.execute("SELECT count(*) FROM task_runs WHERE task_id=? AND ended_at IS NULL", (tid,)).fetchone()[0] == 1
    kb.add_comment(board, tid, author="dev", body="Opened https://github.com/example/app/pull/171")
    assert dispatch.check_respawn_guard(board, tid) == "active_pr"


def test_completed_parent_pr_is_provenance_not_child_publication(board):
    url = "https://github.com/example/infra/pull/154"
    parent = kb.create_task(board, title="Bucket", assignee="infra")
    kb.claim_task(board, parent)
    assert kb.complete_task(board, parent, summary="Bucket delivered", metadata={"published_pr": url})
    child = kb.create_task(board, title="Application credentials", assignee="infra", parents=[parent])
    kb.add_comment(board, child, author="infra", body=f"Bucket prerequisite landed: {url}")
    assert dispatch.check_respawn_guard(board, child) is None
    assert child in [row[0] for row in dispatch.dispatch_once(board, dry_run=True).spawned]
    kb.add_comment(board, child, author="infra", body="Opened https://github.com/example/infra/pull/155")
    assert dispatch.check_respawn_guard(board, child) == "active_pr"

    # Unrelated completed cards do not grant an exemption; a child explicitly
    # bound to the same PR still owns it and must remain guarded.
    other = kb.create_task(board, title="Own work", assignee="infra")
    kb.add_comment(board, other, author="infra", body=f"Opened {url}")
    assert dispatch.check_respawn_guard(board, other) == "active_pr"
    bound = kb.create_task(board, title="Bound work", assignee="infra", parents=[parent], completion_contract=url)
    kb.add_comment(board, bound, author="infra", body=f"Opened {url}")
    assert dispatch.check_respawn_guard(board, bound) == "active_pr"

    # A local-only child can also own the URL through a prior structured handoff.
    published = kb.create_task(board, title="Published work", assignee="infra", parents=[parent])
    kb.claim_task(board, published)
    assert kb.complete_task(board, published, summary="Published", metadata={"published_pr": url})
    with kb.write_txn(board):
        board.execute("UPDATE task_runs SET ended_at=ended_at-7200 WHERE task_id=?", (published,))
    kb.add_comment(board, published, author="infra", body=f"Continuing own publication {url}")
    assert dispatch.check_respawn_guard(board, published) == "active_pr"


@pytest.mark.parametrize("ordering", ["before", "same_second", "unreadable"])
def test_unblock_does_not_override_a_newer_or_ambiguous_pr(board, ordering):
    tid = kb.create_task(board, title="Existing task-owned PR", assignee="dev")
    kb.claim_task(board, tid)
    kb.block_task(board, tid, reason="Paused", kind="needs_input")
    assert kb.unblock_task(board, tid)
    kb.add_comment(board, tid, author="dev", body="Opened https://github.com/example/app/pull/172")
    with kb.write_txn(board):
        stamp = board.execute("SELECT created_at FROM task_comments WHERE task_id=?", (tid,)).fetchone()[0]
        event_time = {"before": stamp - 1, "same_second": stamp, "unreadable": "not-a-time"}[ordering]
        board.execute("UPDATE task_events SET created_at=? WHERE task_id=? AND kind='unblocked'", (event_time, tid))
    assert dispatch.check_respawn_guard(board, tid) == "active_pr"
    result = dispatch.dispatch_once(board, dry_run=True)
    assert dict(result.respawn_guarded)[tid] == "active_pr"
    assert not result.spawned


def test_scheduled_wake_keeps_task_owned_pr_guarded(board):
    tid = kb.create_task(board, title="Waiting for CI", assignee="dev")
    kb.claim_task(board, tid)
    kb.add_comment(board, tid, author="dev", body="Opened https://github.com/example/app/pull/173")
    assert kb.schedule_task(board, tid, until="2020-01-01T00:00:00Z")
    with kb.write_txn(board):
        board.execute("UPDATE task_comments SET created_at=created_at-10 WHERE task_id=?", (tid,))
    kb.recompute_ready(board)
    assert kb.get_task(board, tid).status == "ready"
    assert dispatch.check_respawn_guard(board, tid) == "active_pr"
    result = dispatch.dispatch_once(board, dry_run=True)
    assert dict(result.respawn_guarded)[tid] == "active_pr"
    assert not result.spawned


@pytest.mark.parametrize("payload", ['{"automatic":true}', '{"deadline":123}', '[]', 'invalid'])
def test_synthetic_or_unreadable_unblock_keeps_pr_guarded(board, payload):
    tid = kb.create_task(board, title="Existing PR", assignee="dev")
    kb.add_comment(board, tid, author="dev", body="Opened https://github.com/example/app/pull/174")
    with kb.write_txn(board):
        board.execute(
            "INSERT INTO task_events (task_id, kind, payload, created_at) "
            "SELECT task_id, 'unblocked', ?, created_at+1 FROM task_comments WHERE task_id=?",
            (payload, tid),
        )
    assert dispatch.check_respawn_guard(board, tid) == "active_pr"


def test_no_pr_skips_dependency_lookup(board):
    tid = kb.create_task(board, title="New task", assignee="dev")
    kb.add_comment(board, tid, author="dev", body="Still investigating")
    queries = []
    board.set_trace_callback(queries.append)
    try:
        assert dispatch.check_respawn_guard(board, tid) is None
    finally:
        board.set_trace_callback(None)
    assert not any("task_links" in query.lower() for query in queries)
