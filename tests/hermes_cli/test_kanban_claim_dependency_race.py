"""A dependency committed between ready selection and claim must hold the card.

The dispatcher selects ``ready`` rows, runs its gates, then claims. Another
writer (CLI ``link``, a dashboard reopen, or an older client writing the edge
directly) can commit a new unfinished parent inside that window. The claim
re-checks parents in its own write transaction, so no worker may start until
the new parent settles, and a duplicate unblock afterwards still starts the
card exactly once. Each race is forced deterministically: the independent
writer commits from a second SQLite connection inside the dispatcher's last
gate before the claim (or between a manual claimer's read and its claim).
"""
from __future__ import annotations

import threading
from pathlib import Path

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_dispatch as kbd


@pytest.fixture
def kanban_home(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    kb.init_db()
    return home


def _spawner(log: list[str]):
    lock = threading.Lock()

    def spawn(task, _workspace, board=None):
        with lock:
            log.append(task.id)
        return 4242

    return spawn


def _task(conn, task_id: str) -> kb.Task:
    task = kb.get_task(conn, task_id)
    assert task is not None
    return task


def _kinds(conn, task_id: str) -> list[str]:
    return [e.kind for e in kb.list_events(conn, task_id)]


def _link(writer, child: str) -> str:
    """CLI/tool/dashboard path: ``link_tasks`` (demotes the ready child)."""
    blocker = kb.create_task(writer, title="new blocker")
    kb.link_tasks(writer, blocker, child)
    return blocker


def _raw_edge(writer, child: str) -> str:
    """A writer that commits the edge without demoting the ready child."""
    blocker = kb.create_task(writer, title="raw blocker")
    with kb.write_txn(writer):
        writer.execute("UPDATE tasks SET status = 'todo' WHERE id = ?", (blocker,))
        writer.execute(
            "INSERT INTO task_links (parent_id, child_id) VALUES (?, ?)", (blocker, child),
        )
    return blocker


def _reopen(writer, child: str) -> str:
    """A done parent flipped back to todo without touching its ready child."""
    (parent,) = kb.parent_ids(writer, child)
    with kb.write_txn(writer):
        writer.execute(
            "UPDATE tasks SET status = 'todo', completed_at = NULL WHERE id = ?", (parent,),
        )
    return parent


def _ready_child(conn, mutation) -> str:
    if mutation is _reopen:
        parent = kb.create_task(conn, title="parent")
        assert kb.complete_task(conn, parent, result="ok")
        child = kb.create_task(conn, title="child", assignee="worker-a", parents=[parent])
        kb.recompute_ready(conn)
    else:
        child = kb.create_task(conn, title="child", assignee="worker-a")
    assert _task(conn, child).status == "ready"
    return child


def _settle(conn, blocker: str) -> None:
    kb.recompute_ready(conn)  # a raw writer leaves the child ready; claim demoted it
    with kb.write_txn(conn):
        conn.execute("UPDATE tasks SET status = 'ready' WHERE id = ?", (blocker,))
    assert kb.claim_task(conn, blocker, claimer="blocker-worker") is not None
    assert kb.complete_task(conn, blocker, result="ok")


@pytest.mark.parametrize("mutation", [_link, _raw_edge, _reopen], ids=["link", "raw_edge", "reopen"])
def test_dependency_committed_after_ready_selection_holds_dispatch(
    kanban_home, all_assignees_spawnable, monkeypatch, mutation,
):
    spawned: list[str] = []
    with kbc.connect() as conn:
        child = _ready_child(conn, mutation)
        real_guard = kbd.check_respawn_guard
        selected: list[str] = []
        blockers: list[str] = []

        def guard_then_commit_dependency(c, task_id, **kw):
            # The row is already selected as ready; this is the last gate before claim.
            reason = real_guard(c, task_id, **kw)
            if task_id == child and not blockers:
                selected.append(task_id)
                with kbc.connect() as writer:
                    blockers.append(mutation(writer, child))
            return reason

        monkeypatch.setattr(kbd, "check_respawn_guard", guard_then_commit_dependency)
        held = kbd.dispatch_once(conn, spawn_fn=_spawner(spawned))
        monkeypatch.setattr(kbd, "check_respawn_guard", real_guard)
        task = _task(conn, child)
        assert selected == [child], "the writer must commit after the dispatcher selected the row"
        assert spawned == [] and held.spawned == []
        assert (task.status, task.claim_lock) == ("todo", None)
        assert "claimed" not in _kinds(conn, child)
        assert kb.list_runs(conn, child) == []

        # Unsettled: further ticks still start nothing.
        assert kbd.dispatch_once(conn, spawn_fn=_spawner(spawned)).spawned == []
        assert spawned == []

        _settle(conn, blockers[0])
        kb.recompute_ready(conn)
        kbd.dispatch_once(conn, spawn_fn=_spawner(spawned))
        assert spawned == [child]
        assert _kinds(conn, child).count("claimed") == 1


def test_manual_claim_refuses_dependency_committed_after_it_read_the_card(kanban_home):
    with kbc.connect() as conn:
        child = kb.create_task(conn, title="child", assignee="worker-a")
        seen_ready = [t.id for t in kb.list_tasks(conn, status="ready")]
        assert child in seen_ready
        with kbc.connect() as writer:
            blocker = _raw_edge(writer, child)

        assert kb.claim_task(conn, child, claimer="operator") is None
        task = _task(conn, child)
        assert (task.status, task.claim_lock) == ("todo", None)
        kinds = _kinds(conn, child)
        assert "claim_rejected" in kinds and "claimed" not in kinds
        assert kb.list_runs(conn, child) == []
        assert kb.parent_ids(conn, child) == [blocker]


@pytest.mark.parametrize("racer", ["dispatch", "claim"])
def test_duplicate_unblock_starts_the_child_once(kanban_home, all_assignees_spawnable, racer):
    """Two writers unblock the same child, then two dispatchers (or two direct
    claimers, which skip the dispatch lock) race it: one owner, one run."""
    with kbc.connect() as conn:
        blocker = kb.create_task(conn, title="blocker")
        child = kb.create_task(conn, title="child", assignee="worker-a", parents=[blocker])
        assert _task(conn, child).status == "todo"
        assert kb.claim_task(conn, blocker, claimer="blocker-worker") is not None
        assert kb.complete_task(conn, blocker, result="ok")

    gate = threading.Barrier(2)
    spawned: list[str] = []
    owners: list[str] = []
    errors: list[BaseException] = []

    def unblock_then_start(name: str):
        try:
            with kbc.connect() as c:
                gate.wait(timeout=10)
                kb.recompute_ready(c)
                gate.wait(timeout=10)
                if racer == "dispatch":
                    kbd.dispatch_once(c, spawn_fn=_spawner(spawned))
                elif kb.claim_task(c, child, claimer=name, expect_assignee="worker-a"):
                    owners.append(name)
        except BaseException as exc:  # surfaced below
            errors.append(exc)

    threads = [threading.Thread(target=unblock_then_start, args=(f"w{i}",)) for i in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=30)
    assert not errors and not any(t.is_alive() for t in threads)

    with kbc.connect() as conn:
        kinds = _kinds(conn, child)
        assert len(spawned if racer == "dispatch" else owners) == 1
        assert kinds.count("promoted") == 1
        assert kinds.count("claimed") == 1
        assert len(kb.list_runs(conn, child)) == 1
