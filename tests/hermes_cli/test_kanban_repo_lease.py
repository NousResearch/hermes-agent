"""One checkout, one writer: repo leases and the dirty-tree completion gate.

`max_in_progress` serialises workers, not the checkout. Two cards that name the
same repo share a working tree, so a card running beside another card's
uncommitted residue makes every "run it and report what it says" a fact about a
state no reviewer can reconstruct from the commit the card names. These tests
pin the three behaviours:

1. a second card on the same repo path WAITS, with a stated reason, until the
   first closes or its lease expires;
2. `complete_task` refuses a dirty checkout (naming the files) unless an
   explicit reason is recorded;
3. the shared checkout is clean at every dispatch boundary.
"""
from __future__ import annotations

import subprocess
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


def _git(repo: Path, *args: str) -> str:
    out = subprocess.run(
        ["git", "-C", str(repo), *args],
        check=True, capture_output=True, text=True, encoding="utf-8",
    )
    return out.stdout


def _init_repo(repo: Path) -> Path:
    repo.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "init", "-b", "main", str(repo)], check=True, capture_output=True, text=True)
    _git(repo, "config", "user.email", "kanban@example.com")
    _git(repo, "config", "user.name", "Kanban Test")
    (repo / "README.md").write_text("hello\n", encoding="utf-8")
    _git(repo, "add", "README.md")
    _git(repo, "commit", "-m", "init")
    return repo


def _porcelain(repo: Path) -> str:
    return _git(repo, "status", "--porcelain").strip()


def _dir_task(conn, title: str, repo: Path, *, assignee: str = "worker-a", kind: str = "dir") -> str:
    return kb.create_task(
        conn, title=title, assignee=assignee,
        workspace_kind=kind, workspace_path=str(repo),
    )


def _spawn(record: list):
    def spawn(task, workspace):
        record.append((task.id, str(workspace)))
        # No pid (implicit None): the crash sweep must not reclaim a live claim.
    return spawn


def test_second_card_waits_for_the_lease_and_says_why(kanban_home, all_assignees_spawnable, tmp_path):
    repo = _init_repo(tmp_path / "repo")
    with kbc.connect() as conn:
        first = _dir_task(conn, "land feature A", repo)
        second = _dir_task(conn, "land feature B", repo, assignee="worker-b")
        spawned: list = []

        res1 = kbd.dispatch_once(conn, spawn_fn=_spawn(spawned), max_in_progress=5)
        assert [tid for tid, _who, _ws in res1.spawned] == [first]
        assert _porcelain(repo) == ""

        # Second tick: the first card still owns the checkout. The second must
        # NOT start, must stay ready, and must carry the reason on its events.
        res2 = kbd.dispatch_once(conn, spawn_fn=_spawn(spawned), max_in_progress=5)
        assert res2.spawned == []
        assert [rid for rid, _path, _holder in res2.skipped_scope_wait] == [second]
        holder = res2.skipped_scope_wait[0][2]
        assert holder == first
        blocked = kb.get_task(conn, second)
        assert blocked is not None and blocked.status == "ready"
        waits = [e for e in kb.list_events(conn, second) if e.kind == "scope_wait"]
        assert waits, "waiting card must record why it is waiting"
        assert waits[-1].payload["holder"] == first
        assert _porcelain(repo) == ""

        # A third tick repeats the wait without duplicating the event.
        res3 = kbd.dispatch_once(conn, spawn_fn=_spawn(spawned), max_in_progress=5)
        assert [rid for rid, _p, _h in res3.skipped_scope_wait] == [second]
        waits_again = [e for e in kb.list_events(conn, second) if e.kind == "scope_wait"]
        assert len(waits_again) == len(waits)
        assert _porcelain(repo) == ""

        # Close the first card: the lease is released with its run, and the
        # second card starts on the NEXT dispatch with a clean tree.
        running = kb.get_task(conn, first)
        assert running is not None and running.current_run_id is not None
        assert kb.complete_task(
            conn, first, result="feature A committed",
            expected_run_id=running.current_run_id,
        )
        assert _porcelain(repo) == ""
        res4 = kbd.dispatch_once(conn, spawn_fn=_spawn(spawned), max_in_progress=5)
        assert [tid for tid, _who, _ws in res4.spawned] == [second]
        assert _porcelain(repo) == ""


def test_expired_lease_lets_the_next_card_start(kanban_home, all_assignees_spawnable, tmp_path):
    repo = _init_repo(tmp_path / "repo")
    with kbc.connect() as conn:
        first = _dir_task(conn, "slow card", repo)
        second = _dir_task(conn, "queued card", repo, assignee="worker-b")
        assert kb.claim_task(conn, first) is not None
        assert kb.claim_task(conn, second) is None  # refused, not queued elsewhere
        assert kb.write_scope_blocker(conn, second) is not None

        # Same reclaim machinery as a task claim: an expired lease is dead.
        with kb.write_txn(conn):
            conn.execute("UPDATE repo_leases SET expires_at = 1 WHERE task_id = ?", (first,))
        assert kb.write_scope_blocker(conn, second) is None
        assert kb.claim_task(conn, second) is not None


def test_worktree_cards_do_not_contend(kanban_home, tmp_path):
    repo = _init_repo(tmp_path / "repo")
    with kbc.connect() as conn:
        a = _dir_task(conn, "shared tree", repo)
        b = _dir_task(conn, "isolated worktree", repo, assignee="worker-b", kind="worktree")
        assert kb.repo_checkout_path(kb.get_task(conn, b)) is None
        assert kb.repo_checkout_path(kb.get_task(conn, a)) is not None


def test_complete_refuses_dirty_checkout_and_lists_files(kanban_home, tmp_path):
    repo = _init_repo(tmp_path / "repo")
    with kbc.connect() as conn:
        tid = _dir_task(conn, "unfinished work", repo)
        (repo / "README.md").write_text("half-edited\n", encoding="utf-8")
        (repo / "extra.txt").write_text("residue\n", encoding="utf-8")

        with pytest.raises(kb.DirtyCheckoutError) as excinfo:
            kb.complete_task(conn, tid, result="done")
        assert set(excinfo.value.files) == {"README.md", "extra.txt"}
        assert "README.md" in str(excinfo.value)
        # Refused = nothing changed.
        task = kb.get_task(conn, tid)
        assert task is not None and task.status == "ready"
        kinds = [e.kind for e in kb.list_events(conn, tid)]
        assert "completion_refused_dirty_checkout" in kinds

        # Commit the residue: the same completion now goes through.
        _git(repo, "add", "README.md", "extra.txt")
        _git(repo, "commit", "-m", "finish the work")
        assert kb.complete_task(conn, tid, result="done") is True
        assert kb.get_task(conn, tid).status == "done"


def test_complete_accepts_dirty_checkout_with_a_recorded_reason(kanban_home, tmp_path):
    repo = _init_repo(tmp_path / "repo")
    with kbc.connect() as conn:
        tid = _dir_task(conn, "residue must stay", repo)
        (repo / "scratch-notes.txt").write_text("keep me\n", encoding="utf-8")

        assert kb.complete_task(
            conn, tid, result="done",
            leave_dirty_reason="scratch notes are the operator's, not the deliverable",
        ) is True
        run = kb.latest_run(conn, tid)
        assert run is not None and run.metadata is not None
        leave_dirty = run.metadata.get("leave_dirty")
        assert leave_dirty and "scratch notes" in leave_dirty["reason"]
        assert "scratch-notes.txt" in leave_dirty["files"]
        assert "completed_with_dirty_checkout" in [e.kind for e in kb.list_events(conn, tid)]
