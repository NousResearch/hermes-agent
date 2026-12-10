"""Landing: ``done`` is a claim about a worktree, ``landed`` about the trunk.

A board opts in with ``trunk_branch``. Completion leaves the card ``done`` and
its worktree intact; the dispatcher's background pass rebases onto the trunk,
runs the board's gates, fast-forwards, and records ``landed``. A failing gate
leaves the card ``done`` with a usable retry path, and the next worktree forks
from the trunk — not from whatever HEAD the anchor checkout happens to hold.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_workspace as kbw
from hermes_cli import kanban_land as kl


def _git(cwd, *args):
    return subprocess.run(
        ["git", "-C", str(cwd), *args], check=True, capture_output=True, text=True,
    )


@pytest.fixture
def repo(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    # kanban_home() resolves through HERMES_KANBAN_HOME / the default root, not
    # HERMES_HOME — without this the fixture reads and writes the real board.
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("HERMES_KANBAN_HOME", str(home))
    for key in ("HERMES_KANBAN_BOARD", "HERMES_KANBAN_DB", "HERMES_KANBAN_TASK"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    kb.init_db()
    root = tmp_path / "repo"
    root.mkdir()
    _git(root, "init", "-b", "work")
    _git(root, "config", "user.email", "test@example.com")
    _git(root, "config", "user.name", "Test")
    (root / "README").write_text("base\n")
    _git(root, "add", ".")
    _git(root, "commit", "-m", "base")
    # The trunk exists but is deliberately not checked out in the main worktree;
    # landing should create the dedicated .trunk worktree.
    _git(root, "branch", "trunk")
    return root


def _worktree_with_commit(repo: Path, task_id: str, name: str = "feature") -> Path:
    wt = repo / ".worktrees" / task_id
    _git(repo, "worktree", "add", "-b", f"wt/{task_id}", str(wt), "trunk")
    (wt / f"{name}.txt").write_text(f"{name}\n")
    _git(wt, "add", ".")
    _git(wt, "commit", "-m", name)
    return wt


def _card(conn, repo: Path, *, name: str = "feature"):
    task_id = kb.create_task(
        conn, title="card", assignee="a", workspace_kind="worktree",
        workspace_path=str(repo), branch_name=None, initial_status="running",
    )
    wt = _worktree_with_commit(repo, task_id, name)
    kbw.set_workspace_path(conn, task_id, str(wt))
    conn.execute("UPDATE tasks SET branch_name = ? WHERE id = ?", (f"wt/{task_id}", task_id))
    conn.commit()
    return task_id


def _complete(conn, task_id: str):
    assert kb.complete_task(conn, task_id, summary="implemented", force=True)


def _task(conn, task_id: str):
    task = kb.get_task(conn, task_id)
    assert task is not None
    return task


def test_completion_leaves_done_until_the_landing_pass(repo):
    kb.write_board_metadata(None, default_workdir=str(repo), trunk_branch="trunk")
    with kbc.connect_closing() as conn:
        task_id = _card(conn, repo)
        _complete(conn, task_id)
        assert _task(conn, task_id).status == "done"

        pending = kl.landing_pass(conn)
        assert pending == [task_id]
        assert _task(conn, task_id).status == "done"

        results = kl.land_pending(conn)
        assert results and results[0][0] == task_id and results[0][1]

        assert _task(conn, task_id).status == "landed"

    assert (repo / ".worktrees" / ".trunk" / "feature.txt").read_text() == "feature\n"
    assert (repo / ".worktrees" / ".trunk").is_dir()


def test_failing_gate_preserves_the_retry_worktree(repo):
    kb.write_board_metadata(None, default_workdir=str(repo), trunk_branch="trunk",
                            land_gates=["false"])
    with kbc.connect_closing() as conn:
        task_id = _card(conn, repo)
        _complete(conn, task_id)
        results = kl.land_pending(conn)
        assert results and not results[0][1]
        task = kb.get_task(conn, task_id)
        assert task.status == "done"
        wt = Path(task.workspace_path)
        assert wt.is_dir() and (wt / "feature.txt").exists()
        kinds = [row["kind"] for row in conn.execute(
            "SELECT kind FROM task_events WHERE task_id = ?", (task_id,)
        )]
        assert "land_failed" in kinds

        # The advertised retry still has a workspace and branch.
        kb.write_board_metadata(None, land_gates=[])
        ok, detail = kl.land_task(conn, task_id)
        assert ok, detail
        assert _task(conn, task_id).status == "landed"


def test_rebase_when_trunk_moved(repo):
    kb.write_board_metadata(None, default_workdir=str(repo), trunk_branch="trunk")
    with kbc.connect_closing() as conn:
        first = _card(conn, repo, name="one")
        _complete(conn, first)
        assert kl.land_pending(conn)[0][1]

        base = _git(repo, "rev-parse", "trunk~1").stdout.strip()
        second = kb.create_task(
            conn, title="card2", assignee="a", workspace_kind="worktree",
            workspace_path=str(repo), initial_status="running",
        )
        wt2 = repo / ".worktrees" / second
        _git(repo, "worktree", "add", "-b", f"wt/{second}", str(wt2), base)
        (wt2 / "two.txt").write_text("two\n")
        _git(wt2, "add", ".")
        _git(wt2, "commit", "-m", "two")
        kbw.set_workspace_path(conn, second, str(wt2))
        conn.execute("UPDATE tasks SET branch_name = ? WHERE id = ?", (f"wt/{second}", second))
        conn.commit()

        _complete(conn, second)
        assert kl.land_pending(conn)[0][1]
        assert _task(conn, second).status == "landed"
        trunk = repo / ".worktrees" / ".trunk"
        assert (trunk / "one.txt").exists() and (trunk / "two.txt").exists()


def test_next_worktree_forks_from_the_trunk(repo):
    kb.write_board_metadata(None, default_workdir=str(repo), trunk_branch="trunk")
    with kbc.connect_closing() as conn:
        landed = _card(conn, repo)
        _complete(conn, landed)
        assert kl.land_pending(conn)[0][1]

        fresh = kb.create_task(
            conn, title="next", assignee="a", workspace_kind="worktree",
            workspace_path=str(repo), initial_status="running",
        )
        path = kbw.resolve_workspace(kb.get_task(conn, fresh))
    assert (Path(path) / "feature.txt").exists(), "new worktree must include landed work"


def test_board_without_trunk_keeps_done_terminal(repo):
    kb.write_board_metadata(None, default_workdir=str(repo))
    with kbc.connect_closing() as conn:
        task_id = _card(conn, repo)
        _complete(conn, task_id)
        assert _task(conn, task_id).status == "done"
        assert kl.pending_task_ids(conn) == []
    assert not (repo / ".worktrees" / ".trunk" / "feature.txt").exists()


def test_completion_before_trunk_adoption_is_not_landed(repo):
    kb.write_board_metadata(None, default_workdir=str(repo))
    with kbc.connect_closing() as conn:
        old = _card(conn, repo, name="old")
        _complete(conn, old)
        assert _task(conn, old).status == "done"
        conn.execute("UPDATE tasks SET completed_at = completed_at - 10 WHERE id = ?", (old,))
        conn.commit()

        kb.write_board_metadata(None, trunk_branch="trunk")
        assert kl.pending_task_ids(conn) == []
        assert not kl.land_task(conn, old)[0]

        new = _card(conn, repo, name="new")
        _complete(conn, new)
        conn.execute("UPDATE tasks SET completed_at = completed_at + 10 WHERE id = ?", (new,))
        conn.commit()
        assert kl.pending_task_ids(conn) == [new]
        assert kl.land_pending(conn)[0][1]
    assert (repo / ".worktrees" / ".trunk" / "new.txt").exists()


def test_done_but_unlanded_parent_does_not_satisfy_claim(repo):
    kb.write_board_metadata(None, default_workdir=str(repo), trunk_branch="trunk")
    with kbc.connect_closing() as conn:
        parent = _card(conn, repo)
        _complete(conn, parent)
        child = kb.create_task(conn, title="child", assignee="a", initial_status="running")
        conn.execute("UPDATE tasks SET status = 'ready' WHERE id = ?", (child,))
        conn.commit()
        kb.link_tasks(conn, parent, child)
        assert not kb._parents_satisfied(conn, child)
        assert kb.unsatisfied_parents(conn, child) == [(parent, "done")]
        assert not kb.claim_task(conn, child)
        assert kl.land_pending(conn)[0][1]
        assert kb._parents_satisfied(conn, child)
        assert kb.unsatisfied_parents(conn, child) == []


def test_untracked_worker_artifacts_do_not_block_landing(repo):
    kb.write_board_metadata(None, default_workdir=str(repo), trunk_branch="trunk")
    with kbc.connect_closing() as conn:
        task_id = _card(conn, repo)
        (Path(_task(conn, task_id).workspace_path) / "notes.txt").write_text("scratch\n")
        _complete(conn, task_id)
        assert kl.land_pending(conn)[0][1]
    assert (repo / ".worktrees" / ".trunk" / "feature.txt").exists()
    assert not (repo / ".worktrees" / ".trunk" / "notes.txt").exists()


def test_remote_completion_contract_is_skipped(repo):
    kb.write_board_metadata(None, default_workdir=str(repo), trunk_branch="trunk")
    with kbc.connect_closing() as conn:
        task_id = _card(conn, repo)
        _complete(conn, task_id)
        conn.execute("UPDATE tasks SET completion_contract = ? WHERE id = ?", ("owner/repo", task_id))
        conn.commit()
        assert kl.pending_task_ids(conn) == []
        assert not kl.land_task(conn, task_id)[0]
    assert not (repo / ".worktrees" / ".trunk" / "feature.txt").exists()


def test_landing_pass_never_runs_gates_on_the_dispatcher_thread(repo, monkeypatch):
    kb.write_board_metadata(None, default_workdir=str(repo), trunk_branch="trunk")
    called = []
    monkeypatch.setattr(kl, "schedule_landing_pass", lambda board=None: called.append(board) or True)
    with kbc.connect_closing() as conn:
        task_id = _card(conn, repo)
        _complete(conn, task_id)
        assert kl.landing_pass(conn) == [task_id]
        assert called == [None]


def test_landing_workers_are_profile_scoped(repo, monkeypatch):
    import agent.memory_provider as mp

    started = []

    class _FakeThread:
        def is_alive(self):
            return True

        def start(self):
            started.append(True)

    monkeypatch.setattr(mp, "spawn_context_thread", lambda target, *, args, name: _FakeThread())
    monkeypatch.setattr(kl, "hermes_home_key", lambda: "home-a")
    kl._LANDING_WORKERS.clear()
    try:
        assert kl.schedule_landing_pass("demo")
        assert not kl.schedule_landing_pass("demo")
        monkeypatch.setattr(kl, "hermes_home_key", lambda: "home-b")
        assert kl.schedule_landing_pass("demo")
        assert len(started) == 2
    finally:
        kl._LANDING_WORKERS.clear()


def test_trunk_checkout_lives_under_the_main_repo(repo):
    with kbc.connect_closing() as conn:
        task_id = _card(conn, repo)
        assert _task(conn, task_id).workspace_path
    target, why = kl._trunk_checkout(repo, "trunk")
    assert target is not None, why
    assert target == repo / ".worktrees" / ".trunk"
    assert kl._trunk_checkout(repo / ".worktrees" / task_id, "trunk")[0] == target


def test_already_landed_is_idempotent(repo):
    kb.write_board_metadata(None, default_workdir=str(repo), trunk_branch="trunk")
    with kbc.connect_closing() as conn:
        task_id = _card(conn, repo)
        _complete(conn, task_id)
        assert kl.land_pending(conn)[0][1]
        ok, detail = kl.land_task(conn, task_id)
        assert ok and detail == "already landed"
