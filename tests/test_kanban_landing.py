"""Landing: ``done`` is a claim about a worktree, ``landed`` about the trunk.

A board opts in with ``trunk_branch``. Completion then rebases the card branch
onto the trunk, runs the board's gates on the merged result, fast-forwards the
trunk, and only then records ``landed``. A failing gate leaves the card ``done``
with a ``land_failed`` event, and the next worktree forks from the trunk — not
from whatever HEAD the anchor checkout happens to hold.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_workspace as kbw
from hermes_cli import kanban_land as kl

# The fixture builds a throwaway git repo under its own tmp HOME; the live-system
# guard's protected-checkout probe reads the real ~/.hermes manifest otherwise.
pytestmark = pytest.mark.live_system_guard_bypass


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
    _git(root, "init", "-b", "trunk")
    _git(root, "config", "user.email", "test@example.com")
    _git(root, "config", "user.name", "Test")
    (root / "README").write_text("base\n")
    _git(root, "add", ".")
    _git(root, "commit", "-m", "base")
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
    # Point the card at the concrete worktree (create_task anchored the repo root).
    kbw.set_workspace_path(conn, task_id, str(wt))
    conn.execute("UPDATE tasks SET branch_name = ? WHERE id = ?", (f"wt/{task_id}", task_id))
    conn.commit()
    return task_id


def test_completion_lands_the_branch(repo):
    kb.write_board_metadata(None, default_workdir=str(repo), trunk_branch="trunk")
    with kbc.connect_closing() as conn:
        task_id = _card(conn, repo)
        assert kb.complete_task(conn, task_id, summary="implemented", force=True)
        task = kb.get_task(conn, task_id)

    assert task.status == "landed"
    assert (repo / "feature.txt").read_text() == "feature\n"  # trunk advanced
    with kbc.connect_closing() as conn:
        payload = conn.execute(
            "SELECT payload FROM task_events WHERE task_id = ? AND kind = 'landed'",
            (task_id,),
        ).fetchone()["payload"]
    assert _git(repo, "rev-parse", "HEAD").stdout.strip() == __import__("json").loads(payload)["commit"]


def test_failing_gate_leaves_the_card_done_and_retry_lands(repo):
    kb.write_board_metadata(None, default_workdir=str(repo), trunk_branch="trunk",
                            land_gates=["false"])
    with kbc.connect_closing() as conn:
        task_id = _card(conn, repo)
        assert kb.complete_task(conn, task_id, summary="implemented", force=True)
        task = kb.get_task(conn, task_id)

        assert task.status == "done"
        assert not (repo / "feature.txt").exists()
        kinds = [row["kind"] for row in conn.execute(
            "SELECT kind FROM task_events WHERE task_id = ?", (task_id,)
        )]
        assert "land_failed" in kinds

        # Fix the gate, retry: the card is landable without re-running the agent.
        kb.write_board_metadata(None, land_gates=[])
        ok, detail = kl.land_task(conn, task_id)
        assert ok, detail
        assert kb.get_task(conn, task_id).status == "landed"
        assert (repo / "feature.txt").exists()


def test_rebase_when_trunk_moved(repo):
    """A card that forked before another card landed must be replayed, not merged stale."""
    kb.write_board_metadata(None, default_workdir=str(repo), trunk_branch="trunk")
    with kbc.connect_closing() as conn:
        first = _card(conn, repo, name="one")
        assert kb.complete_task(conn, first, summary="one", force=True)
        assert kb.get_task(conn, first).status == "landed"
        assert (repo / "one.txt").exists()

        # Second card forks from the OLD trunk tip, as a worker that started
        # before the first landing would have.
        base = _git(repo, "rev-parse", "HEAD~1").stdout.strip()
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

        assert kb.complete_task(conn, second, summary="two", force=True)
        assert kb.get_task(conn, second).status == "landed"
        assert (repo / "one.txt").exists() and (repo / "two.txt").exists()


def test_next_worktree_forks_from_the_trunk(repo, tmp_path):
    kb.write_board_metadata(None, default_workdir=str(repo), trunk_branch="trunk")
    with kbc.connect_closing() as conn:
        landed = _card(conn, repo)
        assert kb.complete_task(conn, landed, summary="implemented", force=True)

        # A task with no explicit path anchors <repo>/.worktrees/<id>.
        fresh = kb.create_task(
            conn, title="next", assignee="a", workspace_kind="worktree",
            workspace_path=str(repo), initial_status="running",
        )
        path = kbw.resolve_workspace(kb.get_task(conn, fresh))
    assert (Path(path) / "feature.txt").exists(), "new worktree must include landed work"


def test_board_without_trunk_keeps_done_terminal(repo):
    kb.write_board_metadata(None, default_workdir=str(repo))  # no trunk_branch
    with kbc.connect_closing() as conn:
        task_id = _card(conn, repo)
        assert kb.complete_task(conn, task_id, summary="implemented", force=True)
        assert kb.get_task(conn, task_id).status == "done"
    assert not (repo / "feature.txt").exists()


def test_pending_lists_only_worktree_done_cards(repo):
    kb.write_board_metadata(None, default_workdir=str(repo), trunk_branch="trunk")
    with kbc.connect_closing() as conn:
        task_id = _card(conn, repo)
        assert kb.complete_task(conn, task_id, summary="implemented", force=True)
        assert kl.pending_task_ids(conn) == []  # landed, nothing left
