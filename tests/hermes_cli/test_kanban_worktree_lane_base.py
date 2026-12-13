"""A dispatched lane must be cut from the remote default branch, not from the
branch the SHARED checkout happens to have checked out.

The defect this pins: ``_ensure_git_worktree`` ran
``git worktree add -b <branch> <path> HEAD`` in the board's ``default_workdir``
-- the shared checkout. ``HEAD`` there is whatever branch a human or another
lane last checked out, so a lane started on that branch's tip: it inherited the
other lane's unmerged commits, and it could sit arbitrarily far behind the
default branch. Measured 2026-12-04: lane ``t_27ece4f7`` started at
``367c67dab8`` (another lane's branch tip), carrying 19 foreign commits and 22
commits behind ``origin/main``.

These tests exercise the REAL resolver and the REAL ``git worktree add`` against
a local bare "remote", so the shared checkout can be parked on a feature branch
exactly as it was in production.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_workspace as kbw
from hermes_cli import kanban_worktree_base as kwbase


def _run(args, cwd) -> subprocess.CompletedProcess:
    return subprocess.run(args, cwd=cwd, capture_output=True, text=True, timeout=60, check=False)


def _commit(repo: Path, name: str, msg: str) -> str:
    (repo / name).write_text(msg + "\n", encoding="utf-8")
    _run(["git", "add", "."], repo)
    _run(
        [
            "git", "-c", "user.name=T", "-c", "user.email=t@t.com",
            "-c", "commit.gpgsign=false", "commit", "-m", msg,
        ],
        repo,
    )
    return _run(["git", "rev-parse", "HEAD"], repo).stdout.strip()


def _rev(repo: Path, ref: str) -> str:
    return _run(["git", "rev-parse", ref], repo).stdout.strip()


@pytest.fixture
def kanban_home(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    kb.init_db()
    return home


@pytest.fixture
def lane_world(tmp_path):
    """A bare remote, a shared checkout parked on ANOTHER lane's branch.

    Mirrors the production shape: ``origin/main`` advanced while the shared
    checkout sat on ``fix/other-lane`` carrying an unmerged foreign commit.
    Returns the paths + the SHAs a correct cut must (and must not) match.
    """
    remote = tmp_path / "remote.git"
    seed = tmp_path / "seed"
    seed.mkdir()
    _run(["git", "init", "-b", "main"], seed)
    _run(["git", "config", "user.email", "t@t.com"], seed)
    _run(["git", "config", "user.name", "T"], seed)
    _commit(seed, "README.md", "base")
    _run(["git", "init", "--bare", str(remote)], tmp_path)
    _run(["git", "remote", "add", "origin", str(remote)], seed)
    _run(["git", "push", "origin", "main"], seed)
    _run(["git", "symbolic-ref", "HEAD", "refs/heads/main"], remote)

    shared = tmp_path / "shared"
    _run(["git", "clone", str(remote), str(shared)], tmp_path)
    _run(["git", "config", "user.email", "t@t.com"], shared)
    _run(["git", "config", "user.name", "T"], shared)

    # ANOTHER LANE's branch, unmerged, checked out in the shared clone.
    _run(["git", "checkout", "-b", "fix/other-lane"], shared)
    foreign_sha = _commit(shared, "foreign.txt", "another lane's unmerged work")

    # Meanwhile main moves on (a merge that happened after the clone).
    _run(["git", "checkout", "main"], seed)
    main_sha = _commit(seed, "landed.txt", "landed on main")
    _run(["git", "push", "origin", "main"], seed)

    # Park the shared checkout back on the foreign branch -- the production state.
    _run(["git", "checkout", "fix/other-lane"], shared)
    assert _rev(shared, "HEAD") == foreign_sha
    return {
        "remote": remote,
        "shared": shared,
        "foreign_sha": foreign_sha,
        "main_sha": main_sha,
    }


class TestResolveLaneBase:
    def test_cut_from_remote_default_not_shared_checkout_head(self, lane_world):
        """The named defect: the shared checkout's branch must not be the base."""
        base = kwbase.resolve_lane_base(lane_world["shared"])

        assert base.source == kwbase.SOURCE_REMOTE_DEFAULT
        assert base.ref == "origin/main"
        assert base.sha == lane_world["main_sha"]
        # And emphatically NOT the branch the shared checkout sits on.
        assert base.sha != lane_world["foreign_sha"]
        assert base.is_default
        assert base.warnings == ()

    def test_declared_base_wins_and_is_marked(self, lane_world):
        """Stacking is opt-in: an explicitly declared ref is used and labelled."""
        base = kwbase.resolve_lane_base(lane_world["shared"], declared="fix/other-lane")

        assert base.source == kwbase.SOURCE_DECLARED
        assert base.ref == "fix/other-lane"
        assert base.sha == lane_world["foreign_sha"]
        assert not base.is_default
        # A declared ref that also carries the checkout's HEAD must say so.
        assert any("SHARED checkout's current branch" in w for w in base.warnings)

    def test_unresolvable_declared_ref_falls_back_with_warning(self, lane_world):
        base = kwbase.resolve_lane_base(lane_world["shared"], declared="refs/heads/does-not-exist")

        assert base.source == kwbase.SOURCE_REMOTE_DEFAULT
        assert any("does not resolve" in w for w in base.warnings)

    def test_no_remote_falls_back_to_head_loudly(self, tmp_path):
        """Offline / no remote is allowed, but never silent."""
        repo = tmp_path / "lonely"
        repo.mkdir()
        _run(["git", "init", "-b", "main"], repo)
        _run(["git", "config", "user.email", "t@t.com"], repo)
        _run(["git", "config", "user.name", "T"], repo)
        _commit(repo, "README.md", "only commit")

        base = kwbase.resolve_lane_base(repo)

        assert base.source == kwbase.SOURCE_LOCAL_HEAD
        assert base.ref == "HEAD"
        assert not base.is_default
        assert any("NO REMOTE DEFAULT BASE" in w for w in base.warnings)


class TestMaterializedLaneWorktree:
    def test_fresh_lane_starts_on_origin_main(self, lane_world):
        """Acceptance: origin/main is an ancestor, 0 commits behind, at spawn."""
        repo = lane_world["shared"]
        target = repo / ".worktrees" / "t_lane"

        base = kbw._ensure_git_worktree(repo, target, "wt/t_lane")

        assert base.source == kwbase.SOURCE_REMOTE_DEFAULT
        assert _rev(target, "HEAD") == lane_world["main_sha"]
        # The two commands the card names, run inside the materialized lane.
        assert _run(["git", "merge-base", "--is-ancestor", "origin/main", "HEAD"], target).returncode == 0
        assert _run(["git", "rev-list", "--count", "HEAD..origin/main"], target).stdout.strip() == "0"
        # The foreign lane's commit must not be reachable from the new branch.
        assert base.sha != lane_world["foreign_sha"]

    def test_existing_branch_keeps_its_own_base(self, lane_world):
        """A pre-created branch is explicit stacking and must not be re-rooted."""
        repo = lane_world["shared"]
        _run(["git", "branch", "wt/pinned", lane_world["foreign_sha"]], repo)
        target = repo / ".worktrees" / "t_pinned"

        base = kbw._ensure_git_worktree(repo, target, "wt/pinned")

        assert base.source == kwbase.SOURCE_EXISTING_BRANCH
        assert _rev(target, "HEAD") == lane_world["foreign_sha"]


class TestRecordedOnTheCard:
    def test_base_is_recorded_in_run_metadata_and_events(self, kanban_home, lane_world):
        """Acceptance: the base branch/commit is on the card before the worker runs."""
        repo = lane_world["shared"]
        base = kwbase.resolve_lane_base(repo, declared="fix/other-lane")

        with kbc.connect() as conn:
            tid = kb.create_task(conn, title="lane", workspace_kind="worktree")
            kb.claim_task(conn, tid)
            task = kb.get_task(conn, tid)
            kwbase.record_lane_base(conn, tid, task.current_run_id, base)

            event = conn.execute(
                "SELECT payload FROM task_events WHERE task_id = ? AND kind = 'workspace_base'",
                (tid,),
            ).fetchone()
            assert event is not None
            comments = conn.execute(
                "SELECT author, body FROM task_comments WHERE task_id = ?", (tid,)
            ).fetchall()
            run_meta = conn.execute(
                "SELECT metadata FROM task_runs WHERE id = ?", (task.current_run_id,)
            ).fetchone()["metadata"]
            context = kb.build_worker_context(conn, tid)

        # The durable card record: run metadata carries the machine-readable base.
        assert base.sha in run_meta
        assert '"base_ref"' in run_meta and '"base_sha"' in run_meta

        # Worker-visible: the warning is a comment AND in the spawn context.
        assert any(c["author"] == "dispatcher" for c in comments)
        assert "Base:" in context
        assert "BASE WARNING" in context

    def test_clean_default_base_is_silent(self, kanban_home, lane_world):
        """A correctly cut lane must not spam the card or the worker."""
        repo = lane_world["shared"]
        base = kwbase.resolve_lane_base(repo)

        with kbc.connect() as conn:
            tid = kb.create_task(conn, title="lane", workspace_kind="worktree")
            kb.claim_task(conn, tid)
            task = kb.get_task(conn, tid)
            kwbase.record_lane_base(conn, tid, task.current_run_id, base)
            comments = conn.execute(
                "SELECT author FROM task_comments WHERE task_id = ?", (tid,)
            ).fetchall()
            context = kb.build_worker_context(conn, tid)

        assert comments == []
        assert "Base:     origin/main" in context
        assert "BASE WARNING" not in context
