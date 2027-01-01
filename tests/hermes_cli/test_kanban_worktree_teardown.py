"""Tests for worktree workspace teardown at task completion/archive.

Covers the ownership gap where kanban ``worktree`` workspaces were never
reaped by anything: ``_cleanup_workspace`` preserved them by design, the CLI
startup pruner explicitly skips ``t_*`` worktrees ("dispatcher-driven
lifecycle"), and ``kanban gc`` only swept scratch. A completed or archived
task's linked worktree is now removed when — and only when — it provably
holds no work: clean working tree and every commit reachable from a
remote-tracking ref. Any doubt preserves the worktree.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_workspace as kbw
from hermes_cli import kanban_db_connect as kbc


def _git(*args: str, cwd: str | None = None) -> str:
    result = subprocess.run(
        ["git", *args],
        cwd=cwd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=60,
        check=False,
    )
    assert result.returncode == 0, f"git {' '.join(args)} failed: {result.stderr}"
    return result.stdout


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def kanban_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    kb.init_db()
    return home


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    """A project repo with a remote whose history is fully pushed."""
    origin = tmp_path / "origin.git"
    _git("init", "--bare", str(origin))
    project = tmp_path / "project"
    _git("clone", str(origin), str(project))
    _git("-C", str(project), "config", "user.email", "t@example.com")
    _git("-C", str(project), "config", "user.name", "t")
    (project / "README.md").write_text("hello\n", encoding="utf-8")
    _git("-C", str(project), "add", "README.md")
    _git("-C", str(project), "commit", "-m", "init")
    _git("-C", str(project), "push", "origin", "HEAD")
    return project


def _make_worktree(repo: Path, task_id: str, branch: str | None = None) -> Path:
    target = repo / ".worktrees" / task_id
    kbw._ensure_git_worktree(repo, target, branch or f"wt/{task_id}")
    return target


def _branch_exists(repo: Path, branch: str) -> bool:
    out = _git("-C", str(repo), "branch", "--list", branch)
    return bool(out.strip())


# ---------------------------------------------------------------------------
# _cleanup_worktree_workspace unit behavior
# ---------------------------------------------------------------------------


def test_cleanup_leaves_a_worktree_cwd_before_removal(
    repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Windows cannot remove a worktree that is the process's current directory."""
    wt = _make_worktree(repo, "t_cwd112425")
    real_git = kbw._git

    def windows_git(repo_root: Path, *args: str, timeout: int) -> subprocess.CompletedProcess:
        if args[:2] == ("worktree", "remove") and Path.cwd().is_relative_to(wt):
            return subprocess.CompletedProcess(
                ["git", *args], 1, stderr="Permission denied: current directory"
            )
        return real_git(repo_root, *args, timeout=timeout)

    monkeypatch.setattr(kbw, "_git", windows_git)
    monkeypatch.chdir(wt)
    kbw._cleanup_worktree_workspace("t_cwd112425", str(wt))

    assert Path.cwd() == repo
    assert not wt.exists()


def test_cleanup_proceeds_when_cwd_was_deleted(
    repo: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Deferred parent cleanup (#33774) runs after the child's scratch cwd was
    rmtree'd; a dead cwd must not preserve a clean, pushed worktree."""
    wt = _make_worktree(repo, "t_deadcwd113073")
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    monkeypatch.chdir(scratch)
    scratch.rmdir()

    kbw._cleanup_worktree_workspace("t_deadcwd113073", str(wt))

    assert not wt.exists()
    assert not _branch_exists(repo, "wt/t_deadcwd113073")


def test_cleanup_retries_worktree_removal_once(
    repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A brief Windows directory-handle delay gets one safe retry."""
    wt = _make_worktree(repo, "t_retry112425")
    real_git = kbw._git
    attempts = 0

    def delayed_remove(repo_root: Path, *args: str, timeout: int) -> subprocess.CompletedProcess:
        nonlocal attempts
        if args[:2] == ("worktree", "remove"):
            attempts += 1
            if attempts == 1:
                return subprocess.CompletedProcess(
                    ["git", *args], 1, stderr="Permission denied: handle pending"
                )
        return real_git(repo_root, *args, timeout=timeout)

    monkeypatch.setattr(kbw, "_git", delayed_remove)
    monkeypatch.setattr(kbw.time, "sleep", lambda _delay: None)
    kbw._cleanup_worktree_workspace("t_retry112425", str(wt))

    assert attempts == 2
    assert not wt.exists()


def test_unpushed_commits_preserved(repo: Path) -> None:
    wt = _make_worktree(repo, "t_cccc3333")
    (wt / "work.txt").write_text("committed but not pushed\n", encoding="utf-8")
    _git("-C", str(wt), "add", "work.txt")
    _git("-C", str(wt), "commit", "-m", "local work")
    kbw._cleanup_worktree_workspace("t_cccc3333", str(wt))
    assert wt.is_dir()


def test_custom_branch_survives_worktree_removal(repo: Path) -> None:
    wt = _make_worktree(repo, "t_dddd4444", branch="feature/custom")
    kbw._cleanup_worktree_workspace("t_dddd4444", str(wt), "feature/custom")
    assert not wt.exists()
    # only auto-generated wt/* branches are deleted
    assert _branch_exists(repo, "feature/custom")


def test_main_checkout_never_removed(repo: Path) -> None:
    kbw._cleanup_worktree_workspace("t_eeee5555", str(repo))
    assert repo.is_dir()
    assert (repo / "README.md").exists()


def test_non_git_dir_preserved(tmp_path: Path) -> None:
    plain = tmp_path / "not-a-worktree"
    plain.mkdir()
    kbw._cleanup_worktree_workspace("t_ffff6666", str(plain))
    assert plain.is_dir()


def test_tree_dirtied_between_check_and_removal_preserved(
    repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """TOCTOU: a tree that becomes dirty after the pre-check is NOT removed.

    Simulates the race by making the pre-check see a clean tree while the
    tree is actually dirty when ``git worktree remove`` runs. Without
    ``--force``, git's own dirty guard re-verifies at removal time and the
    removal fails safe.
    """
    import cli

    wt = _make_worktree(repo, "t_gggg7777")
    (wt / "late-wip.txt").write_text("dirtied after the check\n", encoding="utf-8")
    # Pre-check lies (as if the file appeared just after it ran) — real git
    # must still refuse the removal.
    from hermes_cli import worktree_ops

    monkeypatch.setattr(worktree_ops, "_worktree_is_dirty", lambda _p, *_a, **_k: False)
    kbw._cleanup_worktree_workspace("t_gggg7777", str(wt))
    assert wt.is_dir()
    assert (wt / "late-wip.txt").exists()


# ---------------------------------------------------------------------------
# Lifecycle integration: complete / archive / deferred parents
# ---------------------------------------------------------------------------


def _worktree_task(conn, repo: Path, title: str = "wt-task") -> tuple[str, Path]:
    tid = kb.create_task(conn, title=title, assignee="worker")
    wt = _make_worktree(repo, tid)
    with kb.write_txn(conn):
        conn.execute(
            "UPDATE tasks SET workspace_kind='worktree', workspace_path=?, "
            "branch_name=? WHERE id=?",
            (str(wt), f"wt/{tid}", tid),
        )
    return tid, wt


def test_complete_task_reaps_clean_worktree(kanban_home: Path, repo: Path) -> None:
    with kbc.connect_closing() as conn:
        tid, wt = _worktree_task(conn, repo)
        with kb.write_txn(conn):
            conn.execute("UPDATE tasks SET status='ready' WHERE id=?", (tid,))
        assert kb.claim_task(conn, tid, claimer="worker") is not None
        assert kb.complete_task(conn, tid, summary="done")
    assert not wt.exists()
    assert not _branch_exists(repo, f"wt/{tid}")


def test_complete_task_preserves_dirty_worktree(kanban_home: Path, repo: Path) -> None:
    with kbc.connect_closing() as conn:
        tid, wt = _worktree_task(conn, repo)
        (wt / "wip.txt").write_text("unsaved\n", encoding="utf-8")
        with kb.write_txn(conn):
            conn.execute("UPDATE tasks SET status='ready' WHERE id=?", (tid,))
        assert kb.claim_task(conn, tid, claimer="worker") is not None
        assert kb.complete_task(conn, tid, summary="done")
    assert wt.is_dir()
    assert (wt / "wip.txt").exists()


@pytest.mark.parametrize("nested", ["subagent", "ignored_clone"])
def test_complete_task_keeps_nested_repository_work_until_it_is_gone(
    kanban_home: Path, repo: Path, nested: str
) -> None:
    """``git status`` skips ignored paths, so a task tree holding a subagent's kept worktree
    (or any repository in an ignored directory) read as clean and completion deleted both."""
    from agent.subagents.worktree import create_subagent_worktree, finalize_subagent_worktree
    from hermes_cli.worktree_ops import _prune_stale_worktrees

    (kanban_home / "config.yaml").write_text("worktrees:\n  archive_dirty: false\n", encoding="utf-8")
    (repo / ".gitignore").write_text(".worktrees/\n", encoding="utf-8")
    _git("-C", str(repo), "add", ".gitignore")
    _git("-C", str(repo), "commit", "-m", "ignore")
    _git("-C", str(repo), "push", "origin", "HEAD")
    with kbc.connect_closing() as conn:
        tid, wt = _worktree_task(conn, repo)
        if nested == "subagent":
            info = create_subagent_worktree(str(wt), "sa1")
            assert info is not None
            inner = Path(info["path"])
        else:
            inner = wt / ".worktrees" / "tool"
            _git("init", str(inner))
        work = inner / "README.md"
        work.write_text("only copy\n", encoding="utf-8")
        if nested == "subagent":
            assert finalize_subagent_worktree(info)["pruned"] is False
        with kb.write_txn(conn):
            conn.execute("UPDATE tasks SET status='ready' WHERE id=?", (tid,))
        assert kb.claim_task(conn, tid, claimer="worker") is not None
        assert kb.complete_task(conn, tid, summary="done")
        for root in (repo, wt):
            _prune_stale_worktrees(str(root))
        assert work.read_text(encoding="utf-8") == "only copy\n"

        # Nothing left to lose: the ordinary archive cleanup reclaims the task tree.
        if nested == "subagent":
            _git("-C", str(wt), "worktree", "remove", "--force", str(inner))
        else:
            shutil.rmtree(inner)
        assert kb.archive_task(conn, tid)
    assert not wt.exists()


def test_archive_task_reaps_clean_worktree(kanban_home: Path, repo: Path) -> None:
    with kbc.connect_closing() as conn:
        tid, wt = _worktree_task(conn, repo)
        assert kb.archive_task(conn, tid)
    assert not wt.exists()


def test_parent_worktree_deferred_until_children_done(
    kanban_home: Path, repo: Path
) -> None:
    with kbc.connect_closing() as conn:
        parent, parent_wt = _worktree_task(conn, repo, title="parent")
        child = kb.create_task(conn, title="child", assignee="worker")
        kb.link_tasks(conn, parent, child)

        with kb.write_txn(conn):
            conn.execute("UPDATE tasks SET status='ready' WHERE id=?", (parent,))
        assert kb.claim_task(conn, parent, claimer="worker") is not None
        assert kb.complete_task(conn, parent, summary="parent done")
        # child still active -> parent worktree must survive for handoff
        assert parent_wt.is_dir()

        with kb.write_txn(conn):
            conn.execute("UPDATE tasks SET status='ready' WHERE id=?", (child,))
        assert kb.claim_task(conn, child, claimer="worker") is not None
        assert kb.complete_task(conn, child, summary="child done")
    # last child terminal -> deferred parent worktree reaped
    assert not parent_wt.exists()


def _running_scratch_parent(conn, title: str = "parent") -> tuple[str, Path]:
    tid = kb.create_task(conn, title=title)
    assert kb.claim_task(conn, tid) is not None  # -> running
    ws = Path(kbw.resolve_workspace(kb.get_task(conn, tid)))
    kbw.set_workspace_path(conn, tid, ws)
    return tid, ws


@pytest.mark.parametrize("live_status", ["running", "blocked", "review"])
def test_live_parent_scratch_survives_last_child_archived(
    kanban_home: Path, live_status: str
) -> None:
    """#133501: the deferred sweep must not reap a still-live parent's scratch.

    ``_try_cleanup_parent_workspaces`` (#33774) exists for a parent that is
    already terminal while children still need its handoff files. A parent
    still running/blocked/review owns its workspace until its own terminal
    transition, so archiving its last active child must not delete it.
    """
    with kbc.connect_closing() as conn:
        parent, ws = _running_scratch_parent(conn)
        (ws / "work.txt").write_text("in progress", encoding="utf-8")
        child = kb.create_task(conn, title="probe")
        kb.link_tasks(conn, parent, child)
        if live_status == "blocked":
            assert kb.block_task(conn, parent, reason="waiting")
        elif live_status == "review":
            assert kb.request_review(conn, parent, summary="please review", force=True)
        assert kb.archive_task(conn, child)
        assert kb.get_task(conn, parent).status == live_status
    assert (ws / "work.txt").is_file()


def test_live_parent_worktree_survives_last_child_archived(
    kanban_home: Path, repo: Path
) -> None:
    """#133501, worktree flavour: a running parent's clean linked worktree —
    its worker's cwd — must not be removed because a child got archived."""
    with kbc.connect_closing() as conn:
        parent, parent_wt = _worktree_task(conn, repo, title="live parent")
        with kb.write_txn(conn):
            conn.execute("UPDATE tasks SET status='ready' WHERE id=?", (parent,))
        assert kb.claim_task(conn, parent, claimer="worker") is not None
        child = kb.create_task(conn, title="probe")
        kb.link_tasks(conn, parent, child)
        assert kb.archive_task(conn, child)
        assert kb.get_task(conn, parent).status == "running"
    assert parent_wt.is_dir()


def test_terminal_scratch_parent_still_swept_after_last_child(
    kanban_home: Path,
) -> None:
    """#33774 unchanged by the #133501 guard: a parent that finished while a
    child was still active still gets its scratch reaped by the last child's
    completion."""
    with kbc.connect_closing() as conn:
        parent, ws = _running_scratch_parent(conn)
        (ws / "handoff.txt").write_text("x", encoding="utf-8")
        child = kb.create_task(conn, title="probe")
        kb.link_tasks(conn, parent, child)
        assert kb.complete_task(conn, parent, summary="parent done")
        assert ws.is_dir()  # live child still needs the handoff files
        assert kb.archive_task(conn, child)
    assert not ws.exists()


# ---------------------------------------------------------------------------
# Project-linked auto-generated branch cleanup (#180675)
# ---------------------------------------------------------------------------


def _make_project_for_repo(repo: Path, name: str = "Demo"):
    from hermes_cli import projects_db as pdb

    with pdb.connect_closing() as pconn:
        pid = pdb.create_project(pconn, name=name, folders=[str(repo)])
        return pdb.get_project(pconn, pid)


def test_complete_task_deletes_auto_generated_project_branch(
    kanban_home: Path, repo: Path
) -> None:
    """#180675: a project-linked task whose branch was auto-generated by Hermes
    has both its clean worktree and its generated branch removed on completion."""
    proj = _make_project_for_repo(repo, name="Demo")
    with kbc.connect_closing() as conn:
        tid = kb.create_task(conn, title="Example", assignee="worker", project_id=proj.slug)
        task = kb.get_task(conn, tid)
        assert task is not None
        assert task.branch_auto_generated is True
        assert task.branch_name == f"{proj.slug}/{tid}-example"

        wt, branch = kbw._resolve_worktree_workspace(task)
        assert branch == task.branch_name
        assert _branch_exists(repo, branch)

        assert kb.claim_task(conn, tid, claimer="worker") is not None
        assert kb.complete_task(conn, tid, summary="done")

    assert not wt.exists()
    assert not _branch_exists(repo, branch)


def test_complete_task_preserves_explicit_branch_with_project_prefix(
    kanban_home: Path, repo: Path
) -> None:
    """#180675: an explicitly supplied branch matching the project slug prefix
    must not be deleted on teardown."""
    proj = _make_project_for_repo(repo, name="Demo")
    explicit = f"{proj.slug}/user-owned"
    with kbc.connect_closing() as conn:
        tid = kb.create_task(
            conn,
            title="Example",
            assignee="worker",
            project_id=proj.slug,
            workspace_kind="worktree",
            branch_name=explicit,
        )
        task = kb.get_task(conn, tid)
        assert task is not None
        assert task.branch_auto_generated is False

        wt, branch = kbw._resolve_worktree_workspace(task)
        assert branch == explicit

        assert kb.claim_task(conn, tid, claimer="worker") is not None
        assert kb.complete_task(conn, tid, summary="done")

    assert not wt.exists()
    assert _branch_exists(repo, explicit)


def test_complete_task_preserves_preexisting_reused_project_branch(
    kanban_home: Path, repo: Path
) -> None:
    """#180675: if a branch with the generated name already existed before
    worktree creation, Hermes reused it and must not delete it on teardown."""
    proj = _make_project_for_repo(repo, name="Demo")
    with kbc.connect_closing() as conn:
        tid = kb.create_task(conn, title="Example", assignee="worker", project_id=proj.slug)
        task = kb.get_task(conn, tid)
        assert task is not None
        assert task.branch_name is not None

        # Pre-create the branch in git before Hermes provisions the worktree.
        _git("-C", str(repo), "branch", task.branch_name, "HEAD")

        wt, branch = kbw._resolve_worktree_workspace(task)
        assert branch == task.branch_name

        assert kb.claim_task(conn, tid, claimer="worker") is not None
        assert kb.complete_task(conn, tid, summary="done")

    assert not wt.exists()
    assert _branch_exists(repo, branch)


def test_unpushed_commits_preserve_auto_generated_project_branch(
    kanban_home: Path, repo: Path
) -> None:
    """#180675: existing unpushed-commit guards still protect auto-generated
    project branches."""
    proj = _make_project_for_repo(repo, name="Demo")
    with kbc.connect_closing() as conn:
        tid = kb.create_task(conn, title="Example", assignee="worker", project_id=proj.slug)
        task = kb.get_task(conn, tid)
        assert task is not None

        wt, branch = kbw._resolve_worktree_workspace(task)
        (wt / "unpushed.txt").write_text("keep me\n", encoding="utf-8")
        _git("-C", str(wt), "add", "unpushed.txt")
        _git("-C", str(wt), "commit", "-m", "local work")

        assert kb.claim_task(conn, tid, claimer="worker") is not None
        assert kb.complete_task(conn, tid, summary="done")

    assert wt.is_dir()
    assert _branch_exists(repo, branch)


def test_switched_worktree_branch_preserves_unverified_project_branch(
    kanban_home: Path, repo: Path
) -> None:
    """If the worker switches away from its auto-generated branch inside the
    worktree, cleanup must not delete the unverified generated branch."""
    proj = _make_project_for_repo(repo, name="Demo")
    with kbc.connect_closing() as conn:
        tid = kb.create_task(conn, title="Example", assignee="worker", project_id=proj.slug)
        task = kb.get_task(conn, tid)
        assert task is not None

        wt, branch = kbw._resolve_worktree_workspace(task)
        (wt / "local.txt").write_text("unpushed commit\n", encoding="utf-8")
        _git("-C", str(wt), "add", "local.txt")
        _git("-C", str(wt), "commit", "-m", "unpushed on generated branch")
        # Detach HEAD at the pushed commit so the worktree itself looks clean/pushed.
        _git("-C", str(wt), "checkout", "--detach", "HEAD~1")

        assert kb.claim_task(conn, tid, claimer="worker") is not None
        assert kb.complete_task(conn, tid, summary="done")

    assert not wt.exists()
    assert _branch_exists(repo, branch)


def test_reopened_project_task_resumes_from_pushed_remote_branch(
    kanban_home: Path, repo: Path
) -> None:
    """Reopening a completed project card whose local branch was reaped must
    recreate the worktree from refs/remotes/origin/<branch> so earlier pushed
    commits are preserved and subsequent pushes stay fast-forward."""
    proj = _make_project_for_repo(repo, name="Demo")
    with kbc.connect_closing() as conn:
        tid = kb.create_task(conn, title="Reopen Me", assignee="worker", project_id=proj.slug)
        task = kb.get_task(conn, tid)
        assert task is not None

        wt, branch = kbw._resolve_worktree_workspace(task)
        (wt / "step1.txt").write_text("first commit\n", encoding="utf-8")
        _git("-C", str(wt), "add", "step1.txt")
        _git("-C", str(wt), "commit", "-m", "first commit")
        _git("-C", str(wt), "push", "-u", "origin", branch)

        assert kb.claim_task(conn, tid, claimer="worker") is not None
        assert kb.complete_task(conn, tid, summary="done")
        assert not wt.exists()
        assert not _branch_exists(repo, branch)

        # Reopen the task and re-materialize its worktree.
        with kb.write_txn(conn):
            conn.execute("UPDATE tasks SET status='ready' WHERE id=?", (tid,))
        reopened = kb.get_task(conn, tid)
        assert reopened is not None
        wt2, branch2 = kbw._resolve_worktree_workspace(reopened)
        assert branch2 == branch
        assert (wt2 / "step1.txt").read_text(encoding="utf-8") == "first commit\n"

        # A follow-up commit must push fast-forward to the same remote branch.
        (wt2 / "step2.txt").write_text("second commit\n", encoding="utf-8")
        _git("-C", str(wt2), "add", "step2.txt")
        _git("-C", str(wt2), "commit", "-m", "second commit")
        _git("-C", str(wt2), "push", "origin", branch2)


def test_switched_worktree_branch_preserves_unverified_wt_branch(
    kanban_home: Path, repo: Path
) -> None:
    """If a worker commits on wt/<id> without pushing and detaches HEAD to a
    pushed commit, completion must not delete the unverified wt/<id> branch."""
    with kbc.connect_closing() as conn:
        tid, wt = _worktree_task(conn, repo, title="detached wt")
        branch = f"wt/{tid}"
        (wt / "local.txt").write_text("unpushed commit\n", encoding="utf-8")
        _git("-C", str(wt), "add", "local.txt")
        _git("-C", str(wt), "commit", "-m", "unpushed on wt branch")
        _git("-C", str(wt), "checkout", "--detach", "HEAD~1")

        with kb.write_txn(conn):
            conn.execute("UPDATE tasks SET status='ready' WHERE id=?", (tid,))
        assert kb.claim_task(conn, tid, claimer="worker") is not None
        assert kb.complete_task(conn, tid, summary="done")

    assert not wt.exists()
    assert _branch_exists(repo, branch)
