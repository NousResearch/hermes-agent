"""Landing: turn a completed card's branch into trunk history.

``done`` is a claim about a worktree; ``landed`` is a claim about the trunk.
A board opts in by declaring ``trunk_branch`` in its ``board.json``. Completion
marks the card done and leaves landing to a background pass; the dispatcher
never runs gates in its tick. ``hermes kanban land <id>`` retries explicitly.

Git runs outside the board's SQLite transaction. The status write is a
compare-and-swap after the merge, and a per-repo ``flock`` serializes landings,
so two dispatchers cannot interleave a rebase with a merge. The trunk checkout
is a dedicated ``.trunk`` worktree under the main repository; a clean existing
checkout is used only when the trunk is already checked out there.
"""

from __future__ import annotations

import logging
import os
import sqlite3
import subprocess
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Optional

from hermes_constants import hermes_home_key

try:  # POSIX; Windows keeps the single-dispatcher assumption and skips the lock
    import fcntl
except ImportError:  # pragma: no cover - Windows
    fcntl = None

_log = logging.getLogger(__name__)

# Git needs an identity only when it has to create a merge/rebase commit; the
# landing path is ff-only and rebases onto an existing trunk, so a missing
# identity is a rebase that preserves authorship. No config is injected.

_GIT_TIMEOUT = 120
_GATE_TIMEOUT_DEFAULT = 1800
_LOCK_TIMEOUT = 120
_LANDING_WORKERS: dict[tuple[str, str], threading.Thread] = {}
_LANDING_WORKERS_LOCK = threading.Lock()


def _kb():
    """Late-bound kanban_db: this module is imported by it, never the reverse."""
    from hermes_cli import kanban_db

    return kanban_db


def config(board: Optional[str] = None) -> tuple[Optional[str], list[str]]:
    """``(trunk_branch, land_gates)`` from board metadata; both optional."""
    kb = _kb()
    meta = kb.read_board_metadata(board if board else kb.get_current_board())
    trunk = str(meta.get("trunk_branch") or "").strip() or None
    raw = meta.get("land_gates") or []
    if isinstance(raw, str):
        raw = [raw]
    gates = [str(g).strip() for g in raw if str(g).strip()] if isinstance(raw, (list, tuple)) else []
    return trunk, gates


def _trunk_set_at(board: Optional[str] = None) -> Optional[int]:
    """Epoch at which the current trunk was adopted; None means legacy/unset."""
    kb = _kb()
    meta = kb.read_board_metadata(board if board else kb.get_current_board())
    try:
        value = int(meta.get("trunk_set_at") or 0)
    except (TypeError, ValueError):
        return None
    return value or None


def _git(cwd: Path | str, *args: str, timeout: int = _GIT_TIMEOUT) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["git", "-C", str(cwd), *args],
        capture_output=True, text=True, timeout=timeout, stdin=subprocess.DEVNULL,
        check=False,
    )


def _ok(cwd: Path | str, *args: str) -> tuple[bool, str]:
    """Run git; ``(rc == 0, stdout-or-stderr stripped)``."""
    proc = _git(cwd, *args)
    return proc.returncode == 0, ((proc.stdout or "") if proc.returncode == 0 else (proc.stderr or proc.stdout or "")).strip()


def _repo_root(workspace: Path) -> Optional[Path]:
    ok, out = _ok(workspace, "rev-parse", "--show-toplevel")
    return Path(out) if ok and out else None


def _main_worktree(repo: Path) -> Path:
    """The main worktree root, even when *repo* is a linked worktree."""
    proc = _git(repo, "worktree", "list", "--porcelain")
    if proc.returncode == 0:
        for line in (proc.stdout or "").splitlines():
            if line.startswith("worktree "):
                return Path(line.split(" ", 1)[1])
    ok, common = _ok(repo, "rev-parse", "--path-format=absolute", "--git-common-dir")
    if not ok or not common:
        raise RuntimeError(f"cannot resolve git common dir for {repo}: {common}")
    return Path(common).parent


def _clean_checkout(path: Path) -> tuple[bool, str]:
    ok, status = _ok(path, "status", "--porcelain", "--untracked-files=no")
    if not ok:
        return False, f"git status failed in {path}: {status}"
    if status:
        return False, f"checkout {path} has uncommitted tracked changes; commit or stash them before landing"
    return True, ""


@contextmanager
def _repo_lock(repo: Path):
    """Serialize landings per repository (the trunk is one shared resource)."""
    ok, common = _ok(repo, "rev-parse", "--path-format=absolute", "--git-common-dir")
    if not ok or not common:
        raise RuntimeError(f"cannot resolve git common dir for {repo}: {common}")
    if fcntl is None:  # pragma: no cover - Windows
        yield
        return
    lock_path = Path(common) / "kanban-land.lock"
    fd = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o644)
    try:
        deadline = time.monotonic() + _LOCK_TIMEOUT
        while True:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if time.monotonic() >= deadline:
                    raise TimeoutError(
                        f"timed out after {_LOCK_TIMEOUT}s waiting for the landing lock "
                        f"at {lock_path}; another landing is still running"
                    ) from None
                time.sleep(0.1)
        yield
    finally:
        try:
            fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)


def _trunk_checkout(repo: Path, trunk: str) -> tuple[Optional[Path], str]:
    """Path of a clean checkout of ``trunk``, creating the dedicated one if needed.

    The dedicated worktree lives under the *main* repository, never under a
    card worktree. If ``trunk`` is already checked out at the main worktree, it
    is used only when clean; a dirty checkout is refused before gates run.
    """
    main = _main_worktree(repo)
    target = main / ".worktrees" / ".trunk"
    proc = _git(main, "worktree", "list", "--porcelain")
    if proc.returncode == 0:
        current: Optional[Path] = None
        for line in (proc.stdout or "").splitlines():
            if line.startswith("worktree "):
                current = Path(line.split(" ", 1)[1])
            elif line.startswith("branch ") and current is not None:
                if line.split(" ", 1)[1] == f"refs/heads/{trunk}":
                    if current == target or current == main:
                        clean, why = _clean_checkout(current)
                        return (current, "") if clean else (None, why)
                    return None, (
                        f"trunk {trunk!r} is checked out at {current}; use {target} "
                        "or switch that checkout to another branch"
                    )
    if target.exists():
        _git(main, "worktree", "prune")
        if target.exists():
            return None, (
                f"{target} exists but is not a registered checkout of {trunk!r}; "
                "move it away or check the trunk out somewhere else"
            )
    target.parent.mkdir(parents=True, exist_ok=True)
    proc = _git(main, "worktree", "add", str(target), trunk)
    if proc.returncode != 0:
        return None, (proc.stderr or proc.stdout or "").strip()
    return target, ""


def _append_event(conn, task_id: str, kind: str, payload: dict) -> None:
    kb = _kb()
    with kb.write_txn(conn):
        kb._append_event(conn, task_id, kind, payload)


def _fail(conn, task_id: str, reason: str) -> tuple[bool, str]:
    try:
        _append_event(conn, task_id, "land_failed", {"reason": reason, "at": int(time.time())})
    except (sqlite3.Error, OSError) as exc:
        _log.debug("land_failed event append failed for %s: %s", task_id, exc)
    return False, reason


def _landing_due(task, board: Optional[str]) -> bool:
    cutoff = _trunk_set_at(board)
    return bool(cutoff and task.completed_at and int(task.completed_at) >= cutoff)


def _board_repo_root(board: Optional[str]) -> Optional[Path]:
    kb = _kb()
    meta = kb.read_board_metadata(board if board else kb.get_current_board())
    raw = str(meta.get("default_workdir") or "").strip()
    if not raw:
        return None
    path = Path(raw).expanduser()
    return _repo_root(path) if path.is_dir() else None


def _load_landing(conn, task_id: str, board: Optional[str]):
    kb = _kb()
    task = kb.get_task(conn, task_id)
    if task is None:
        return None, "unknown task"
    if task.status == "landed":
        return (task, None, [], None, None), ""
    if task.status != "done":
        return None, f"status is {task.status!r}, not 'done' — complete the card first"
    if task.completion_contract and task.completion_contract != "local-only":
        return None, "card has a remote completion_contract; local trunk landing is skipped"
    trunk, gates = config(board)
    if not trunk:
        return None, "board has no trunk_branch; set one with `hermes kanban boards set-trunk`"
    if not _landing_due(task, board):
        return None, "card completed before this board adopted its trunk; not landing historical work"
    if task.workspace_kind != "worktree" or not task.workspace_path:
        return None, "task has no worktree to land"
    workspace = Path(task.workspace_path)
    if not workspace.is_dir():
        return None, f"workspace {workspace} is gone"
    repo = _repo_root(workspace)
    if repo is None:
        return None, f"workspace {workspace} is not inside a git repo"
    board_repo = _board_repo_root(board)
    if board_repo is not None and _main_worktree(repo).resolve() != board_repo.resolve():
        return None, (
            f"card workspace is in {_main_worktree(repo)}, but the board's default_workdir is in "
            f"{board_repo}; refusing to fast-forward a different repository"
        )
    return (task, trunk, gates, workspace, repo), ""


def _verify_workspace(task, workspace: Path) -> tuple[Optional[str], str]:
    branch = (task.branch_name or "").strip()
    if not branch:
        ok, out = _ok(workspace, "rev-parse", "--abbrev-ref", "HEAD")
        branch = out if ok else ""
    if not branch or branch == "HEAD":
        return None, "task has no branch_name and the worktree is on a detached HEAD"
    ok, head = _ok(workspace, "symbolic-ref", "--quiet", "--short", "HEAD")
    if not ok or head != branch:
        return None, f"worktree is on {head or 'a detached HEAD'}, expected branch {branch!r}"
    ok, status = _ok(workspace, "status", "--porcelain", "--untracked-files=no")
    if not ok:
        return None, f"git status failed: {status}"
    if status:
        return None, "worktree has uncommitted tracked changes; commit or discard them before landing"
    return branch, ""


def _rebase_onto(workspace: Path, trunk: str) -> tuple[bool, str]:
    ok, _ = _ok(workspace, "merge-base", "--is-ancestor", f"refs/heads/{trunk}", "HEAD")
    if ok:
        return True, ""
    proc = _git(workspace, "rebase", f"refs/heads/{trunk}")
    if proc.returncode != 0:
        _git(workspace, "rebase", "--abort")
        return False, (
            f"rebase onto {trunk!r} failed (conflict) — resolve it in {workspace} and retry: "
            + (proc.stderr or proc.stdout or "").strip()[:800]
        )
    return True, ""


def _run_gates(workspace: Path, gates: list[str], gate_timeout: int) -> tuple[bool, str]:
    for command in gates:
        try:
            proc = subprocess.run(  # noqa: S602 - gates are operator-config shell
                command, shell=True, cwd=str(workspace), capture_output=True,
                text=True, timeout=gate_timeout, stdin=subprocess.DEVNULL,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return False, f"land gate timed out after {gate_timeout}s: {command}"
        if proc.returncode != 0:
            return False, (
                f"land gate failed ({proc.returncode}): {command}\n"
                + ((proc.stderr or proc.stdout or "").strip()[-1200:])
            )
    return True, ""


def _fast_forward(repo: Path, trunk: str, workspace: Path) -> tuple[Optional[str], str]:
    head_ok, commit = _ok(workspace, "rev-parse", "HEAD")
    if not head_ok:
        return None, f"cannot resolve the card branch head: {commit}"
    trunk_path, why = _trunk_checkout(repo, trunk)
    if trunk_path is None:
        return None, why
    proc = _git(trunk_path, "merge", "--ff-only", commit)
    if proc.returncode != 0:
        return None, (
            f"fast-forward of {trunk!r} failed: "
            + (proc.stderr or proc.stdout or "").strip()[:800]
        )
    return commit, ""


def _record_landed(conn, task_id: str, trunk: str, commit: str, gates: list[str]) -> tuple[bool, str]:
    kb = _kb()
    with kb.write_txn(conn):
        cur = conn.execute(
            "UPDATE tasks SET status = 'landed', claim_lock = NULL, claim_expires = NULL, "
            "worker_pid = NULL WHERE id = ? AND status = 'done'",
            (task_id,),
        )
        if cur.rowcount != 1:
            task = kb.get_task(conn, task_id)
            if task is not None and task.status == "landed":
                return True, commit
            return False, "status changed while landing; trunk advanced — review and retry"
        kb._append_event(conn, task_id, "landed", {"trunk": trunk, "commit": commit, "gates": gates})
    return True, commit


def _land_locked(conn, task_id, task, trunk, gates, workspace, repo, gate_timeout):
    """Hold the repo lock and merge; ``land_task`` handles timeout/post-work."""
    kb = _kb()
    with _repo_lock(repo):
        # Re-read after taking the lock: a concurrent completion or dispatcher
        # pass may have landed or archived the card while we waited.
        task = kb.get_task(conn, task_id)
        if task is None:
            return _fail(conn, task_id, "unknown task")
        if task.status == "landed":
            return True, "already landed"
        if task.status != "done":
            return _fail(conn, task_id, f"status is {task.status!r}, not 'done'")
        branch, why = _verify_workspace(task, workspace)
        if branch is None:
            return _fail(conn, task_id, why)
        ok, why = _rebase_onto(workspace, trunk)
        if not ok:
            return _fail(conn, task_id, why)
        ok, why = _run_gates(workspace, gates, gate_timeout)
        if not ok:
            return _fail(conn, task_id, why)
        commit, why = _fast_forward(repo, trunk, workspace)
        if commit is None:
            return _fail(conn, task_id, why)
        ok, why = _record_landed(conn, task_id, trunk, commit, gates)
        if not ok:
            return _fail(conn, task_id, why)
    return True, commit


def land_task(
    conn,
    task_id: str,
    *,
    board: Optional[str] = None,
    gate_timeout: int = _GATE_TIMEOUT_DEFAULT,
) -> tuple[bool, str]:
    """Merge a ``done`` card's branch into the board trunk.

    ``(True, commit)`` on success (status becomes ``landed``); ``(False, reason)``
    leaves the card ``done`` and appends a ``land_failed`` event. Safe to retry:
    an already-landed card returns its recorded outcome.
    """
    kb = _kb()
    ctx, why = _load_landing(conn, task_id, board)
    if ctx is None:
        return _fail(conn, task_id, why)
    task, trunk, gates, workspace, repo = ctx
    if task.status == "landed":
        return True, "already landed"

    try:
        ok, detail = _land_locked(conn, task_id, task, trunk, gates, workspace, repo, gate_timeout)
    except TimeoutError as exc:
        return _fail(conn, task_id, str(exc))
    if not ok:
        return False, detail

    try:
        kb.recompute_ready(conn)
        kb._cleanup_workspace(conn, task_id)
    except (sqlite3.Error, OSError) as exc:
        _log.warning("post-landing bookkeeping failed for %s: %s", task_id, exc, exc_info=True)
    return True, detail


def pending_task_ids(conn, *, board: Optional[str] = None) -> list[str]:
    """``done`` worktree cards completed after this board adopted its trunk."""
    trunk, _ = config(board)
    cutoff = _trunk_set_at(board)
    if not trunk or not cutoff:
        return []
    rows = conn.execute(
        "SELECT id FROM tasks WHERE status = 'done' "
        "AND workspace_kind = 'worktree' AND workspace_path IS NOT NULL "
        "AND (completion_contract IS NULL OR completion_contract = 'local-only') "
        "AND completed_at IS NOT NULL AND completed_at >= ? "
        "ORDER BY completed_at, id",
        (cutoff,),
    ).fetchall()
    return [row["id"] for row in rows]


def parent_landing_hold(conn, parent_id: str) -> bool:
    """True when a ``done`` worktree parent must be landed before its children."""
    trunk, _ = config()
    cutoff = _trunk_set_at()
    if not trunk or not cutoff:
        return False
    row = conn.execute(
        "SELECT 1 FROM tasks WHERE id = ? AND status = 'done' "
        "AND workspace_kind = 'worktree' AND completed_at IS NOT NULL "
        "AND completed_at >= ? LIMIT 1",
        (parent_id, cutoff),
    ).fetchone()
    return row is not None


def has_unlanded_parent(conn, task_id: str) -> bool:
    """True when a parent is done-but-unlanded on a trunk board.

    This is the kernel half of the landing hold: claim/recompute must not treat
    ``done`` as settled on a board that requires integration.
    """
    trunk, _ = config()
    cutoff = _trunk_set_at()
    if not trunk or not cutoff:
        return False
    row = conn.execute(
        "SELECT 1 FROM task_links l JOIN tasks p ON p.id = l.parent_id "
        "WHERE l.child_id = ? AND p.status = 'done' AND p.workspace_kind = 'worktree' "
        "AND p.completed_at IS NOT NULL AND p.completed_at >= ? LIMIT 1",
        (task_id, cutoff),
    ).fetchone()
    return row is not None


def _last_land_failed(conn, task_id: str) -> bool:
    row = conn.execute(
        "SELECT kind FROM task_events WHERE task_id = ? AND kind IN ('landed', 'land_failed') "
        "ORDER BY id DESC LIMIT 1",
        (task_id,),
    ).fetchone()
    return bool(row and row["kind"] == "land_failed")


def land_pending(
    conn, *, board: Optional[str] = None, retry_failed: bool = False,
) -> list[tuple[str, bool, str]]:
    """Land every completed-but-unmerged card; returns ``(task_id, ok, detail)``.

    A card whose last landing attempt failed is reported, not retried: a
    conflict or a red gate needs a human fix, and retrying it every dispatcher
    tick would only spam events. ``hermes kanban land <id>`` retries explicitly.
    """
    results: list[tuple[str, bool, str]] = []
    for task_id in pending_task_ids(conn, board=board):
        if not retry_failed and _last_land_failed(conn, task_id):
            results.append((
                task_id, False,
                "previous landing failed; fix it and run `hermes kanban land` to retry",
            ))
            continue
        ok, detail = land_task(conn, task_id, board=board)
        results.append((task_id, ok, detail))
    return results


def schedule_landing_pass(board: Optional[str] = None) -> bool:
    """Start the one background landing worker for this profile/board, if idle."""
    board_slug = board or _kb().get_current_board()
    key = (hermes_home_key(), board_slug)
    with _LANDING_WORKERS_LOCK:
        worker = _LANDING_WORKERS.get(key)
        if worker is not None and worker.is_alive():
            return False
        from agent.memory_provider import spawn_context_thread

        worker = spawn_context_thread(
            _landing_worker, args=(key, board_slug), name=f"kanban-land-{board_slug}",
        )
        _LANDING_WORKERS[key] = worker
        worker.start()
        return True


def _landing_worker(key: tuple[str, str], board: str) -> None:
    try:
        from hermes_cli import kanban_db_connect as kbc

        with kbc.connect_closing(board=board) as conn:
            land_pending(conn, board=board)
    except (sqlite3.Error, OSError, RuntimeError, ValueError) as exc:
        _log.warning("landing worker for board %s failed: %s", board, exc, exc_info=True)
    finally:
        with _LANDING_WORKERS_LOCK:
            _LANDING_WORKERS.pop(key, None)


def landing_pass(conn, *, board: Optional[str] = None, dry_run: bool = False) -> list[str]:
    """Dispatcher entry point: report pending landings and start the worker."""
    pending = pending_task_ids(conn, board=board)
    if dry_run or not pending:
        return pending
    actionable = [task_id for task_id in pending if not _last_land_failed(conn, task_id)]
    if actionable:
        schedule_landing_pass(board)
    return pending


def finish_completion(conn, task_id: str) -> bool:
    """Run the non-landing completion bookkeeping when no landing is due.

    Returns True when the card is on a trunk board and will be landed by the
    dispatcher; the caller must leave its workspace intact for that pass.
    """
    kb = _kb()
    try:
        board = kb.get_current_board()
        task = kb.get_task(conn, task_id)
        if (
            task is not None
            and task.workspace_kind == "worktree"
            and task.workspace_path
            and not (task.completion_contract and task.completion_contract != "local-only")
            and config(board)[0]
            and _landing_due(task, board)
        ):
            return True
    except (sqlite3.Error, OSError, RuntimeError, ValueError) as exc:
        _log.warning("landing decision failed for %s: %s", task_id, exc, exc_info=True)
        return True
    kb.recompute_ready(conn)
    kb._cleanup_workspace(conn, task_id)
    return False
