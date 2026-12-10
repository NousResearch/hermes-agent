"""Landing: turn a completed card's branch into trunk history.

``done`` is a claim about a worktree; ``landed`` is a claim about the trunk.
A board opts in by declaring ``trunk_branch`` in its ``board.json``. Completing
a worktree card on such a board rebases the card branch onto the trunk, runs
the board's ``land_gates`` on the merged result, fast-forwards the trunk, and
only then records ``landed``. A failure leaves the card ``done`` (complete,
unmerged) with a ``land_failed`` event; the dispatcher then holds new spawns
on that board, because the base must advance before the next card forks from
it — otherwise the next worker re-derives work that is already finished.

Git runs outside the board's SQLite transaction. The status write is a
compare-and-swap after the merge, and a per-repo ``flock`` serializes
landings, so two dispatchers cannot interleave a rebase with a merge.
"""

from __future__ import annotations

import logging
import os
import subprocess
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Optional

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
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        try:
            fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)


def _trunk_checkout(repo: Path, trunk: str) -> tuple[Optional[Path], str]:
    """Path of a clean checkout of ``trunk``, creating a dedicated one if needed."""
    proc = _git(repo, "worktree", "list", "--porcelain")
    if proc.returncode == 0:
        current: Optional[Path] = None
        for line in (proc.stdout or "").splitlines():
            if line.startswith("worktree "):
                current = Path(line.split(" ", 1)[1])
            elif line.startswith("branch ") and current is not None:
                if line.split(" ", 1)[1] == f"refs/heads/{trunk}":
                    return current, ""
    target = repo / ".worktrees" / ".trunk"
    if target.exists():
        return None, (
            f"{target} exists but is not a checkout of {trunk!r}; move it away "
            "or check the trunk out somewhere else"
        )
    target.parent.mkdir(parents=True, exist_ok=True)
    proc = _git(repo, "worktree", "add", str(target), trunk)
    if proc.returncode != 0:
        return None, (proc.stderr or proc.stdout or "").strip()
    return target, ""


def _append_event(conn, task_id: str, kind: str, payload: dict) -> None:
    kb = _kb()
    with kb.write_txn(conn):
        kb._append_event(conn, task_id, kind, payload)


def land_task(
    conn,
    task_id: str,
    *,
    board: Optional[str] = None,
    gate_timeout: int = _GATE_TIMEOUT_DEFAULT,
) -> tuple[bool, str]:
    """Merge a ``done`` card's branch into the board trunk.

    ``(True, commit)`` on success (status becomes ``landed``); ``(False, reason)``
    leaves the card untouched and appends a ``land_failed`` event. Safe to
    retry: an already-landed card returns its recorded outcome.
    """
    kb = _kb()
    task = kb.get_task(conn, task_id)
    if task is None:
        return False, "unknown task"
    if task.status == "landed":
        return True, "already landed"
    if task.status != "done":
        return False, f"status is {task.status!r}, not 'done' — complete the card first"
    trunk, gates = config(board)
    if not trunk:
        return False, "board has no trunk_branch; set one with `hermes kanban boards set-trunk`"
    if task.workspace_kind != "worktree" or not task.workspace_path:
        return False, "task has no worktree to land"
    workspace = Path(task.workspace_path)
    if not workspace.is_dir():
        return False, f"workspace {workspace} is gone"
    repo = _repo_root(workspace)
    if repo is None:
        return False, f"workspace {workspace} is not inside a git repo"

    def failed(reason: str) -> tuple[bool, str]:
        return _fail(conn, task_id, reason)

    with _repo_lock(repo):
        branch = (task.branch_name or "").strip()
        if not branch:
            ok, out = _ok(workspace, "rev-parse", "--abbrev-ref", "HEAD")
            branch = out if ok else ""
        if not branch or branch == "HEAD":
            return failed("task has no branch_name and the worktree is on a detached HEAD")

        ok, dirty = _ok(workspace, "status", "--porcelain")
        if not ok:
            return failed(f"git status failed: {dirty}")
        if dirty:
            return failed("worktree has uncommitted changes; commit or discard them before landing")

        ok, _ = _ok(repo, "rev-parse", "--verify", f"refs/heads/{trunk}")
        if not ok:
            return failed(f"trunk branch {trunk!r} does not exist")

        # Rebase onto the trunk: the card may have forked before another card landed.
        ok, _ = _ok(workspace, "merge-base", "--is-ancestor", f"refs/heads/{trunk}", "HEAD")
        if not ok:
            proc = _git(workspace, "rebase", f"refs/heads/{trunk}")
            if proc.returncode != 0:
                _git(workspace, "rebase", "--abort")
                return failed(
                    f"rebase onto {trunk!r} failed (conflict) — resolve it in {workspace} and retry: "
                    + (proc.stderr or proc.stdout or "").strip()[:800]
                )

        # Gates run on the merged result, in the card's workspace.
        for command in gates:
            try:
                proc = subprocess.run(  # noqa: S602 - gates are operator-config shell
                    command, shell=True, cwd=str(workspace), capture_output=True,
                    text=True, timeout=gate_timeout, stdin=subprocess.DEVNULL,
                    check=False,
                )
            except subprocess.TimeoutExpired:
                return failed(f"land gate timed out after {gate_timeout}s: {command}")
            if proc.returncode != 0:
                return failed(
                    f"land gate failed ({proc.returncode}): {command}\n"
                    + ((proc.stderr or proc.stdout or "").strip()[-1200:])
                )

        head_ok, commit = _ok(workspace, "rev-parse", "HEAD")
        if not head_ok:
            return failed(f"cannot resolve the card branch head: {commit}")

        trunk_path, why = _trunk_checkout(repo, trunk)
        if trunk_path is None:
            return failed(why)
        proc = _git(trunk_path, "merge", "--ff-only", commit)
        if proc.returncode != 0:
            return failed(
                f"fast-forward of {trunk!r} failed: "
                + (proc.stderr or proc.stdout or "").strip()[:800]
            )

        with kb.write_txn(conn):
            cur = conn.execute(
                "UPDATE tasks SET status = 'landed', claim_lock = NULL, claim_expires = NULL, "
                "worker_pid = NULL WHERE id = ? AND status = 'done'",
                (task_id,),
            )
            if cur.rowcount != 1:
                # The trunk already moved; the card changed status underneath us.
                # Report rather than pretend: the record must match the trunk.
                return False, "status changed while landing; trunk advanced — review and retry"
            kb._append_event(
                conn, task_id, "landed",
                {"trunk": trunk, "commit": commit, "gates": gates},
            )

    try:
        kb.recompute_ready(conn)
        kb._cleanup_workspace(conn, task_id)
    except Exception:  # best-effort, mirrors completion
        pass
    return True, commit


def _fail(conn, task_id: str, reason: str) -> tuple[bool, str]:
    try:
        _append_event(conn, task_id, "land_failed", {"reason": reason, "at": int(time.time())})
    except Exception:
        # The caller already has the reason in hand; never let bookkeeping turn
        # a landing failure into a crash.
        _log.debug("land_failed event append failed for %s", task_id, exc_info=True)
    return False, reason


def pending_task_ids(conn, *, board: Optional[str] = None) -> list[str]:
    """``done`` worktree cards on a trunk board that are not landed yet."""
    trunk, _ = config(board)
    if not trunk:
        return []
    rows = conn.execute(
        "SELECT id FROM tasks WHERE status = 'done' "
        "AND workspace_kind = 'worktree' AND workspace_path IS NOT NULL "
        "ORDER BY completed_at, id"
    ).fetchall()
    return [row["id"] for row in rows]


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


def land_if_configured(conn, task_id: str, *, board: Optional[str] = None) -> tuple[bool, str]:
    """Called from completion: land only when the board declares a trunk."""
    trunk, _ = config(board)
    if not trunk:
        return True, "board has no trunk_branch; done is terminal"
    task = _kb().get_task(conn, task_id)
    if task is None or task.workspace_kind != "worktree" or not task.workspace_path:
        return True, "not a worktree card; nothing to land"
    return land_task(conn, task_id, board=board)
