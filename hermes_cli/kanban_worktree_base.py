"""Which commit a dispatched lane worktree is cut from.

The kanban dispatcher used to materialize a lane worktree with
``git worktree add -b <branch> <path> HEAD``. The ``repo_root`` it ran that in
is the board's ``default_workdir`` -- the SHARED checkout every lane and every
human shares. ``HEAD`` there is whatever branch was last checked out. A
dispatched lane therefore inherited that branch's unmerged commits and started
arbitrarily far behind the default branch.

Measured 2026-12-04 on this host: lane ``t_27ece4f7`` started at ``367c67dab8``,
the tip of another lane's ``fix/ci-gate-fleet-recovery-t_c0d31cd6``; it carried
19 commits belonging to ~6 other lanes and sat 22 commits behind ``origin/main``.
Every gate that measures ``origin/main..HEAD`` (``pr_hygiene``,
``commit_hygiene``, ``urllib_sweep``, the gitleaks range) then measured the
wrong range, and the eventual PR advertised other lanes' unreviewed work.

The rule this module implements:

1. A lane is cut from the remote DEFAULT branch (``origin/HEAD``), fetched.
   Never from the shared checkout's current branch, and never from that
   branch's upstream -- on a multi-lane box the current branch is another
   lane's work in progress. (``worktree_ops._resolve_worktree_base`` prefers
   the *current branch's upstream*, which is correct for an interactive
   ``hermes -w`` but is exactly the pollution path for a dispatched lane.)
2. Stacking a lane on a non-default branch is opt-in and explicit: the board
   metadata key :data:`BOARD_BASE_KEY` names the ref, or the branch already
   exists locally (a lane that pre-created its branch owns that base). A card's
   ``parents`` list is a dependency edge, not a branch base.
3. When no remote default can be resolved (no remote, offline, detached), the
   lane falls back to local ``HEAD`` -- and says so loudly: the base is
   recorded on the card (run metadata + a ``workspace_base`` event) and
   rendered into the worker's spawn context, so the worker rebases before
   doing work instead of after.
"""

from __future__ import annotations

import json
import logging
import sqlite3
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

log = logging.getLogger(__name__)

#: Board metadata key naming an explicit base ref for every lane on the board.
#: Set it to stack a whole board on a release branch; leave unset (the common
#: case) and every lane is cut from the remote default branch.
BOARD_BASE_KEY = "default_worktree_base"

#: Default remote the base ref is resolved against.
DEFAULT_REMOTE = "origin"

#: ``LaneBase.source`` values. Recorded verbatim on the card so a reviewer can
#: tell a correct cut from a fallback without re-running git.
SOURCE_DECLARED = "declared"            # explicit opt-in (board metadata)
SOURCE_REMOTE_DEFAULT = "remote-default"  # the remote's default branch (correct default)
SOURCE_EXISTING_BRANCH = "existing-branch"  # the branch already existed; its tip is the base
SOURCE_EXISTING_CHECKOUT = "existing-checkout"  # reused checkout, base read off its HEAD
SOURCE_LOCAL_HEAD = "local-head"        # FALLBACK: no remote reachable

#: Sources that mean "this lane may have inherited another lane's commits".
SUSPECT_SOURCES = (SOURCE_LOCAL_HEAD,)

_FETCH_TIMEOUT = 10.0
_FRESHNESS_WINDOW = 300.0


def _run_git(repo_root: Path | str, *args: str, timeout: float = 30) -> subprocess.CompletedProcess:
    """``git -C repo_root args``; never raises on a non-zero exit.

    Uses the non-interactive repo environment (GHSA-7x36-8jrh-v4pw): the
    dispatcher runs these unattended, and an inherited terminal prompt, hook or
    smudge filter would block the spawn loop.
    """
    from hermes_cli._subprocess_compat import (
        FILTER_DISCOVERY_FAILED,
        noninteractive_repo_git_env,
    )

    env = noninteractive_repo_git_env(Path(repo_root))
    if env is None:
        return subprocess.CompletedProcess(
            ["git", "-C", str(repo_root), *args], 1, "", FILTER_DISCOVERY_FAILED
        )
    try:
        return subprocess.run(
            ["git", "-C", str(repo_root), *args],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            check=False,
            stdin=subprocess.DEVNULL,
            env=env,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return subprocess.CompletedProcess(
            ["git", "-C", str(repo_root), *args], 1, "", str(exc)
        )


def _resolve_commit(repo_root: Path | str, ref: str) -> Optional[str]:
    """Full SHA of *ref*'s commit, or ``None`` when the ref does not resolve."""
    result = _run_git(repo_root, "rev-parse", "--verify", "--quiet", f"{ref}^{{commit}}")
    sha = (result.stdout or "").strip()
    return sha if result.returncode == 0 and sha else None


def _fetch_head_age(repo_root: Path | str) -> Optional[float]:
    """Seconds since the last fetch in *repo_root*, or ``None`` if never fetched."""
    result = _run_git(repo_root, "rev-parse", "--absolute-git-dir")
    git_dir = (result.stdout or "").strip()
    if result.returncode != 0 or not git_dir:
        return None
    try:
        fetch_head = Path(git_dir) / "FETCH_HEAD"
        if not fetch_head.exists():
            return None
        return max(0.0, time.time() - fetch_head.stat().st_mtime)
    except OSError:
        return None


def _remote_default_branch(repo_root: Path | str, remote: str) -> Optional[str]:
    """Branch name the *remote* declares as its default, or ``None``.

    ``refs/remotes/<remote>/HEAD`` is a symref written by ``git clone``. A bare
    clone, a ``--single-branch`` clone, or a repo whose remotes were added by
    hand can lack it, so fall back to the conventional ``main``/``master``
    tracking refs before asking the remote over the network (bounded, and only
    as a last resort -- a dispatcher must not block on an unreachable host).
    """
    symref = _run_git(repo_root, "symbolic-ref", "--quiet", f"refs/remotes/{remote}/HEAD")
    if symref.returncode == 0:
        target = (symref.stdout or "").strip()
        prefix = f"refs/remotes/{remote}/"
        if target.startswith(prefix):
            return target[len(prefix):]
    for candidate in ("main", "master", "trunk", "develop"):
        if _resolve_commit(repo_root, f"refs/remotes/{remote}/{candidate}") is not None:
            return candidate
    return None


def _refresh_default_ref(
    repo_root: Path | str,
    remote: str,
    branch: str,
    *,
    fetch_timeout: float,
    freshness_window: float,
) -> tuple[str, str]:
    """``(ref, label)`` for ``<remote>/<branch>`` after one best-effort fetch.

    The fetch is skipped when ``FETCH_HEAD`` is younger than *freshness_window*
    (a burst of dispatches must not run one fetch each) and it is never
    retried; on failure the cached tracking ref is used, because a stale base
    is recovered by the worker's pre-flight warning while an unreachable remote
    must not fail the claim.
    """
    ref = f"{remote}/{branch}"
    age = _fetch_head_age(repo_root)
    cached = _resolve_commit(repo_root, ref)
    if cached is not None and age is not None and age < freshness_window:
        return ref, f"{ref} (cached {int(age)}s)"

    refspec = f"+refs/heads/{branch}:refs/remotes/{remote}/{branch}"
    fetched = _run_git(repo_root, "fetch", "--quiet", remote, refspec, timeout=fetch_timeout)
    if fetched.returncode == 0:
        return ref, f"{ref} (fetched)"
    reason = (fetched.stderr or fetched.stdout or "fetch failed").strip().splitlines()[-1:]
    hint = reason[0] if reason else "fetch failed"
    if cached is not None:
        return ref, f"{ref} (cached -- {hint})"
    return ref, f"{ref} (unresolved -- {hint})"


@dataclass(frozen=True)
class LaneBase:
    """The ref, and the commit it resolved to, that a lane worktree was cut from.

    Frozen so a value handed to a caller cannot be mutated after it has been
    recorded on the card; the fallback path in
    :func:`hermes_cli.kanban_db_workspace._ensure_git_worktree` builds a new one
    with :func:`dataclasses.replace`.
    """

    ref: str
    sha: Optional[str]
    label: str
    source: str
    default_ref: Optional[str] = None
    ahead: Optional[int] = None
    behind: Optional[int] = None
    warnings: tuple[str, ...] = ()

    @property
    def is_default(self) -> bool:
        """True when the lane is cut from the remote's default branch itself."""
        return self.source == SOURCE_REMOTE_DEFAULT

    def short_sha(self) -> str:
        return (self.sha or "")[:10] or "?"

    def banner(self) -> str:
        """One line for logs and completion notes."""
        return f"{self.ref} @ {self.short_sha()} ({self.source})"

    def as_metadata(self) -> dict:
        """JSON-safe mapping recorded on the card (``task_runs.metadata``)."""
        return {
            "base_ref": self.ref,
            "base_sha": self.sha,
            "base_source": self.source,
            "base_default_ref": self.default_ref,
            "base_ahead": self.ahead,
            "base_behind": self.behind,
            "base_warnings": list(self.warnings),
        }


def _count(repo_root: Path | str, left: str, right: str) -> Optional[int]:
    """``git rev-list --count left..right``, or ``None`` when it cannot be computed."""
    result = _run_git(repo_root, "rev-list", "--count", f"{left}..{right}")
    if result.returncode != 0:
        return None
    try:
        return int((result.stdout or "").strip())
    except ValueError:
        return None


def checkout_head(repo_root: Path | str) -> tuple[Optional[str], Optional[str]]:
    """``(branch, sha)`` the shared checkout currently has checked out."""
    branch = ((
        _run_git(repo_root, "branch", "--show-current").stdout or ""
    ).strip() or None)
    sha = _resolve_commit(repo_root, "HEAD")
    return branch, sha


def _pollution_warning(
    repo_root: Path | str,
    ref: str,
    sha: Optional[str],
    default_ref: Optional[str],
) -> Optional[str]:
    """Warn when the chosen base IS the shared checkout's current branch.

    This is the named defect: a lane cut from the checkout's ``HEAD`` inherits
    whatever that branch carries. The resolver never *chooses* ``HEAD`` from a
    shared checkout, so this fires only on a fallback or an explicit
    declaration -- and then the worker must know before it starts.
    """
    branch, head_sha = checkout_head(repo_root)
    if not branch or not head_sha or not sha or head_sha != sha:
        return None
    if default_ref and ref in (default_ref, f"{default_ref}^{{commit}}"):
        return None
    return (
        f"base is the SHARED checkout's current branch {branch!r}, which may "
        f"carry other lanes' unmerged commits; rebase onto "
        f"{default_ref or 'the default branch'} before opening a PR"
    )


def resolve_lane_base(
    repo_root: Path | str,
    *,
    declared: Optional[str] = None,
    remote: str = DEFAULT_REMOTE,
    fetch_timeout: float = _FETCH_TIMEOUT,
    freshness_window: float = _FRESHNESS_WINDOW,
) -> LaneBase:
    """Resolve the commit a lane worktree must be cut from -> :class:`LaneBase`.

    Order: an explicitly *declared* ref, else the fetched remote default
    branch, else local ``HEAD`` (flagged). Never the shared checkout's current
    branch. Every degradation is appended to :attr:`LaneBase.warnings`.
    """
    repo_root = Path(repo_root)
    warnings: list[str] = []

    default_ref: Optional[str] = None
    default_label = ""
    branch = _remote_default_branch(repo_root, remote)
    if branch:
        default_ref, default_label = _refresh_default_ref(
            repo_root,
            remote,
            branch,
            fetch_timeout=fetch_timeout,
            freshness_window=freshness_window,
        )

    declared = (declared or "").strip() or None
    if declared:
        if _resolve_commit(repo_root, declared) is not None:
            ref, label, source = declared, f"{declared} (declared)", SOURCE_DECLARED
        else:
            warnings.append(
                f"declared base {declared!r} does not resolve in {repo_root}; "
                "falling back to the default branch"
            )
            declared = None

    if not declared:
        if default_ref:
            ref, label, source = default_ref, default_label, SOURCE_REMOTE_DEFAULT
        else:
            ref, label, source = "HEAD", "HEAD (local -- no remote default branch found)", SOURCE_LOCAL_HEAD

    sha = _resolve_commit(repo_root, ref)
    if sha is None and source != SOURCE_LOCAL_HEAD:
        warnings.append(f"base ref {ref!r} resolved to no commit; falling back to local HEAD")
        ref, label, source = "HEAD", "HEAD (local -- base ref unusable)", SOURCE_LOCAL_HEAD
        sha = _resolve_commit(repo_root, "HEAD")

    if source == SOURCE_LOCAL_HEAD:
        warnings.append(
            "NO REMOTE DEFAULT BASE: this lane was cut from the shared checkout's local HEAD. "
            "It may carry other lanes' unmerged commits and it may be far behind "
            f"{default_ref or 'the default branch'}. Rebase before opening a PR: "
            f"git rev-list --count HEAD..{default_ref or 'origin/main'}"
        )

    ahead = behind = None
    if default_ref and source != SOURCE_REMOTE_DEFAULT and sha:
        behind = _count(repo_root, ref, default_ref)
        ahead = _count(repo_root, default_ref, ref)
        if behind:
            warnings.append(
                f"base is {behind} commit(s) BEHIND {default_ref}; rebase onto it before opening a PR"
            )
        if ahead and source != SOURCE_DECLARED:
            warnings.append(
                f"base carries {ahead} commit(s) that are not on {default_ref}"
            )

    pollution = _pollution_warning(repo_root, ref, sha, default_ref)
    if pollution:
        warnings.append(pollution)

    return LaneBase(
        ref=ref,
        sha=sha,
        label=label,
        source=source,
        default_ref=default_ref,
        ahead=ahead,
        behind=behind,
        warnings=tuple(warnings),
    )


def describe_existing_branch(repo_root: Path | str, branch_name: str) -> LaneBase:
    """Base of a lane whose branch already existed (explicit stacking).

    An existing branch is its own base -- ``git worktree add <path> <branch>``
    checks out that branch's tip, so the dispatcher neither picks nor moves it.
    """
    ref = f"refs/heads/{branch_name}"
    sha = _resolve_commit(repo_root, ref) or _resolve_commit(repo_root, branch_name)
    return LaneBase(
        ref=branch_name,
        sha=sha,
        label=f"{branch_name} (existing branch)",
        source=SOURCE_EXISTING_BRANCH,
    )


def describe_checkout(path: Path | str) -> Optional[LaneBase]:
    """Base of a worktree the dispatcher reused rather than created.

    Read off the checkout itself: the lane is about to run on whatever commit
    is already there, so that commit is the base a reviewer must judge.
    """
    sha = _resolve_commit(path, "HEAD")
    if sha is None:
        return None
    branch = ((
        _run_git(path, "branch", "--show-current").stdout or ""
    ).strip() or "(detached)")
    return LaneBase(
        ref=branch,
        sha=sha,
        label=f"{branch} @ {sha[:10]} (reused checkout)",
        source=SOURCE_EXISTING_CHECKOUT,
    )


def record_lane_base(
    conn: sqlite3.Connection,
    task_id: str,
    run_id: Optional[int],
    base: LaneBase,
) -> dict:
    """Record *base* on the card so it is visible before the worker starts.

    Two surfaces, both pre-spawn:

    * ``task_runs.metadata`` -- the machine-readable ``base_ref``/``base_sha``
      (plus the counts) that ``kanban_show`` returns in ``runs[].metadata``
      and that a downstream reader can diff without touching git. Merged into
      whatever the run already carries, never overwritten wholesale.
    * a ``workspace_base`` event -- the durable human record on the card.

    A base that is not the remote default additionally files a ``dispatcher``
    comment. Comments land in the worker's spawn context, so the warning is
    read by the worker before it does any work rather than sitting in a log.
    Never raises: a bookkeeping failure must not fail a claim.
    """
    from hermes_cli import kanban_db as _kb

    payload = base.as_metadata()
    try:
        with _kb.write_txn(conn):
            if run_id is None:
                run_id = _kb._current_run_id(conn, task_id)
            if run_id is not None:
                row = conn.execute(
                    "SELECT metadata FROM task_runs WHERE id = ?", (run_id,)
                ).fetchone()
                merged: dict = {}
                raw = row["metadata"] if row is not None else None
                if raw:
                    try:
                        parsed = json.loads(raw)
                    except (TypeError, ValueError):
                        parsed = None
                    if isinstance(parsed, dict):
                        merged = parsed
                merged.update(payload)
                conn.execute(
                    "UPDATE task_runs SET metadata = ? WHERE id = ?",
                    (json.dumps(merged, sort_keys=True), run_id),
                )
            _kb._append_event(conn, task_id, "workspace_base", payload, run_id=run_id)
    except (sqlite3.Error, ValueError, OSError) as exc:
        log.warning("kanban: could not record base for %s: %s", task_id, exc)
        return payload

    if base.warnings and not base.is_default:
        body = "\n".join(
            [
                f"**Lane base warning** — cut from `{base.banner()}`.",
                "",
                "A newly dispatched lane should be cut from the remote default branch "
                f"(`{base.default_ref or 'origin/main'}`), not from the shared checkout's "
                "current branch and not from another lane's branch.",
                "",
                *[f"- {w}" for w in base.warnings],
            ]
        )
        try:
            _kb.add_comment(conn, task_id, "dispatcher", body)
        except (sqlite3.Error, ValueError, OSError) as exc:
            log.warning("kanban: could not file base warning for %s: %s", task_id, exc)
    return payload


def lane_base_metadata(conn: sqlite3.Connection, task: object) -> Optional[dict]:
    """The recorded base for *task*, read off its current run's metadata."""
    from hermes_cli import kanban_db as _kb

    run_id = getattr(task, "current_run_id", None)
    if run_id is None:
        return None
    try:
        run = _kb.get_run(conn, int(run_id))
    except (sqlite3.Error, TypeError, ValueError):
        return None
    meta = getattr(run, "metadata", None) if run is not None else None
    if not isinstance(meta, dict) or not meta.get("base_ref"):
        return None
    return meta


def render_lane_base(meta: dict) -> list[str]:
    """Worker-context lines for a recorded base (see ``kanban_db_context``)."""
    ref = meta.get("base_ref") or "?"
    sha = str(meta.get("base_sha") or "")[:10]
    source = meta.get("base_source") or "unknown"
    default_ref = meta.get("base_default_ref")
    behind = meta.get("base_behind")
    lines = [f"Base:     {ref} @ {sha or '?'} ({source})"]
    detail: list[str] = []
    if default_ref and source != SOURCE_REMOTE_DEFAULT:
        detail.append(f"default {default_ref}")
    if behind:
        detail.append(f"{behind} behind")
    if detail:
        lines.append(f"Base note: {', '.join(detail)}")
    for warning in meta.get("base_warnings") or []:
        lines.append(f"  ⚠ BASE WARNING: {warning}")
    return lines
