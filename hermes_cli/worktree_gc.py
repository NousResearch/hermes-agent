"""On-demand worktree + branch reclaim (``hermes worktree`` / ``/worktree prune``).

The startup pruner (``cli._prune_stale_worktrees``) is conservative and silent — clean, fully
merged scratch past an age tier only. This module also reclaims trees whose only "dirt" is
untracked scratch (archived first) and branches whose content is on upstream.

Kanban ``t_<hex>`` worktrees are consulted against board DBs: active/non-terminal tasks stay
owned by kanban, while terminal/orphaned trees are eligible for native sweep reclaim
(``kanban_worktree_eligibility``, fix t_8c13185f).
"""

from __future__ import annotations

import contextlib
import logging
import os
import re
import shutil
import sqlite3
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

from utils.git import run_git

logger = logging.getLogger(__name__)

# Branches never considered for deletion, in any mode.
_PROTECTED_BRANCHES = {"main", "master", "develop", "dev", "trunk"}

# Kanban task worktrees (`t_<hex>`): native sweep consults board DBs before
# touching them. Active/non-terminal kanban tasks stay owned by kanban; terminal
# or orphaned t_* trees are eligible for native sweep reclaim (fix t_8c13185f).
_KANBAN_RE = re.compile(r"^t_[0-9a-f]+$")
_KANBAN_TERMINAL_STATUSES = frozenset({"done", "archived", "failed", "cancelled"})


def _kanban_board_db_paths() -> list[Path]:
    """Existing kanban board DB files (default + named boards), best-effort.

    Discovery goes through the kanban module's shared-root helpers so it
    honours ``HERMES_KANBAN_HOME`` / ``HERMES_KANBAN_DB`` the same way the rest
    of kanban does (not the profile-scoped ``get_hermes_home()``).
    """
    try:
        from hermes_cli import kanban_db

        home = kanban_db.kanban_home()
        root = kanban_db.boards_root()
        default_db = kanban_db.kanban_db_path("default")
    except Exception:
        return []

    candidates = [default_db, home / "kanban.db"]
    try:
        if root.is_dir():
            for child in root.iterdir():
                if child.is_dir():
                    candidates.append(child / "kanban.db")
    except OSError:
        pass

    # Honour an explicit HERMES_KANBAN_DB pin even when it points somewhere
    # outside the shared root (the dispatcher injects it into workers).
    try:
        import os

        pinned = os.environ.get("HERMES_KANBAN_DB", "").strip()
        if pinned:
            candidates.append(Path(pinned).expanduser())
    except Exception:
        pass

    found: list[Path] = []
    seen: set[Path] = set()
    for path in candidates:
        try:
            if not path.is_file():
                continue
            resolved = path.resolve()
        except OSError:
            continue
        if resolved in seen:
            continue
        seen.add(resolved)
        found.append(resolved)
    return found


def kanban_worktree_eligibility(name: str) -> tuple[bool, str]:
    """Whether a ``t_<hex>`` worktree is eligible for native sweep reclaim.

    Fails safe (not eligible) on any DB read ambiguity. Eligible when no board DB
    has a non-terminal row for the task (orphaned or fully terminal).
    """
    if not _KANBAN_RE.match(name):
        return True, ""
    db_paths = _kanban_board_db_paths()
    if not db_paths:
        # No board DBs discoverable: fail safe — we cannot prove orphaned.
        return False, "kanban task tree (no board DB found; fail-safe keep)"

    saw_terminal = False
    saw_any = False
    for db_path in db_paths:
        try:
            uri = db_path.resolve().as_uri() + "?mode=ro"
        except Exception:
            return False, "kanban task tree (board DB path unreadable; fail-safe keep)"
        conn = None
        try:
            conn = sqlite3.connect(uri, uri=True, timeout=1.0)
            conn.row_factory = sqlite3.Row
            row = conn.execute(
                "SELECT status FROM tasks WHERE id = ? LIMIT 1", (name,)
            ).fetchone()
        except Exception:
            if conn is not None:
                with contextlib.suppress(Exception):
                    conn.close()
            return False, "kanban task tree (board DB unreadable; fail-safe keep)"
        else:
            with contextlib.suppress(Exception):
                conn.close()
        if row is None:
            continue
        saw_any = True
        status = str(row["status"] or "")
        if status not in _KANBAN_TERMINAL_STATUSES:
            return False, f"kanban task {name} is {status} (owned by kanban)"
        saw_terminal = True

    if saw_any and saw_terminal:
        return True, f"kanban task {name} terminal in board DB (eligible for native sweep)"
    return True, f"kanban task {name} not found in board DBs (orphan; eligible for native sweep)"

# Bounded cherry probe: a branch this far ahead of upstream is a stale-base
# lane, not merged scratch; checking it is expensive and it stays preserved.
_MAX_CHERRY_AHEAD = 50


@dataclass
class TreeRecord:
    name: str
    path: str
    branch: str
    age_days: float
    size_mb: Optional[int]
    verdict: str          # reap | reap-archive | keep
    reason: str
    untracked: list[str] = field(default_factory=list)


@dataclass
class BranchRecord:
    name: str
    verdict: str          # delete | keep
    reason: str


@dataclass
class ExternalTreeRecord:
    """A linked worktree registered on the repo but living OUTSIDE
    ``.worktrees/`` — created by hand or by another tool. Reported for
    visibility only; the reclaim paths never touch these."""

    path: str
    branch: str           # branch name, or "detached @<sha>" when detached
    locked: bool
    missing: bool         # registered but the directory no longer exists


def _git(args: list, cwd: str, timeout: int = 15) -> subprocess.CompletedProcess:
    """Run git, translating timeouts into returncode 124. Every verdict fails safe toward "keep"
    on nonzero, so a slow ``git cherry`` on a huge repo degrades to keep instead of aborting the
    audit mid-list. :func:`noninteractive_repo_git_env` because ``status`` executes the repo's
    ``core.fsmonitor`` and clean filters (GHSA-7x36-8jrh-v4pw)."""
    from hermes_cli._subprocess_compat import FILTER_DISCOVERY_FAILED, workspace_git
    guarded = workspace_git(cwd)
    if guarded is None:
        return subprocess.CompletedProcess(args=["git", *args], returncode=1, stdout="",
                                           stderr=FILTER_DISCOVERY_FAILED)
    try:
        return run_git(args, cwd=cwd, env=guarded[1], timeout=timeout, git=guarded[0])
    except subprocess.TimeoutExpired:
        return subprocess.CompletedProcess(args=["git", *args], returncode=124, stdout="",
                                           stderr=f"timeout after {timeout}s")


def _tree_size_mb(path: Path, timeout: int = 30) -> Optional[int]:
    """Cheap directory size via ``du -sm`` — best-effort, None on failure or timeout. Not
    ``subprocess.run``: its post-kill ``wait()`` never returns for a ``du`` stuck in uninterruptible
    disk I/O, so the caller (a ``hermes -w`` launch, the cron prune thread) would hang with it."""
    from hermes_cli._subprocess_compat import bounded_probe_run

    try:
        result = bounded_probe_run(["du", "-sm", str(path)], timeout=timeout)
        return int(result.stdout.split()[0]) if result and result.returncode == 0 and result.stdout.strip() else None
    except Exception:
        return None


def _dirty_split(path: str) -> tuple[bool, list[str]]:
    """(has_tracked_modifications, untracked_paths) — tracked = real work, untracked = archivable."""
    try:
        # -z: plain porcelain C-quotes names with spaces or non-ASCII, and the quoted form names no
        # file on disk. --untracked-files=normal: status.showUntrackedFiles=no must not hide work.
        result = _git(["status", "--porcelain", "-z", "--untracked-files=normal"], cwd=path, timeout=10)
        if result.returncode != 0:
            return True, []  # fail safe: treat as real work
        # A rename's source is its own NUL field; as a non-"??" record it only reinforces the
        # tracked verdict the rename already carries.
        records = [record for record in result.stdout.split("\0") if record]
        untracked = [record[3:] for record in records if record.startswith("?? ")]
        if len(untracked) == len(records):
            from hermes_cli.worktree_retention import hidden_index_edits
            if hidden_index_edits(path):  # skip-worktree / assume-unchanged edits
                return True, []
        return len(untracked) != len(records), untracked
    except Exception:
        return True, []


def _archive_untracked(tree: Path, untracked: list[str]) -> Optional[Path]:
    """Copy untracked files out of a doomed tree; None on any failure (caller must then keep)."""
    stamp = time.strftime("%Y%m%d-%H%M%S")
    from hermes_constants import get_hermes_home
    dest = get_hermes_home() / "archive" / "worktree-prune" / f"{tree.name}-{stamp}"
    try:
        # No path may be skipped: the caller force-removes the tree once this returns a dest, so a
        # listed path that cannot be copied (copy2 raises when it is missing) must fail the archive.
        for rel in untracked:
            src = tree / rel
            (dest / rel).parent.mkdir(parents=True, exist_ok=True)
            if src.is_dir() and not src.is_symlink():
                shutil.copytree(src, dest / rel, symlinks=True, dirs_exist_ok=True)
            else:
                shutil.copy2(src, dest / rel, follow_symlinks=False)
        return dest if dest.exists() else None
    except Exception as exc:
        logger.warning("Could not archive untracked files from %s: %s", tree, exc)
        return None


def _classify_tree(_ops, repo_root: str, entry: Path, merge_cache, remote_heads) -> tuple[str, str, list[str]]:
    """Return (verdict, reason, untracked) for one tree under ``.worktrees/``."""
    path = str(entry)
    if _KANBAN_RE.match(entry.name):
        eligible, reason = kanban_worktree_eligibility(entry.name)
        if not eligible:
            return "keep", reason, []
    if _ops._worktree_lock_is_live(repo_root, path, timeout=5) == "live":
        return "keep", "in use by a running hermes session", []
    tracked_dirty, untracked = _dirty_split(path)
    if tracked_dirty:
        return "keep", "uncommitted tracked changes (real work)", []
    archive_note = f"{len(untracked)} untracked file(s) will be archived"
    if _ops._worktree_has_unpushed_commits(path, timeout=5) and not _ops._worktree_commits_all_merged_upstream(
        path, timeout=30, cache=merge_cache, max_ahead=_MAX_CHERRY_AHEAD):
        # Pushed-branch tier: single-branch fetch refspecs (managed-install default) leave pushed
        # PR branches with no refs/remotes/* entry, so `git log HEAD --not --remotes` reads them
        # as unpushed forever. A head EXACTLY matching the remote branch has nothing origin lacks.
        if not _ops._worktree_branch_pushed_exact(path, remote_heads, timeout=10):
            return "keep", "unpushed commits not found upstream", []
        blocked = _ops.removal_blocked(path)
        if blocked:
            return "keep", blocked[1], []
        if untracked:
            return "reap-keep-branch", f"pushed to origin (open-PR lane); branch kept; {archive_note}", untracked
        return "reap-keep-branch", "pushed to origin (open-PR lane); branch kept", []
    blocked = _ops.removal_blocked(path)
    if blocked:
        return "keep", blocked[1], []
    if untracked:
        return "reap-archive", f"merged/pushed; {archive_note}", untracked
    return "reap", "clean and fully merged/pushed", []


def audit_external_trees(repo_root: str) -> list[ExternalTreeRecord]:
    """List linked worktrees registered OUTSIDE ``.worktrees/``.

    ``hermes -w`` scratch trees all live under ``<repo>/.worktrees/``, but
    ``git worktree list --porcelain`` also knows about trees the user (or
    another tool) registered elsewhere. Those are someone else's state, so
    the reclaim paths never touch them — but hiding them entirely makes the
    audit lie about what the repo is carrying. Report them read-only, and
    flag registrations whose directory has vanished (safe to
    ``git worktree prune``).
    """
    result = _git(["worktree", "list", "--porcelain"], cwd=repo_root, timeout=10)
    if result.returncode != 0:
        return []

    managed_root = os.path.realpath(str(Path(repo_root) / ".worktrees"))
    main_root = os.path.realpath(repo_root)

    records: list[ExternalTreeRecord] = []
    current: dict = {}

    def _flush():
        path = current.get("path")
        if not path:
            return
        real = os.path.realpath(path)
        if real == main_root:
            return  # the main checkout itself
        if real == managed_root or real.startswith(managed_root + os.sep):
            return  # hermes-managed scratch tree — covered by audit_worktrees
        branch = current.get("branch", "")
        if not branch and current.get("head"):
            branch = f"detached @{current['head'][:10]}"
        records.append(ExternalTreeRecord(
            path=path,
            branch=branch,
            locked=bool(current.get("locked")),
            missing=not os.path.exists(path),
        ))

    for line in result.stdout.splitlines():
        line = line.rstrip()
        if not line:
            _flush()
            current = {}
            continue
        if line.startswith("worktree "):
            current["path"] = line[len("worktree "):]
        elif line.startswith("branch refs/heads/"):
            current["branch"] = line[len("branch refs/heads/"):]
        elif line.startswith("HEAD "):
            current["head"] = line[len("HEAD "):]
        elif line == "locked" or line.startswith("locked "):
            current["locked"] = True
    _flush()
    return records


def prune_missing_registrations(repo_root: str, *, dry_run: bool = False) -> list[str]:
    """Drop registrations whose directory no longer exists (any location).

    The equivalent of a targeted ``git worktree prune``: purely
    metadata-level, never removes files, so it is safe even for external
    trees — a missing directory means there is nothing left to protect.
    """
    stale = [r for r in audit_external_trees(repo_root) if r.missing and not r.locked]
    if not stale:
        return []
    if dry_run:
        return [f"would prune stale registration {r.path}" for r in stale]
    result = _git(["worktree", "prune"], cwd=repo_root, timeout=15)
    if result.returncode != 0:
        return [f"failed to prune stale registrations: {result.stderr.strip()}"]
    return [f"pruned stale registration {r.path}" for r in stale]


def reclaim_dependencies(repo_root: str, *, dry_run: bool = False) -> list[str]:
    """Delete the reinstallable, git-ignored dependency directories of every tree under
    ``.worktrees/`` that nothing is using. Unlike the sweep, age does not matter (none of it is
    work) and no free space is needed, which is why an emergency reclaim starts here."""
    from hermes_cli import worktree_ops as ops
    from hermes_cli.worktree_archive import ArchiveError
    from hermes_cli.worktree_retention import disposable_dirs
    from hermes_cli.worktree_sweep import live_process_pids, pinned_now
    actions: list[str] = []
    for tree in sorted((Path(os.path.realpath(repo_root)) / ".worktrees").glob("*/")):
        path = str(tree)
        # A symlink or a Windows junction resolves elsewhere: another checkout's files, not this repo's.
        if (os.path.realpath(path) != path or _KANBAN_RE.match(tree.name) or pinned_now(path)
                or ops._worktree_lock_is_live(repo_root, path) == "live" or live_process_pids([path]).get(path)):
            continue
        try:
            dirs = disposable_dirs(tree)
        except ArchiveError:  # git could not list its ignored files: leave the tree alone
            continue
        for rel, keep in dirs:
            if keep:
                actions.append(f"kept {tree.name}/{rel} ({keep})")
                continue
            if dry_run:
                actions.append(f"would delete {tree.name}/{rel} ({_tree_size_mb(tree / rel) or 0} MB)")
                continue
            parent = (tree / rel).parent
            stamp = parent.stat()
            shutil.rmtree(tree / rel, ignore_errors=True)
            # The prune that follows ages trees by mtime. Setting it needs ownership, which deleting
            # does not: on a tree we may empty but not own, that tree just reads as young.
            with contextlib.suppress(OSError):
                os.utime(parent, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
            actions.append(f"{'could not delete' if (tree / rel).exists() else 'deleted'} {tree.name}/{rel}")
    return actions


def audit_worktrees(repo_root: str, *, with_sizes: bool = True,
                    older_than_days: Optional[float] = None) -> list[TreeRecord]:
    """Classify every tree under ``.worktrees/`` without mutating anything.

    ``older_than_days`` only ever RESTRICTS: a reapable tree younger than the threshold is kept
    ("too recent"). It never widens eligibility — age alone can't doom a tree carrying unmerged work.
    """
    from hermes_cli import worktree_ops as _ops
    worktrees_dir = Path(repo_root) / ".worktrees"
    if not worktrees_dir.exists():
        return []

    if _ops._repo_is_shallow(repo_root):
        _ops._deepen_shallow_repo(repo_root)

    merge_cache = _ops._load_worktree_merge_cache()
    cache_size_before = len(merge_cache)
    # One ls-remote for the whole sweep; None (offline) degrades pushed-tier verdicts to keep.
    remote_heads = _ops._fetch_remote_branch_heads(repo_root)

    now = time.time()
    records: list[TreeRecord] = []
    for entry in sorted(worktrees_dir.iterdir()):
        if not entry.is_dir():
            continue
        try:
            age_days = (now - entry.stat().st_mtime) / 86400.0
        except Exception:
            continue
        try:
            branch = _git(["branch", "--show-current"], cwd=str(entry), timeout=5).stdout.strip()
        except Exception:
            branch = ""
        verdict, reason, untracked = _classify_tree(_ops, repo_root, entry, merge_cache, remote_heads)
        if older_than_days is not None and verdict in _REAP_VERDICTS and age_days < older_than_days:
            verdict, reason, untracked = "keep", (
                f"reapable but only {age_days:.1f}d old (--older-than {older_than_days:g})"), []
        records.append(TreeRecord(
            name=entry.name, path=str(entry), branch=branch,
            age_days=age_days, size_mb=_tree_size_mb(entry) if with_sizes else None,
            verdict=verdict, reason=reason, untracked=untracked))

    if len(merge_cache) != cache_size_before:
        _ops._save_worktree_merge_cache(merge_cache)
    return records


_REAP_VERDICTS = {"reap", "reap-archive", "reap-keep-branch"}


def reclaim_worktrees(
    repo_root: str, *, dry_run: bool = False, records: Optional[list[TreeRecord]] = None
) -> list[str]:
    """Remove every reap-verdict tree from a frozen audit list — never re-globs inside the
    destructive loop, so trees created by concurrent sessions after the audit are out of scope."""
    if records is None:
        records = audit_worktrees(repo_root, with_sizes=False)
    actions: list[str] = []
    for record in records:
        if record.verdict not in _REAP_VERDICTS:
            continue
        if dry_run:
            actions.append(f"would remove {record.name} ({record.reason})")
            continue

        entry = Path(record.path)
        if record.untracked:
            archive = _archive_untracked(entry, record.untracked)
            if archive is None:
                actions.append(f"kept {record.name} (archive of untracked files failed)")
                continue
            actions.append(f"archived {len(record.untracked)} untracked file(s) → {archive}")

        # Dead-pid locks must be unlocked or `remove --force` refuses.
        with contextlib.suppress(Exception):
            _git(["worktree", "unlock", record.path], cwd=repo_root, timeout=10)
        try:
            remove_result = _git(["worktree", "remove", record.path, "--force"], cwd=repo_root, timeout=30)
            if remove_result.returncode != 0:
                actions.append(f"failed to remove {record.name}: {remove_result.stderr.strip()}")
                continue
            if record.verdict == "reap-keep-branch":
                actions.append(f"removed {record.name} (branch {record.branch} kept — pushed open-PR lane)")
                continue
            if record.branch and record.branch not in _PROTECTED_BRANCHES:
                _git(["branch", "-D", record.branch], cwd=repo_root, timeout=10)
            actions.append(f"removed {record.name}")
        except Exception as exc:
            actions.append(f"failed to remove {record.name}: {exc}")

    if not dry_run:
        with contextlib.suppress(Exception):
            _git(["worktree", "prune"], cwd=repo_root, timeout=15)
    return actions


def audit_branches(repo_root: str) -> list[BranchRecord]:
    """Classify EVERY local branch: deletable when fully merged OR every commit is patch-equivalent
    upstream (``git cherry``) and not checked out. The gate is content reachability, not name."""
    from hermes_cli import worktree_ops as _ops
    if _ops._repo_is_shallow(repo_root):
        _ops._deepen_shallow_repo(repo_root)

    def _lines(result) -> list[str]:
        return [b.strip() for b in result.stdout.splitlines() if b.strip()]

    # No remote at all -> the local trunk; no trunk either -> nothing can be judged, report nothing.
    try:
        upstream = _ops._worktree_merge_base_ref(repo_root)
    except Exception:
        upstream = None
    if upstream is None:
        return []

    result = _git(["branch", "--format=%(refname:short)"], cwd=repo_root, timeout=10)
    if result.returncode != 0:
        return []
    branches = _lines(result)

    wt = _git(["worktree", "list", "--porcelain"], cwd=repo_root, timeout=10)
    active = {
        line.removeprefix("branch refs/heads/").strip()
        for line in wt.stdout.splitlines() if line.startswith("branch refs/heads/")}
    merged = set(_lines(_git(["branch", "--merged", upstream, "--format=%(refname:short)"], cwd=repo_root, timeout=15)))

    def _classify_branch(branch: str) -> BranchRecord:
        if branch in _PROTECTED_BRANCHES or branch in active:
            return BranchRecord(branch, "keep", "protected or checked out")
        if branch in merged:
            return BranchRecord(branch, "delete", "fully merged into " + upstream)
        # Rebase merges rewrite SHAs, so --merged misses them; cherry patch-equivalence catches
        # the dominant leak. Bounded: a branch far ahead is a stale-base lane, keep it.
        ahead = _git(["rev-list", "--count", f"{upstream}..{branch}"], cwd=repo_root, timeout=10)
        try:
            ahead_count = int(ahead.stdout.strip() or "0")
        except ValueError:
            ahead_count = _MAX_CHERRY_AHEAD + 1
        if ahead_count == 0:
            return BranchRecord(branch, "delete", "no commits beyond " + upstream)
        if ahead_count > _MAX_CHERRY_AHEAD:
            return BranchRecord(branch, "keep", f"{ahead_count} commits ahead (stale-base lane)")
        cherry = _git(["cherry", upstream, branch], cwd=repo_root, timeout=30)
        if cherry.returncode != 0:
            return BranchRecord(branch, "keep", "could not verify (git cherry failed)")
        lines = _lines(cherry)
        if lines and all(ln.startswith("-") for ln in lines):
            return BranchRecord(branch, "delete", "all commits patch-equivalent upstream")
        unique = sum(1 for ln in lines if ln.startswith("+"))
        return BranchRecord(branch, "keep", f"{unique} unique commit(s) not upstream")

    # Read-only, so parallel: hundreds of local branches × ~0.2-1s cherry probes would be minutes.
    import concurrent.futures
    workers = max(1, min(8, (os.cpu_count() or 4), len(branches)))
    if workers > 1:
        try:
            with concurrent.futures.ThreadPoolExecutor(max_workers=workers, thread_name_prefix="hermes-branch-gc") as pool:
                return list(pool.map(_classify_branch, branches))
        except Exception:
            pass
    return [_classify_branch(b) for b in branches]


def reclaim_branches(
    repo_root: str, *, dry_run: bool = False, records: Optional[list[BranchRecord]] = None
) -> list[str]:
    """Delete every delete-verdict branch from a frozen audit list."""
    if records is None:
        records = audit_branches(repo_root)
    actions: list[str] = []
    for record in records:
        if record.verdict != "delete":
            continue
        if dry_run:
            actions.append(f"would delete branch {record.name} ({record.reason})")
            continue
        result = _git(["branch", "-D", record.name], cwd=repo_root, timeout=10)
        actions.append(
            f"deleted branch {record.name}" if result.returncode == 0
            else f"failed to delete {record.name}: {result.stderr.strip()}")
    return actions


def worktrees_summary(repo_root: str, *, size_below_count: Optional[int] = None) -> tuple[int, Optional[int]]:
    """(tree_count, total_size_mb) for the escalation notice; size is best-effort with a timeout,
    and skipped (None) once the count reaches *size_below_count*: sizing walks every file of every
    tree, node_modules included. Kanban t_* trees are included only when board-DB eligibility says
    they are native-sweep eligible (terminal/orphaned)."""
    worktrees_dir = Path(repo_root) / ".worktrees"
    if not worktrees_dir.exists():
        return 0, None
    try:
        entries = [e for e in worktrees_dir.iterdir() if e.is_dir()]
    except Exception:
        return 0, None
    count = 0
    for entry in entries:
        if _KANBAN_RE.match(entry.name):
            eligible, _reason = kanban_worktree_eligibility(entry.name)
            if not eligible:
                continue
        count += 1
    if size_below_count is not None and count >= size_below_count:
        return count, None
    return count, _tree_size_mb(worktrees_dir, timeout=20)
