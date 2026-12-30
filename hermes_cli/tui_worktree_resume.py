"""Bring back a ``hermes --tui -w`` worktree a resume needs (N8).

Quitting a clean, idle ``--tui -w`` session removes its tree and branch, but the session's policy
froze that cwd, and the owner refuses every turn in a missing directory (``workspace_unavailable``).
So the launcher records each tree it creates in the profile's ``tui_worktrees.json``, and a resume
whose session cwd is such a missing tree recreates it at the same path before attaching: from its
branch when that still exists, else a new branch of the same name from the current HEAD of the
checkout it was made from (the repo's, or the linked worktree the launcher ran in).

Only a recorded tree, directly under its repo's ``.worktrees/`` with the repo still present, is
ever created: one this profile's launcher recorded, or one git itself still registers (its folder
deleted, as a Desktop-made tree's is). Any other missing directory is left alone (the turn is
refused as before).
The gateway also calls this before a turn of any surface (``session_policy.recover_workspace``).
"""

from __future__ import annotations

import logging
import os
import subprocess
import threading
from contextlib import contextmanager
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

_RECORD_NAME = "tui_worktrees.json"
_MAX_RECORDS = 500
_holder = threading.local()
_rebuild_holder = threading.local()


def _record_path() -> Path:
    from hermes_constants import get_hermes_home
    return get_hermes_home() / _RECORD_NAME


def _key(path) -> str:
    return os.path.normcase(os.path.realpath(str(path)))


def _read() -> dict:
    from utils import read_json_or_empty
    trees = read_json_or_empty(_record_path()).get("trees")
    return trees if isinstance(trees, dict) else {}


def record_tui_worktree(wt_info: dict) -> None:
    """Remember a tree the ``-w`` / ``--tui -w`` launcher created, or a classic ``/worktree new``
    moved its gateway session into. Never raises."""
    try:
        from hermes_cli.auth import _file_lock
        from utils import atomic_json_write

        path = _record_path()
        with _file_lock(path.with_name(path.name + ".lock"), _holder, 5.0,
                        "Timed out waiting for the TUI worktree record lock"):
            trees = {k: v for k, v in _read().items()
                     if isinstance(v, dict) and (Path(str(v.get("repo_root") or "")) / ".git").exists()}
            trees[_key(wt_info["path"])] = {"path": str(wt_info["path"]), "branch": wt_info["branch"],
                                            "repo_root": str(wt_info["repo_root"]),
                                            "start": str(wt_info.get("start") or wt_info["repo_root"])}
            atomic_json_write(path, {"version": 1, "trees": dict(list(trees.items())[-_MAX_RECORDS:])})
    except Exception:  # health: allow BLE001 -- a lost record only means no recreate on resume
        logger.debug("TUI worktree record failed for %s", wt_info.get("path"), exc_info=True)


def _hermes_tree(candidate: Path, tree, repo, branch) -> Optional[dict]:
    """*tree* on *branch* when it is *candidate* and a direct child of *repo*'s Hermes worktree dir
    (as ``_setup_worktree`` and the Desktop app make them) of a repo that still exists, else None."""
    repo, tree, branch = Path(str(repo or "")), Path(str(tree or "")), str(branch or "")
    if (branch and (repo / ".git").exists()
            and _key(tree.parent) == _key(repo / ".worktrees") and _key(tree) == _key(candidate)):
        return {"path": str(tree), "branch": branch, "repo_root": str(repo)}
    return None


def _registered_branch(repo: Path, tree: Path) -> str:
    """The branch git still registers *tree* on (a worktree whose folder was deleted stays listed
    until pruned), or "" when git does not list it."""
    from hermes_cli._subprocess_compat import workspace_git
    from hermes_cli.worktree_ops import _git
    git, env = workspace_git(str(repo)) or (None, None)
    if env is None:
        return ""
    try:
        listed = _git(["worktree", "list", "--porcelain"], str(repo), timeout=15,
                      stdin=subprocess.DEVNULL, env=env, executable=git)
    except (OSError, subprocess.SubprocessError):
        return ""
    fields = listed.stdout.splitlines() if listed.returncode == 0 else []
    for at, field in enumerate(fields):
        if field.startswith("worktree ") and _key(field[len("worktree "):]) == _key(tree):
            branch = next((f for f in fields[at + 1:at + 4] if f.startswith("branch ")), "")
            return branch[len("branch refs/heads/"):] if branch.startswith("branch refs/heads/") else ""
    return ""


def recorded_tree_for(cwd: str) -> Optional[dict]:
    """The record of the missing tree *cwd* is (or is inside), or None: this profile's launcher
    record, else git's own registration of a tree under ``<repo>/.worktrees/`` whose folder was
    deleted (the Desktop app's trees have no launcher record)."""
    try:
        trees = _read()
    except Exception:  # health: allow BLE001 -- unreadable record: create nothing
        return None
    probe = Path(cwd)
    for candidate in (probe, *probe.parents):
        entry = trees.get(_key(candidate))
        if isinstance(entry, dict):
            tree = _hermes_tree(candidate, entry.get("path"), entry.get("repo_root"), entry.get("branch"))
            return tree and {**tree, "start": str(entry.get("start") or tree["repo_root"])}
        repo = candidate.parent.parent
        if candidate.parent.name == ".worktrees" and (repo / ".git").exists():
            return _hermes_tree(candidate, candidate, repo, _registered_branch(repo, candidate))
    return None


def _branch_exists(repo_root: str, branch: str) -> bool:
    from hermes_cli.worktree_ops import _git
    result = _git(["rev-parse", "--verify", "--quiet", f"refs/heads/{branch}"], repo_root)
    return result.returncode == 0


@contextmanager
def tree_rebuild_lock(tree):
    """Hold the host-wide rebuild lock of the tree at *tree* (an OS file lock beside it, freed when
    its holder dies): the gateway and a CLI resume never rebuild one tree at once, and only the
    holder clears a staging tree an interrupted rebuild left. Reentrant in one thread."""
    from hermes_cli.auth import _file_lock
    tree = Path(tree)
    with _file_lock(tree.with_name(f".{tree.name}.recreate.lock"), _rebuild_holder, 300.0,
                    f"Timed out waiting for another rebuild of {tree}"):
        yield


def recreate_tui_worktree(cwd: str, session_id: str) -> Optional[str]:
    """Recreate the recorded tree a session's missing *cwd* names -> its path, or None.

    Reuses the branch when it survived (its commits come back), else makes it again from the current
    HEAD of the checkout it was made from. Like a ``-w`` launch it first checks the disk has room (``resolve_shortfall``:
    asks on a terminal, else prints the refusal and the commands past it). The tree is locked for
    the session so the stale-tree prune keeps it. Never raises.
    """
    if not cwd or os.path.isdir(cwd):
        return None
    entry = recorded_tree_for(cwd)
    if entry is None:
        return None
    from hermes_cli._subprocess_compat import workspace_git
    from hermes_cli.worktree_ops import _retain_worktree_for_session, _retention_store

    repo_root, tree, branch = entry["repo_root"], Path(entry["path"]), entry["branch"]
    start = entry.get("start") or repo_root
    if not (Path(start) / ".git").exists():  # that linked worktree is gone
        start = repo_root
    if tree.exists():  # a file, or a dir that appeared since: never overwrite it
        return None
    guarded = workspace_git(repo_root, worktree_add=True)
    if guarded is None:
        return None
    git, env = guarded
    try:
        with tree_rebuild_lock(tree):
            if tree.exists():  # rebuilt by whoever held the lock before us
                return None
            added = _rebuild(repo_root, tree, branch, git, env, start)
        if added is None:
            return None
        _retain_worktree_for_session(repo_root, str(tree), session_id, _retention_store())
    except (OSError, subprocess.SubprocessError) as exc:
        logger.warning("could not recreate worktree %s: %s", tree, exc)
        return None
    # The branch the tree is on now, so a later recovery restores this branch's commits.
    record_tui_worktree({"path": str(tree), "branch": added, "repo_root": repo_root, "start": start})
    return str(tree)


def _clear_old_tree(repo_root: str, tree: Path, git: str, env) -> None:
    """Under the rebuild lock, clear what an earlier tree left in git."""
    from hermes_cli.worktree_ops import _git_quiet
    # A deleted tree keeps its admin entry, locked when Hermes retained it for a session (an
    # earlier recovery did): unlock it so the prune drops it and the path can be added again.
    _git_quiet(["worktree", "unlock", str(tree)], repo_root, timeout=15, stdin=subprocess.DEVNULL, env=env, executable=git)
    # A staging tree an interrupted rebuild left behind still holds the branch: drop it (the
    # branch stays), or this rebuild would fall back to a fresh branch without its commits.
    for leftover in tree.parent.glob(f".{tree.name}.recreate-*"):
        _git_quiet(["worktree", "remove", "--force", str(leftover)], repo_root, timeout=60,
                   stdin=subprocess.DEVNULL, env=env, executable=git)
    _git_quiet(["worktree", "prune"], repo_root, timeout=15, stdin=subprocess.DEVNULL, env=env, executable=git)


def _rebuild(repo_root: str, tree: Path, branch: str, git: str, env, start: str) -> Optional[str]:
    """Check *tree* out on *branch* (a fresh branch from *start*'s HEAD when that one is checked out in
    another tree) -> the branch used, or None. The checkout is made beside *tree* and moved into
    place, so another chat in the same folder never sees a half-written one."""
    from hermes_cli.worktree_ops import _copy_worktree_includes, _git, _git_out, _git_quiet
    from hermes_cli.worktree_space import resolve_shortfall
    head = (_git_out(["rev-parse", "HEAD"], start) if start != repo_root else None) or "HEAD"
    staging = tree.with_name(f".{tree.name}.recreate-{os.urandom(3).hex()}")
    attempts = [(branch, [branch])] if _branch_exists(repo_root, branch) else [(branch, ["-b", branch, head])]
    fresh = f"{branch}-{os.urandom(3).hex()}"
    attempts.append((fresh, ["-b", fresh, head]))
    for index, (name, args) in enumerate(attempts):
        if not resolve_shortfall(repo_root, args[-1],
                                 anyway=f"recreate it yourself: git -C {repo_root} worktree add {tree} {' '.join(args)}"):
            return None
        if index == 0:
            # Until space is available, keep git's registration: Desktop has no launcher record for retries.
            tree.parent.mkdir(parents=True, exist_ok=True)
            _clear_old_tree(repo_root, tree, git, env)
        result = _git(["worktree", "add", str(staging), *args], repo_root, timeout=120,
                      stdin=subprocess.DEVNULL, env=env, executable=git)
        if result.returncode == 0:
            break
    else:
        logger.warning("could not recreate worktree %s: %s", tree, result.stderr.strip())
        return None
    try:
        _copy_worktree_includes(start, staging, repo_root)
        moved = _git(["worktree", "move", str(staging), str(tree)], repo_root, timeout=60,
                     stdin=subprocess.DEVNULL, env=env, executable=git)
        error = moved.stderr.strip() if moved.returncode != 0 else None
    except (OSError, subprocess.SubprocessError) as exc:
        error = str(exc)
    if error is not None:  # e.g. the folder appeared meanwhile: leave it, drop ours (not its branch)
        logger.warning("could not move recreated worktree into %s: %s", tree, error)
        _git_quiet(["worktree", "remove", "--force", str(staging)], repo_root, timeout=60,
                   stdin=subprocess.DEVNULL, env=env, executable=git)
        return None
    return name
