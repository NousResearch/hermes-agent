"""Bring back a ``hermes --tui -w`` worktree a resume needs (N8).

Quitting a clean, idle ``--tui -w`` session removes its tree and branch, but the session's policy
froze that cwd, and the owner refuses every turn in a missing directory (``workspace_unavailable``).
So the launcher records each tree it creates in the profile's ``tui_worktrees.json``, and a resume
whose session cwd is such a missing tree recreates it at the same path before attaching: from its
branch when that still exists, else a new branch of the same name from the repo's current HEAD.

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
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

_RECORD_NAME = "tui_worktrees.json"
_MAX_RECORDS = 500
_holder = threading.local()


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
                                            "repo_root": str(wt_info["repo_root"])}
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
    from hermes_cli._subprocess_compat import noninteractive_repo_git_env
    from hermes_cli.worktree_ops import _git
    env = noninteractive_repo_git_env(str(repo))
    if env is None:
        return ""
    try:
        listed = _git(["worktree", "list", "--porcelain"], str(repo), timeout=15,
                      stdin=subprocess.DEVNULL, env=env)
    except (OSError, subprocess.SubprocessError):
        return ""
    fields = listed.stdout.splitlines() if listed.returncode == 0 else []
    for at, field in enumerate(fields):
        if field.startswith("worktree ") and _key(field[len("worktree "):]) == _key(tree):
            branch = next((f for f in fields[at + 1:at + 4] if f.startswith("branch ")), "")
            return branch[len("branch refs/heads/"):] if branch.startswith("branch refs/heads/") else ""
    return ""


def _recorded_tree_for(cwd: str) -> Optional[dict]:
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
            return _hermes_tree(candidate, entry.get("path"), entry.get("repo_root"), entry.get("branch"))
        repo = candidate.parent.parent
        if candidate.parent.name == ".worktrees" and (repo / ".git").exists():
            return _hermes_tree(candidate, candidate, repo, _registered_branch(repo, candidate))
    return None


def _branch_exists(repo_root: str, branch: str) -> bool:
    from hermes_cli.worktree_ops import _git
    result = _git(["rev-parse", "--verify", "--quiet", f"refs/heads/{branch}"], repo_root)
    return result.returncode == 0


def recreate_tui_worktree(cwd: str, session_id: str) -> Optional[str]:
    """Recreate the recorded tree a session's missing *cwd* names -> its path, or None.

    Reuses the branch when it survived (its commits come back), else makes it again from the repo's
    current HEAD. The tree is locked for the session so the stale-tree prune keeps it. Never raises.
    """
    if not cwd or os.path.isdir(cwd):
        return None
    entry = _recorded_tree_for(cwd)
    if entry is None:
        return None
    from hermes_cli._subprocess_compat import noninteractive_repo_git_env
    from hermes_cli.worktree_ops import (
        _copy_worktree_includes,
        _git,
        _git_quiet,
        _retain_worktree_for_session,
        _retention_store,
    )

    repo_root, tree, branch = entry["repo_root"], Path(entry["path"]), entry["branch"]
    if tree.exists():  # a file, or a dir that appeared since: never overwrite it
        return None
    env = noninteractive_repo_git_env(repo_root)
    if env is None:
        return None
    try:
        # A tree deleted by hand leaves its admin entry; drop it so the path can be added again.
        _git_quiet(["worktree", "prune"], repo_root, timeout=15, stdin=subprocess.DEVNULL, env=env)
        tree.parent.mkdir(parents=True, exist_ok=True)
        attempts = ([[str(tree), branch]] if _branch_exists(repo_root, branch)
                    else [[str(tree), "-b", branch, "HEAD"]])
        # The old branch may be checked out in another tree: start the new tree on a fresh branch.
        attempts.append([str(tree), "-b", f"{branch}-{os.urandom(3).hex()}", "HEAD"])
        for args in attempts:
            result = _git(["worktree", "add", *args], repo_root, timeout=120, stdin=subprocess.DEVNULL, env=env)
            if result.returncode == 0:
                break
        else:
            logger.warning("could not recreate worktree %s: %s", tree, result.stderr.strip())
            return None
        _copy_worktree_includes(repo_root, tree)
        _retain_worktree_for_session(repo_root, str(tree), session_id, _retention_store())
    except (OSError, subprocess.SubprocessError) as exc:
        logger.warning("could not recreate worktree %s: %s", tree, exc)
        return None
    return str(tree)
