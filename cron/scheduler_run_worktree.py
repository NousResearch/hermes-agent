"""Per-run worktree isolation for cron jobs that set ``worktree: true``.

A scheduled ``workdir`` only says where a job runs; two runs (a manual run overlapping a scheduled
one, or two jobs sharing a repo) would otherwise edit the same checkout, including whatever the
user left unsaved there. With ``worktree`` each agent run gets a disposable git worktree off the
repo's committed HEAD, made and finished by the delegation primitive
(``agent/subagents/worktree.py``): a run that leaves commits or edits is archived with its branch
kept for review, a clean run is removed. Pre-run and no-agent scripts still run in ``workdir``.

Isolation fails CLOSED: a job asked for it, so when no tree can be made the run fails with the
reason instead of falling back to the shared checkout.
"""

from __future__ import annotations

import logging
import os
import uuid
from pathlib import Path
from typing import Optional

from agent.subagents import worktree as run_tree

logger = logging.getLogger(__name__)


class RunWorktreeError(RuntimeError):
    """The job asked for an isolated worktree and none could be made."""


def open_run_worktree(job: dict, workdir: Optional[str], run_label: Optional[str]) -> dict[str, str]:
    """Create this run's tree -> the primitive's info plus ``workdir`` (the job's workdir mapped into
    the tree). Raises :class:`RunWorktreeError` naming why isolation is impossible."""
    if not workdir:
        raise RunWorktreeError("worktree isolation needs the job's workdir, which is unset or no longer exists")
    if not run_tree.local_backend_active():
        raise RunWorktreeError("worktree isolation needs the local terminal backend")
    repo_root = run_tree.resolve_repo_root(workdir)
    if not repo_root:
        raise RunWorktreeError(f"worktree isolation needs a git repository, and {workdir} is not inside one")
    run_id = f"{job['id']}-{(run_label or uuid.uuid4().hex)[-8:]}"
    info = run_tree.create_subagent_worktree(workdir, run_id, kind="cron")
    if info is None:
        raise RunWorktreeError(f"could not create a worktree in {repo_root} (see the gateway log)")
    relative = os.path.relpath(Path(workdir).resolve(), Path(repo_root).resolve())
    info["workdir"] = info["path"] if relative == "." else str(Path(info["path"], relative))
    logger.info("Job '%s': isolated run in worktree %s (branch %s)", job["id"], info["path"], info["branch"])
    return info


def close_run_worktree(info: dict[str, str]) -> Optional[str]:
    """Finish this run's tree: reclaim it when clean, keep the work for review otherwise.
    Returns a one-line note for the user when work was kept, else None."""
    payload = run_tree.finalize_subagent_worktree(info, reason="cron run finished")
    if payload.get("pruned") and not payload.get("archive"):
        return None
    note = payload.get("note") or f"Worktree kept at {payload['path']} (branch {payload['branch']})."
    logger.info("cron run worktree kept: %s", note)
    return f"[Worktree] {note}"
