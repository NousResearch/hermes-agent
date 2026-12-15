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
import re
import shutil
import subprocess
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
    from terminal_backends.terminal_scope import TerminalPolicyUnavailable, terminal_env

    try:
        backend = terminal_env("TERMINAL_ENV", "local")
    except TerminalPolicyUnavailable as exc:
        raise RunWorktreeError("cannot verify the local terminal backend") from exc
    if backend.strip().lower() not in ("", "local"):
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
    mapped = Path(info["workdir"])
    if not mapped.is_dir() or mapped.resolve() != mapped:
        run_tree.finalize_subagent_worktree(info, reason="missing cron directory")
        raise RunWorktreeError("worktree directory is missing or redirected in the committed checkout")
    if not _change_lock(info, "lock", "--reason", f"hermes pid={os.getpid()}"):
        run_tree.finalize_subagent_worktree(info, reason="cron lock failed")
        raise RunWorktreeError("could not lock the run worktree against cleanup")
    logger.info("Job '%s': isolated run in worktree %s (branch %s)", job["id"], info["path"], info["branch"])
    return info


def _change_lock(info: dict[str, str], action: str, *args: str) -> bool:
    try:
        result = run_tree._run_git(["worktree", action, *args, info["path"]], cwd=info["repo_root"])
        return result.returncode == 0
    except (OSError, subprocess.SubprocessError):
        logger.warning("Cannot %s cron worktree", action, exc_info=True)
        return False


def stage_run_media(info: dict[str, str], response: str) -> str:
    """Queued deliveries persist paths, not bytes. Stage approved files before archival."""
    from agent.outbound_files import _open_nofollow
    from gateway.platforms.base import BasePlatformAdapter, get_document_cache_dir, validate_media_delivery_path

    root = Path(info["path"]).resolve()
    media, _ = BasePlatformAdapter.extract_media(response)
    staged = {}
    for path, _ in media:
        if not Path(path).is_relative_to(root):
            continue
        approved = validate_media_delivery_path(path)
        if not approved or not Path(approved).is_relative_to(root):
            continue
        source = Path(approved)
        target = get_document_cache_dir() / f"doc_{uuid.uuid4().hex}_{source.name.replace('@', '_')}"
        with _open_nofollow(approved) as src:
            if (validate_media_delivery_path(path) != approved
                    or not os.path.samestat(os.fstat(src.fileno()), source.stat())):
                raise RunWorktreeError("attachment changed while preparing delivery")
            with target.open("xb") as dst:
                shutil.copyfileobj(src, dst)
        staged[path] = str(target)
    if not staged:
        return response
    # Longest first: two attachments may share a filename prefix.
    pattern = "|".join(re.escape(path) for path in sorted(staged, key=len, reverse=True))
    return re.sub(pattern, lambda match: staged[match[0]], response)


def close_run_worktree(info: dict[str, str]) -> Optional[str]:
    """Finish this run's tree: reclaim it when clean, keep the work for review otherwise.
    Returns a one-line note for the user when work was kept, else None."""
    from hermes_cli.worktree_sweep import live_process_pids

    if not _change_lock(info, "unlock"):
        return f"[Worktree] Could not unlock {info['path']}; kept for review."
    if live_process_pids([info["path"]]):
        return f"[Worktree] Kept {info['path']}: a process still uses it."
    payload = run_tree.finalize_subagent_worktree(info, reason="cron run finished")
    if payload.get("pruned") and not payload.get("archive"):
        return None
    note = payload.get("note") or f"Worktree kept at {payload['path']} (branch {payload['branch']})."
    logger.info("cron run worktree kept: %s", note)
    return f"[Worktree] {note}"
