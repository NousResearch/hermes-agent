"""Forensic hints attached to an abandoned-delegation recovery event.

When the owner process dies (OOM-kill, crash) before a background child records a
terminal result, the recovery event used to carry only "outcome unknown" plus the
transcript paths — the parent then had to open files to find out where the child
got to. These helpers put the last lines of each live transcript and a one-line git
snapshot of the owner's working directory INTO the event so the parent can decide
whether to continue or re-dispatch without forensics. Everything here is best-effort
and bounded: a missing file, a non-git cwd or a slow git never fails recovery.
"""

from __future__ import annotations

import os
import subprocess
from typing import Any, Dict, Optional

from hermes_cli._subprocess_compat import harden_git_argv, workspace_git

TAIL_LINES = 20
TAIL_CHARS = 2_000
_GIT_TIMEOUT_S = 5


def transcript_tail(path: str, *, lines: int = TAIL_LINES, chars: int = TAIL_CHARS) -> Optional[str]:
    """Last ``lines`` lines (at most ``chars`` characters) of a live transcript; None when unreadable."""
    try:
        with open(path, "rb") as fh:
            fh.seek(0, os.SEEK_END)
            size = fh.tell()
            fh.seek(max(0, size - chars * 4))  # a few bytes per char of headroom; bounded read
            raw = fh.read().decode("utf-8", errors="replace")
    except OSError:
        return None
    tail = "\n".join(raw.splitlines()[-lines:]).strip()
    if len(tail) > chars:
        tail = "…" + tail[-chars:]
    return tail or None


def transcript_tails(paths: dict[str, str]) -> dict[str, str]:
    return {index: tail for index, path in (paths or {}).items() if (tail := transcript_tail(path))}


def cleared_transcript_tails(store: Any, task: dict[str, Any]) -> dict[str, str]:
    """Tails of *task*'s transcripts minus any whose child session is meeting-tagged (WORK-043): a recovery event
    lands in the parent, where unrelated search would find meeting text the parent's tags do not cover. A child whose
    tags cannot be read is withheld too. A row dispatched before ``task_sessions`` was recorded keeps every tail."""
    paths, sessions = task.get("task_transcripts") or {}, task.get("task_sessions")
    if isinstance(sessions, dict):
        parent = task.get("parent_session_id")
        paths = {index: path for index, path in paths.items() if _cleared(store, parent, sessions.get(str(index)))}
    return transcript_tails(paths)


def _cleared(store: Any, parent_id: Any, session_id: Any) -> bool:
    """True when every meeting tag the child's log can hold is already on the receiving parent's lineage. The log
    outlives compression, so it covers the dispatch-time segment's lineage AND every continuation segment after it."""
    if not isinstance(session_id, str) or not session_id or store is None:
        return False
    from agent import meeting_recall
    try:
        child = meeting_recall._lineage_tags(store, session_id)
        for edge in store.sessions.descendants(session_id):
            child |= meeting_recall._own_tags(store, edge.session_id)
        return not child or (isinstance(parent_id, str) and child <= meeting_recall._lineage_tags(store, parent_id))
    except Exception:  # health: allow BLE001 -- fail closed on any store error; never log private transcript data
        return False


def git_state_hint(cwd: Optional[str]) -> Optional[str]:
    """``branch @ sha (N uncommitted file(s))`` for the owner's cwd; None when not a git checkout."""
    if not cwd or not os.path.isdir(cwd):
        return None

    # noninteractive_repo_git_env (GHSA-7x36-8jrh-v4pw): runs unattended in the owner's repo and
    # ``status`` refreshes the index, which executes a repo-configured ``core.fsmonitor`` and clean filters.
    guarded = workspace_git(cwd)
    if guarded is None:
        return None
    git, env = guarded

    def run(*args: str) -> Optional[str]:
        try:
            out = subprocess.run([git, "-C", cwd, *harden_git_argv(args)], capture_output=True,
                                 text=True, encoding="utf-8", errors="replace",
                                 stdin=subprocess.DEVNULL, timeout=_GIT_TIMEOUT_S, env=env, check=False)
        except (OSError, subprocess.SubprocessError):
            return None
        return out.stdout if out.returncode == 0 else None

    head = run("log", "-1", "--format=%h %s")
    if head is None:
        return None
    branch = (run("rev-parse", "--abbrev-ref", "HEAD") or "?").strip()
    status = run("status", "--porcelain")
    dirty = len(status.splitlines()) if status is not None else "?"
    return f"{branch} @ {head.strip()} ({dirty} uncommitted file(s)) in {cwd}"
