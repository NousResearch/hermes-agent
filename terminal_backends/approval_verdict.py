"""The terminal's pre-exec approval verdict and the project scope it may carry to execution.

:class:`ApprovalVerdict` is the outcome of ``terminal_tool``'s guard pass. An approval that relied on
project scope (a ``project`` answer or a saved project grant) carries ``project_binding`` and holds only
where it was given: :func:`guard_workspace` names the host directory the guards key on, and the check
:func:`project_check_for` returns refuses the run right before it starts (after any approval wait) unless
it starts in that same project on the same profile. Every step fails closed on what it cannot confirm.
"""

import functools
import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

from approval.context import get_current_session_key
from approval.gate import project_binding_holds
from approval.project_grants import command_workspace

logger = logging.getLogger(__name__)

PROJECT_BINDING_REFUSED = (
    "BLOCKED: this command was approved for one project only, and it can no longer be confirmed to run "
    "in that project{why}. The command did not run. Do NOT retry it from another directory; ask the user "
    "to approve it again where it should run."
)

# A project check: the refusal JSON when the run may not start in the given cwd, else None.
ProjectCheck = Callable[[str], Optional[str]]


@dataclass
class ApprovalVerdict:
    """Outcome of the pre-exec guard pass.

    ``note`` is the audit note attached to the result. ``approved_run`` is True
    when a human approved it or its caller vetted it via ``force``; it drives
    the clean-interrupt-slate clear before ``env.execute`` so an approved command
    can't be SIGINT-killed by a bit that landed during the approval-wait.
    """
    note: Optional[str] = None
    approved_run: bool = False
    # Set when the approval relied on project scope (a ``project`` answer or a saved project grant):
    # the run is refused unless it starts in that same project on the same profile (see module doc).
    project_binding: Optional[dict] = None


def guard_workspace(env_type: str, resolve_cwd: Callable[[], str]) -> str:
    """The host directory project-scoped approvals key on, resolved the way the run resolves its cwd
    (``resolve_cwd``), or "" (project scope neither offered nor reused). Only the local backend has a
    host path to name; a relative cwd (``workdir="sub"``) resolves against the shell's cwd, not this
    process's, so it names none, and a cwd that cannot be resolved names none either (fails toward a
    normal prompt)."""
    if env_type != "local":
        return ""
    try:
        resolved = resolve_cwd()
    except Exception:
        logger.debug("terminal: no project workspace for this command", exc_info=True)
        return ""
    # Bash cd is logical: link/.. can enter a different tree than realpath.
    # Decline project scope without changing the caller's ordinary cwd semantics.
    if not isinstance(resolved, str) or not os.path.isabs(resolved) or ".." in Path(resolved).parts:
        return ""
    return resolved


def guarded_verdict(run_guards: Callable[[], ApprovalVerdict], *, env_type: str, resolve_cwd: Callable[[], str],
                    blocked: Callable[[str], str]) -> tuple[ApprovalVerdict, Optional[ProjectCheck]]:
    """Run the guard pass (``run_guards``) in the command's project workspace and return its verdict
    with the execution-time project check (None unless the approval relied on project scope)."""
    guard_cwd = guard_workspace(env_type, resolve_cwd)
    with command_workspace(guard_cwd):
        verdict = run_guards()
    return verdict, project_check_for(verdict, env_type=env_type, guard_cwd=guard_cwd, blocked=blocked)


def project_check_for(verdict: ApprovalVerdict, *, env_type: str, guard_cwd: str,
                      blocked: Callable[[str], str]) -> Optional[ProjectCheck]:
    """The execution-time check for a project-scoped *verdict* (None when it carries no binding).
    ``blocked(message)`` builds the refusal result JSON."""
    if verdict.project_binding is None:
        return None
    return functools.partial(_project_binding_refusal, verdict.project_binding, env_type=env_type,
                             guard_cwd=guard_cwd, blocked=blocked)


def _project_binding_refusal(binding: dict, run_cwd: str, *, env_type: str, guard_cwd: str,
                             blocked: Callable[[str], str]) -> Optional[str]:
    """Blocked-result JSON when a project-scoped approval does not hold for the directory the command
    is about to start in, else None. Rechecked at execution (after any approval wait): the cwd must be
    the absolute local directory the guard checked, and that directory's project and profile must
    still be the approved ones. Fails closed on anything it cannot confirm."""
    why = ""
    if env_type != "local" or not guard_cwd or not os.path.isabs(guard_cwd):
        why = " (no local working directory to check)"
    elif run_cwd != guard_cwd:
        why = " (its working directory changed while it waited)"
    else:
        with command_workspace(run_cwd):
            if not project_binding_holds(binding, get_current_session_key()):
                why = " (the project, profile or project approval changed)"
    if not why:
        return None
    logger.warning("terminal: project-scoped approval refused at execution%s (guarded %r, run %r)",
                   why, guard_cwd, run_cwd)
    return blocked(PROJECT_BINDING_REFUSED.format(why=why))


def background_workdir(check: Optional[ProjectCheck], resolve_cwd: Callable[[], str],
                       workdir: Optional[str]) -> tuple[Optional[str], Optional[str]]:
    """``(refusal JSON or None, workdir to spawn in)`` for a background run. Without a project check
    the caller's ``workdir`` is unchanged; with one, the run's cwd is resolved and checked, then pinned:
    the spawn neither re-reads the session cwd nor falls back to a parent (a named workdir is never
    swapped)."""
    if check is None:
        return None, workdir
    run_cwd = resolve_cwd()
    refused = check(run_cwd)
    return refused, (workdir if refused is not None else run_cwd)
