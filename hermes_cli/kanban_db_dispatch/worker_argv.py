# house: t_5fb601f5 — the kanban worker's launch argv lives behind one builder
"""The worker client's argv and its systemd wrap, moved out of the package ``__init__``
per the code-health FILE_LINES ratchet (topic module in the ``<stem>/`` package, same
facade pattern as ``spawnability.py``):

* ``_worker_argv`` — the bare ``sys.executable -P -m hermes_cli.kanban_worker_client``.
  ``-P`` keeps cwd out of ``sys.path``: cwd is the task's workspace, and a workspace
  that is itself a Hermes checkout (any worktree of the project clone) would otherwise
  shadow the pinned PYTHONPATH tree and boot the workspace's own ``hermes_bootstrap``,
  which refuses to start with no committed dependency environment — the 2026-12-11
  crash-park cluster (three cards, one fingerprint). The pattern is
  ``tui_gateway/slash_worker_client.py``.
* ``_restart_safe_worker_argv`` — the restart-safe systemd scope wrap.

Both names stay re-exported from ``hermes_cli.kanban_db_dispatch`` because callers and
tests pin them there; ``_default_spawn`` calls them through the facade's globals so a
monkeypatch of the facade name still takes. Like ``spawnability.py``, imports nothing
from ``hermes_cli`` at import time (no cycle).
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Optional

if TYPE_CHECKING:
    from hermes_cli.kanban_db import Task


def _worker_argv(task: Task, profile_arg: str, hermes_home: Optional[str]) -> list[str]:
    """The profile owner executes; this subprocess only waits for its receipt."""
    import sys
    # -P keeps cwd out of sys.path: cwd is the task's workspace, and a workspace that
    # is itself a Hermes checkout (any worktree of the project clone) would shadow the
    # pinned PYTHONPATH tree and boot the workspace's own hermes_bootstrap, which
    # refuses to start with no committed dependency environment (t_5fb601f5).
    return [sys.executable, "-P", "-m", "hermes_cli.kanban_worker_client"]


def _restart_safe_worker_argv(task: Task, command: list[str]) -> list[str]:
    """Wrap a systemd-hosted dispatcher's worker in the shared restart-safe scope.

    Kanban workers are long-lived agentic runs that outlive the dispatcher
    tick, so they never take cron's degraded mode under the managed gateway:
    ``require_restart_safe_scope=True`` makes the helper raise
    ``RestartSafeScopeUnavailable`` there (an infrastructure spawn failure the
    dispatcher does not charge to the card). Under any other systemd unit
    (``Type=oneshot`` dispatch timers, #113612) ``outlives_parent=True`` gets the
    worker its own scope so the unit's cgroup teardown cannot kill it.
    """
    from tools.process_registry import restart_safe_gateway_child_argv

    if task.current_run_id is None:
        # Outside managed systemd this is harmless, but a managed dispatch must
        # never mint an untraceable worker.  Check topology through the shared
        # helper first, using a placeholder suffix that cannot be launched.
        dispatch = restart_safe_gateway_child_argv(
            command,
            unit_suffix=f"kanban-{task.id}-run-missing",
            require_restart_safe_scope=True,
            outlives_parent=True,
        )
        if dispatch.mode != "in_process":
            raise RuntimeError(
                "cannot create restart-safe systemd scope for Kanban worker: "
                "the claimed task has no current run id"
            )
        return command

    return restart_safe_gateway_child_argv(
        command,
        unit_suffix=f"kanban-{task.id}-run-{task.current_run_id}",
        require_restart_safe_scope=True,
        outlives_parent=True,
    ).argv
