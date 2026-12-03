"""Whether a Hermes turn is an ancestor of this process.

A ``hermes chat -q`` a person typed is their own request; one a Hermes turn ran (a Kanban wake's
terminal command, a background process, a delegate, a Kanban worker) is not, even though it is the
same command line. The terminal tool stamps :data:`TURN_LINEAGE_ENV` on every command it runs, and a
``-q`` submission carries the answer to the gateway (``hermes_launched``), so the approval gate
treats that turn like the one that started it (``approval.gate``: no remote repository writes
under ``approvals.single_query_mode: deny``).

The marker only ever takes trust away. A command that strips it (``env -u``, ``unset``) still has
an ancestor that exec'd with it, so the ancestor chain is read too, and a gateway runtime ancestor
(``gateway run``, or ``gateway restart``'s in-process fallback) counts on its own: ``exec`` replacing
the stamped shell leaves the gateway as the parent. A process whose environment cannot be read is
skipped, never counted as a person. A stripped command that outlives its shell (a trailing ``&``,
``setsid``) reparents away from both and is not seen.
"""
from __future__ import annotations

import os
from collections.abc import Iterator, Mapping

import psutil

from agent.delegation_context import DELEGATED_CHILD_ENV_MARKER
from gateway.status import looks_like_gateway_runtime_command_line

TURN_LINEAGE_ENV = "HERMES_TURN_LINEAGE"
# Set only on processes Hermes spawns for its own work: the terminal tool's commands, a delegate's
# descendants, a Kanban worker.
_LINEAGE_MARKERS = (TURN_LINEAGE_ENV, DELEGATED_CHILD_ENV_MARKER, "HERMES_KANBAN_TASK")


def mark_turn_child_env(env: dict[str, str]) -> dict[str, str]:
    """Stamp a child environment as spawned by a Hermes turn; returns *env*."""
    env[TURN_LINEAGE_ENV] = "1"
    return env


def _carries_marker(environ: Mapping[str, str]) -> bool:
    return any(name in environ for name in _LINEAGE_MARKERS)


def _hermes_ancestors() -> Iterator[bool]:
    """For each readable ancestor, nearest first: whether it is a gateway or exec'd with a marker."""
    try:
        ancestors = psutil.Process().parents()
    except psutil.Error:
        return
    for process in ancestors:
        try:
            yield (looks_like_gateway_runtime_command_line(" ".join(process.cmdline()))
                   or _carries_marker(process.environ()))
        except psutil.Error:  # another user's or an exited process: nothing to read
            continue


def launched_by_hermes_turn() -> bool:
    """True when this process carries a lineage marker, or an ancestor is a gateway or exec'd with one."""
    return _carries_marker(os.environ) or any(_hermes_ancestors())
