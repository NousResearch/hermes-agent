"""Whether a Hermes turn started this process.

A ``hermes chat -q`` a person typed is their own request; one a Hermes turn ran (a Kanban wake's
terminal command, a background process, a delegate, a Kanban worker) is not, even though it is the
same command line. The terminal tool stamps :data:`TURN_LINEAGE_ENV` on every command it runs, and a
``-q`` submission carries the answer to the gateway (``hermes_launched``), so the approval gate
treats that turn like the one that started it (``approval.gate``: no remote repository writes
under ``approvals.single_query_mode: deny``).

The marker only ever takes trust away, and only this process's own environment is read: the
parent process tree is never walked, so a person's shell is never refused because some ancestor
was Hermes. A command that deliberately strips the marker (``env -u``, ``unset``) reads as a person;
that is evasion, not an unwatched turn doing ordinary work, and is out of scope.
"""
from __future__ import annotations

import os
from collections.abc import Mapping

from agent.delegation_context import DELEGATED_CHILD_ENV_MARKER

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


def launched_by_hermes_turn() -> bool:
    """True when this process's own environment carries a Hermes lineage marker."""
    return _carries_marker(os.environ)
