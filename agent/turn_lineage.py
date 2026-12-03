"""Whether a Hermes turn is an ancestor of this process.

A ``hermes chat -q`` a person typed is their own request; one a Hermes turn ran (a Kanban wake's
terminal command, a background process, a delegate, a Kanban worker) is not, even though it is the
same command line. The terminal tool stamps :data:`TURN_LINEAGE_ENV` on every command it runs, and a
``-q`` submission carries the answer to the gateway (``hermes_launched``), so the approval gate
treats that turn like the one that started it (``approval.gate``: no remote repository writes
under ``approvals.single_query_mode: deny``).

The marker only ever takes trust away. A command that strips it (``env -u``, ``unset``) still has
an ancestor that exec'd with it, so the ancestor chain is read too; a process whose environment
cannot be read is skipped, never counted as a person.
"""
from __future__ import annotations

import os
from collections.abc import Iterator, Mapping

import psutil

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


def _ancestor_environs() -> Iterator[Mapping[str, str]]:
    """The exec-time environment of each readable ancestor, nearest first."""
    try:
        ancestors = psutil.Process().parents()
    except psutil.Error:
        return
    for process in ancestors:
        try:
            yield process.environ()
        except psutil.Error:  # another user's or an exited process: nothing to read
            continue


def launched_by_hermes_turn() -> bool:
    """True when this process, or any ancestor's exec-time environment, carries a lineage marker."""
    return _carries_marker(os.environ) or any(_carries_marker(env) for env in _ancestor_environs())
