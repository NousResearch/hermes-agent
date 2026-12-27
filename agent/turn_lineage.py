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
import uuid
from collections.abc import Mapping, MutableMapping

from agent.delegation_context import DELEGATED_CHILD_ENV_MARKER

TURN_LINEAGE_ENV = "HERMES_TURN_LINEAGE"
# Set only on processes Hermes spawns for its own work: the terminal tool's commands, a delegate's
# descendants, a Kanban worker.
_LINEAGE_MARKERS = (TURN_LINEAGE_ENV, DELEGATED_CHILD_ENV_MARKER, "HERMES_KANBAN_TASK")


# This process's card attempt (``bind_attempt``), or "": the marker's value on everything it starts.
_attempt = ""


def bind_attempt() -> None:
    """Give this process's children a marker value of their own, so ``end_attempt_processes`` can tell
    them from every other process, whatever group or session they moved to."""
    global _attempt
    _attempt = uuid.uuid4().hex


def mark_turn_child_env(env: dict[str, str]) -> dict[str, str]:
    """Stamp a child environment as spawned by a Hermes turn; returns *env*. A Hermes process that an
    attempt's command runs passes that attempt on to its own commands."""
    env[TURN_LINEAGE_ENV] = _attempt or os.environ.get(TURN_LINEAGE_ENV) or "1"
    return env


def outlive_attempt(env: MutableMapping[str, str]) -> None:
    """Keep an inherited marker in *env* but not whose attempt it was: the process it is for (a
    ``persist_on_release`` job, a host service, another card's worker) must survive that attempt."""
    if TURN_LINEAGE_ENV in env:
        env[TURN_LINEAGE_ENV] = "1"


def end_attempt_processes() -> None:
    """Called by an attempt's process right before it exits: end what the attempt started, also
    background jobs, daemons and tools that opened their own group or session.

    The proof is the marker each process carries itself, so a reused pid or a stranger never matches.
    POSIX hands the groups to the owner-death supervisor (TERM, 3 s, KILL), which acts once we are gone
    and can start nothing more. A host service one of the commands started serves everyone and stays."""
    import psutil

    from hermes_cli.process_identity import host_service_pids, own_process_groups
    if not _attempt:
        return
    spared = {os.getpid(), *host_service_pids()}
    handed: set[int] = set()
    while True:
        groups = set()
        for proc in psutil.process_iter():
            try:
                if proc.pid in spared or proc.environ().get(TURN_LINEAGE_ENV) != _attempt:
                    continue
                if os.name == "nt":
                    proc.kill()
                else:
                    groups.add(os.getpgid(proc.pid))
            except (psutil.Error, OSError, SystemError):  # gone, a zombie, or another user's
                continue
        if groups <= handed:
            return
        own_process_groups(groups)
        handed |= groups  # once more: a command may have started another while we looked


def _carries_marker(environ: Mapping[str, str]) -> bool:
    return any(name in environ for name in _LINEAGE_MARKERS)


def launched_by_hermes_turn() -> bool:
    """True when this process's own environment carries a Hermes lineage marker."""
    return _carries_marker(os.environ)
