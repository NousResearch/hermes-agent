"""What the TUI's dock and live-session count show, as change signatures for ``live_work.changed``.

``subagent.list``, ``process.list`` and the live ``session.list`` project state this process holds in
memory, so no state.db write announces a move. The change watcher (tui_gateway/change_watcher.py) signs that
state on its tick and names the viewed sessions whose lists moved, so an idle TUI has nothing to poll for.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import logging
import sqlite3
import sys

from gateway.session_ancillary import session_owner_ids
from gateway.session_authorities import all_authorities
from gateway.session_active_list import awaiting_answer
from persistence.core.errors import PersistenceError

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class RosterRow:
    """One live session, as far as ``session.list`` shows or drops it. ``closing`` covers the gap between
    the last viewer leaving and its close being stored; ``draining`` covers a queued, unclaimed prompt."""
    profile_id: str
    session_id: str
    draining: bool
    running: bool
    asked: bool
    viewed: bool
    closing: bool
    detached: bool


@dataclass(frozen=True)
class LiveWorkSig:
    roster: tuple[RosterRow, ...] = ()
    #: ``{owner id: rows}``, keyed by the ids ``session_owner_ids`` answers for a session.
    owners: dict[str, tuple] = field(default_factory=dict)


def _process_rows(registry) -> list[tuple[str, tuple]]:
    """``(session_key, state)`` per process, the state changing whenever its ``process.list`` row does.
    Read under the registry's lock, as ``session_ancillary.process_snapshot`` does: ``list_sessions``
    refreshes recovered processes and writes checkpoints."""
    with registry._lock:
        return [(p.session_key, (p.id, p.exited, p.exited_at, p.exit_code, p.total_output_chars))
                for p in (*registry._running.values(), *registry._finished.values())]


def _owner_sigs() -> dict[str, tuple]:
    # A registry nobody imported holds no work.
    processes = sys.modules.get("terminal_backends.process_registry")
    subagents = sys.modules.get("agent.subagents.registry")
    sigs: dict[str, tuple] = {}
    for rows in (_process_rows(processes.process_registry) if processes else (),
                 subagents.work_rows() if subagents else ()):
        for owner, row in rows:
            sigs[owner] = (*sigs.get(owner, ()), row)
    return sigs


def _roster_row(authority, sid, live) -> RosterRow:
    running = live.event_stream.turn_segments is not None
    return RosterRow(authority.profile_id, sid, draining=live.task is not None and not live.task.done(),
                     running=running, asked=running and awaiting_answer(live, sid), viewed=bool(live.subscribers),
                     closing=live.detaching > 0, detached=live.detached)


def live_work_sig(runner) -> LiveWorkSig:
    return LiveWorkSig(tuple(_roster_row(authority, sid, live) for authority in all_authorities(runner)
                             for sid, live in list(authority.sessions.items())), _owner_sigs())


def live_work_payload(runner, before: LiveWorkSig, after: LiveWorkSig) -> dict | None:
    """``{roster, session_ids}``, or None when nothing a viewer lists moved. ``session_ids`` is absent when
    a lineage cannot be read: every client then re-reads, so a change is never dropped. Only viewed
    sessions are matched: ``authority.sessions`` can hold thousands, each match reading the store."""
    roster = before.roster != after.roster
    moved = {key for key in before.owners.keys() | after.owners.keys()
             if before.owners.get(key) != after.owners.get(key)}
    named = set()
    for authority in all_authorities(runner) if moved else ():
        for sid, live in list(authority.sessions.items()):
            if not live.subscribers:
                continue
            try:
                if moved & session_owner_ids(authority, sid, live):
                    named.add(sid)
            except (PersistenceError, sqlite3.Error, OSError, KeyError):
                logger.warning("live_work.changed: lineage of %s unreadable; telling every client", sid, exc_info=True)
                return {"roster": roster}
    return {"roster": roster, "session_ids": sorted(named)} if roster or named else None
