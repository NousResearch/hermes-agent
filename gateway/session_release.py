"""★ ``hermes sessions release``: free a session that will never finish its turn.

★ #171456. A turn claimed and lost inside ONE epoch kept its admission row ``started``
  forever: the boot-time fence (``recover_session_inputs``) demoted only a claim from ANOTHER
  epoch, and the epoch only advances when a DIFFERENT owner takes the store. The leaked row
  then

    - named the dead session as in-flight work on every drain report, so a NORMAL restart
      waited for it indefinitely (a forced restart was the only way out), and
    - blocked every admission queued behind it (the FIFO refuses to claim past a ``started``
      head), so the conversation could never run again.

★ This is the THREE-MINUTE disposition for that class of accident, before PR-1 lands: it clears
  the live execution stamp and settles the dead claim, and it refuses (fail-closed) to touch a
  session that is still open — a live session's turn may still be running, and settling it would
  discard a real answer.

★ ONE definition of "the conversation is over", shared with the mount plan
  (gateway/session_route_recovery._mount_plan) and with the storage fence
  (persistence/sqlite/authority/_admission_store.recover_session_inputs): a row ended for a
  deliberate BOUNDARY reason (a reset, a rotation, a suspension). An accidental end
  (``agent_close``, ``ws_orphan_reap``) leaves the conversation resumable, and a COMPRESSION root
  is the lineage root every turn's admission binds to — neither may be released by hand.

★ Every action is audited (who, when, which session, the state before and after).
"""

from __future__ import annotations

import json
import logging
import os
import time
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

#: The audit trail's file, under the profile's home.
_AUDIT_NAME = "sessions-release.log"
_AUDIT_MAX_BYTES = 4 * 1024 * 1024
_AUDIT_BACKUPS = 3


def _audit_path() -> Path:
    from hermes_constants import get_hermes_home
    return Path(get_hermes_home()) / "logs" / _AUDIT_NAME


def _audit(event: str, **fields: Any) -> None:
    """Append one audit line. A write failure is logged but never raises: the release itself
    already happened, and a broken audit file must not turn it into a failure."""
    try:
        entry = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "event": event, **fields}
        path = _audit_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            if path.stat().st_size > _AUDIT_MAX_BYTES:
                for i in range(_AUDIT_BACKUPS - 1, 0, -1):
                    src = path.with_name(f"{path.name}.{i}")
                    if src.exists():
                        os.replace(src, path.with_name(f"{path.name}.{i + 1}"))
                os.replace(path, path.with_name(f"{path.name}.1"))
        except OSError:
            pass
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False, default=str) + "\n")
    except Exception:
        logger.warning("sessions release audit log write failed", exc_info=True)


def _session_state(authority, session_id) -> dict[str, Any]:
    """What the release would change: the live execution stamp and the pending admission rows."""
    live = authority.sessions.get(session_id)
    execution = {}
    if live is not None:
        execution = dict(getattr(getattr(live, "event_stream", None), "execution", None) or {})
    return {
        "session_id": session_id,
        "mounted": live is not None,
        "execution": execution,
        "execution_generation": execution.get("execution_generation"),
        "admission_id": execution.get("admission_id"),
    }


def release_session(authority, session_id: str, *, actor: str = "operator") -> dict[str, Any]:
    """Release one session: clear its execution stamp and settle its dead claim.

    Fail-closed: only a session whose conversation is OVER (a deliberate boundary end) may be
    released. A live session is refused — its turn may still be running, and settling it would
    throw away a real answer.

    Returns the before and after state so the caller can report exactly what changed.
    """
    from persistence.conversation.sessions import BOUNDARY_END_REASONS
    from gateway.session_persistence import authority_persistence

    store = authority_persistence(authority)
    row = store.sessions.get(session_id)
    if row is None:
        _audit("release_refused", actor=actor, session_id=session_id, reason="not_found")
        raise ReleaseRefused(f"No session {session_id!r} in this profile's store.")

    ended = row.ended_at is not None
    boundary = row.end_reason in BOUNDARY_END_REASONS
    if not (ended and boundary):
        _audit("release_refused", actor=actor, session_id=session_id,
               reason="not_ended" if not ended else "not_a_boundary",
               end_reason=row.end_reason, ended_at=row.ended_at)
        raise ReleaseRefused(
            f"Refusing to release {session_id!r}: its conversation is not over "
            f"(ended={ended}, end_reason={row.end_reason!r}). Only a session ended for a "
            f"deliberate boundary ({', '.join(sorted(BOUNDARY_END_REASONS))}) may be released.")

    before = _session_state(authority, session_id)

    # ① The live stamp: this is what the drain report publishes as in-flight work.
    cleared = False
    live = authority.sessions.get(session_id)
    if live is not None:
        execution = dict(getattr(getattr(live, "event_stream", None), "execution", None) or {})
        if execution:
            try:
                with live.event_stream.lock:
                    live.event_stream.execution = {}
                    live.event_stream.turn_segments = None
                cleared = True
            except Exception:
                logger.warning("Releasing %s could not clear its execution stamp", session_id,
                               exc_info=True)

    # ② The dead claim: it blocks every admission queued behind it.
    settled = []
    for admission in store.admissions.list(session_id=session_id, pending_only=True):
        if admission.status not in {"started", "unknown"}:
            continue
        try:
            store.admissions.settle(epoch=authority.epoch, admission_id=admission.admission_id,
                                    generation=admission.generation, outcome="interrupted")
            settled.append(admission.admission_id)
        except Exception:
            logger.warning("Releasing %s could not settle admission %s", session_id,
                           admission.admission_id, exc_info=True)

    after = _session_state(authority, session_id)
    _audit("released", actor=actor, session_id=session_id,
           end_reason=row.end_reason, ended_at=row.ended_at,
           before=before, after=after,
           stamp_cleared=cleared, admissions_settled=settled)
    return {"session_id": session_id, "before": before, "after": after,
            "stamp_cleared": cleared, "admissions_settled": settled}


class ReleaseRefused(Exception):
    """The release was refused: the session is not one that may be released."""


async def release_session_command(authority, session_id: str, *, actor: str = "operator") -> dict[str, Any]:
    """The loop-side entry: settle the claim off the owner loop, the way the other session
    commands do (``tracked_write``), so a held SQLite writer never stalls the gateway."""
    from gateway.session_runtime_workers import tracked_write
    from functools import partial

    loop = __import__("asyncio").get_running_loop()

    def _work():
        return release_session(authority, session_id, actor=actor)

    return await tracked_write(authority, loop.run_in_executor(None, _work))
