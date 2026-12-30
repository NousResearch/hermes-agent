"""Mission auto-archive (C5): orchestrator-side session archival.

The mission supervisor calls these helpers at cycle end (completed subagent
children of the executor session) and on terminal verdicts (the mission's
session set: executor session + its subagent children + recorded evaluator
session ids). Only the session lifecycle API is used:

- ``set_archived(session_id, True)`` — the deliberate archive (soft-hide;
  messages kept; clears ``auto_archived``); restore is
  ``set_archived(session_id, False)``.
- Children are enumerated by ``parent_session_id`` — NOT through the
  compression lineage CTE (subagent children are separate lineage roots).
"""

from __future__ import annotations

import logging
from typing import Any, Iterable, Optional

log = logging.getLogger(__name__)


def open_profile_sessions(profile: Optional[str]):
    """The session lifecycle API of ``profile``'s store (``default`` = current home)."""
    from persistence_assembly import open_persistence, profile_scope

    scope = profile_scope(profile if profile else "default")
    return open_persistence(scope).sessions


def open_profile_persistence(profile: Optional[str]):
    """The persistence handle of ``profile``'s store (sessions + messages read APIs)."""
    from persistence_assembly import open_persistence, profile_scope

    scope = profile_scope(profile if profile else "default")
    return open_persistence(scope)


def first_user_message_text(persistence: Any, session_id: str) -> Optional[str]:
    """The first non-empty user message text of a session (read-only), or None.

    Reads the replay projection (``persistence.messages.read_conversation``); a text part
    list is joined, a non-string content is ignored. Any read failure returns None: callers
    treat "no recoverable brief" as "stay untitled".
    """
    try:
        for message in persistence.messages.read_conversation(session_id):
            row = message.as_openai_message() if hasattr(message, "as_openai_message") else message
            if not isinstance(row, dict) or row.get("role") != "user":
                continue
            content = row.get("content")
            if isinstance(content, list):
                content = " ".join(
                    str(part.get("text") or "") for part in content if isinstance(part, dict)
                )
            if isinstance(content, str) and content.strip():
                return content
    except Exception:
        return None
    return None


def archive_ids(sessions: Any, session_ids: Iterable[str]) -> dict[str, list]:
    """Archive each session id with ``set_archived(id, True)``.

    Idempotent: a row already archived is skipped. Every failure is recorded in
    ``errors`` and never raised — the caller logs it and continues.
    """
    archived: list[str] = []
    skipped: list[str] = []
    errors: list[tuple[str, str]] = []
    for raw in session_ids:
        sid = str(raw or "")
        if not sid:
            continue
        try:
            record = sessions.get(sid)
            if record is None:
                skipped.append(sid)
                continue
            if bool(getattr(record, "archived", False)):
                skipped.append(sid)
                continue
            change = sessions.set_archived(sid, True)
            if bool(getattr(change, "changed", False)):
                archived.append(sid)
            else:
                skipped.append(sid)
        except Exception as exc:  # health: allow BLE001 -- best-effort archive sweep: failures are recorded per session and never abort the sweep
            errors.append((sid, f"{type(exc).__name__}: {exc}"))
            log.warning("mission archive: failed to archive session %s: %s", sid, exc)
    return {"archived": archived, "skipped": skipped, "errors": errors}


def subagent_children(sessions: Any, executor_session: str) -> list[Any]:
    """Every ``source='subagent'`` child row of ``executor_session`` (archived included)."""
    from persistence.conversation.sessions import SessionQuery, SessionWindow

    entries = sessions.list_sessions(
        SessionQuery(
            sources=("subagent",),
            include_children=True,
            include_subagents=True,
            include_archived=True,
            include_hidden=True,
            project_compression_tips=False,
        ),
        SessionWindow(limit=None),
    )
    rows = []
    for entry in entries:
        record = entry.session
        if str(record.parent_session_id or "") != str(executor_session):
            continue
        if record.source != "subagent":
            continue
        rows.append(record)
    return rows


def archive_completed_children(sessions: Any, executor_session: str) -> dict[str, list]:
    """Archive COMPLETED subagent children (``ended_at`` set); in-flight rows never."""
    completed = [
        str(record.session_id)
        for record in subagent_children(sessions, executor_session)
        if record.ended_at is not None
    ]
    return archive_ids(sessions, completed)


def archive_mission_set(sessions: Any, executor_session: str) -> dict[str, list]:
    """Archive the executor session and all of its subagent children."""
    ids = [str(executor_session)] + [
        str(record.session_id) for record in subagent_children(sessions, executor_session)
    ]
    return archive_ids(sessions, ids)
