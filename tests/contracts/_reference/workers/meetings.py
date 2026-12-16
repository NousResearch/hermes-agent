"""Reference handlers of the worker meeting-gate operations: ``session.meeting_tagged``, ``session.inherit_meeting`` and ``session.mark_meeting``.

A managed worker holds no ``state_meta`` reader or writer, so the owner answers ``agent.meeting_recall`` for the worker's own session inside the receipt transaction. Tags are ``state_meta`` rows keyed by :func:`persistence.conversation.sessions.meeting_tag_session_prefix`, in the staged scope tables, so a tag publishes with its receipt or not at all. The lineage walk and the delegation check read the sessions reference's rows the way the SQLite store does (``persistence/sqlite/conversation/_store/meeting_tags.py``, ``persistence/sqlite/workers/_context.py``).
"""

from __future__ import annotations

from typing import Any, Mapping, Optional

from persistence.conversation.sessions import (
    END_REASON_COMPRESSION, SESSION_MEETING_WORKSPACE, meeting_tag_digest, meeting_tag_row, meeting_tag_session_prefix,
)

from ..conversation.lineage import _non_continuation
from .receipt import Step, denied, refuse

__all__ = ["inherit_meeting", "mark_meeting", "meeting_tagged"]

# Fork markers in the order the first non-blank one names a row's kind.
_MARKER_ORDER = ("_delegate_from", "_branched_from", "_reset_from")
# Bounds a corrupt (cyclic or absurd) lineage, never a real one.
_MAX_LINEAGE = 4096


def _meta(step: Step) -> dict[str, str]:
    table: dict[str, str] = step.tables.setdefault("state_meta", {})
    return table


def _link(step: Step, session_id: str) -> Optional[tuple[Optional[str], bool]]:
    """``(parent id, is reset row)``: the parent edge, else a ``_branched_from`` marker; ``None`` for no row."""
    row = step.sessions.get(session_id)
    if row is None:
        return None
    config = row.get("model_config") or {}
    kind = next((key for key in _MARKER_ORDER if isinstance(config.get(key), str) and config[key].strip()), None)
    branched = config.get("_branched_from")
    parent = row.get("parent_session_id") or (branched.strip() if isinstance(branched, str) and branched.strip() else None)
    return parent, kind == "_reset_from"


def _tagged(step: Step, session_id: str) -> bool:
    prefix = meeting_tag_session_prefix(session_id)
    return any(key.startswith(prefix) for key in _meta(step))


def lineage_tagged(step: Step, session_id: str) -> bool:
    """Whether ``session_id`` or an ancestor up to a reset boundary holds a tag; a corrupt lineage reads as tagged."""
    current: Optional[str] = session_id
    seen: set[str] = set()
    while current and current not in seen:
        if len(seen) >= _MAX_LINEAGE:
            return True
        seen.add(current)
        if _tagged(step, current):
            return True
        link = _link(step, current)
        if link is None or link[1]:
            return False
        current = link[0]
    return False


def _copy_lineage_tags(step: Step, target_session_id: str, start: Optional[str]) -> None:
    meta = _meta(step)
    target = meeting_tag_session_prefix(target_session_id)
    current, seen = start, {target_session_id}
    while current and current not in seen and len(seen) <= _MAX_LINEAGE:
        seen.add(current)
        prefix = meeting_tag_session_prefix(current)
        for key, value in [(k, v) for k, v in meta.items() if k.startswith(prefix)]:
            meta.setdefault(target + key[len(prefix):], value)
        link = _link(step, current)
        if link is None or link[1]:
            break
        current = link[0]


def _segments(step: Step, session_id: str) -> dict[str, Optional[str]]:
    """``{id: parent_session_id}`` of ``session_id`` and each compression ancestor it continues."""
    table = step.sessions
    chain: dict[str, Optional[str]] = {}
    current: Optional[str] = session_id
    while current is not None and current in table and current not in chain:
        row: Mapping[str, Any] = table[current]
        chain[current] = row["parent_session_id"]
        parent = table.get(row["parent_session_id"]) if row["parent_session_id"] else None
        if parent is None or parent["end_reason"] != END_REASON_COMPRESSION or _non_continuation(row, parent["session_id"]):
            break
        current = parent["session_id"]
    return chain


def _delegated_by(step: Step, source: str, session_id: str) -> bool:
    """Whether the first segment of ``source``'s compression chain is a child of ``session_id`` or of a compression segment it continues."""
    own, chain = _segments(step, session_id), _segments(step, source)
    if not chain or source in own:
        return False
    roots = [parent for parent in chain.values() if parent not in chain]
    return len(roots) == 1 and roots[0] in own


def meeting_tagged(step: Step, payload: dict[str, Any]) -> dict[str, Any]:
    if payload:
        refuse("invalid_params")
    return {"value": lineage_tagged(step, step.session_id)}


def inherit_meeting(step: Step, payload: dict[str, Any]) -> dict[str, Any]:
    source = payload.get("source") if set(payload) == {"source"} else None
    if not isinstance(source, str) or not source or source == step.session_id:
        refuse("invalid_params")
    if not _delegated_by(step, source, step.session_id):
        raise denied("session", source)
    if not lineage_tagged(step, source):
        return {"value": False}
    _copy_lineage_tags(step, step.session_id, source)
    return {"value": True}


def mark_meeting(step: Step, payload: dict[str, Any]) -> dict[str, Any]:
    if payload:
        refuse("invalid_params")
    profile = step.scope.hermes_home_key
    if not profile:
        refuse("unsupported_operation")
    if lineage_tagged(step, step.session_id):
        return {"value": False}
    key, value = meeting_tag_row(step.session_id, meeting_tag_digest("meeting", step.session_id),
                                 meeting_tag_digest("workspace", SESSION_MEETING_WORKSPACE), meeting_tag_digest("profile", profile))
    _meta(step).setdefault(key, value)
    return {"value": True}
