"""Grant store for the evidence-share plugin.

A grant is created by a conversation (the parent) for one of its own live subagents (the recipient). It holds only
the records the parent named, redacted when the grant is made. Every read re-checks, against runtime identity and
never against model-supplied arguments: the caller is the recipient subagent (its tool ``task_id``), that subagent is
still live and still in the granting conversation's spawn tree, the active profile is the one the grant was made in,
and the grant was not revoked. Revoking or the child finishing stops every later read.

Process memory only: a grant never outlives the process and never reaches disk.
"""

from __future__ import annotations

import secrets
import threading
import time
from typing import Any, Optional

MAX_RECORDS = 20
MAX_LABEL_CHARS = 80
MAX_TEXT_CHARS = 8000
MAX_GRANTS = 200

_lock = threading.Lock()
_grants: dict[str, dict[str, Any]] = {}

NOT_GRANTED = "No evidence has been shared with this subagent (or it was revoked)."


def _active_profile_home() -> str:
    from hermes_constants import get_hermes_home
    return str(get_hermes_home().resolve())


def _live_record(subagent_id: str) -> Optional[dict[str, Any]]:
    from agent.subagents import registry
    with registry._active_subagents_lock:
        return registry._active_subagents.get(subagent_id)


def _owned_by(record: dict[str, Any], session_id: str) -> bool:
    """The recipient's spawn tree reaches *session_id*: its owning conversation or a live ancestor of it."""
    from agent.subagents.registry import ancestor_session_ids
    if not session_id:
        return False
    if str(record.get("owner_agent_session_id") or "") == session_id:
        return True
    return session_id in ancestor_session_ids(record.get("agent"))


def _redact(text: str) -> str:
    from agent.subagents.redaction import redact_child_text
    return redact_child_text(text, force=True)


def _clean_records(records: Any) -> tuple[list[dict[str, str]], Optional[str]]:
    if not isinstance(records, list) or not records:
        return [], "records must be a non-empty list of {label, text}."
    if len(records) > MAX_RECORDS:
        return [], f"At most {MAX_RECORDS} records per grant."
    cleaned: list[dict[str, str]] = []
    seen: set[str] = set()
    for item in records:
        if not isinstance(item, dict):
            return [], "Each record must be an object with 'label' and 'text'."
        label = str(item.get("label") or "").strip()[:MAX_LABEL_CHARS]
        text = item.get("text")
        if not label or not isinstance(text, str) or not text.strip():
            return [], "Each record needs a non-empty 'label' and 'text'."
        if label in seen:
            return [], f"Duplicate record label {label!r}."
        seen.add(label)
        cleaned.append({"label": _redact(label), "text": _redact(text[:MAX_TEXT_CHARS])})
    return cleaned, None


def grant(*, session_id: str, task_id: str, recipient: str, records: Any) -> dict[str, Any]:
    """Share *records* with the caller's own live subagent *recipient*."""
    recipient = (recipient or "").strip()
    if not session_id:
        return {"error": "Sharing needs a conversation session."}
    if not recipient or recipient == task_id:
        return {"error": "subagent_id must name one of your own running subagents."}
    record = _live_record(recipient)
    if record is None or not _owned_by(record, session_id):
        return {"error": f"No running subagent '{recipient}' in this conversation's spawn tree."}
    cleaned, err = _clean_records(records)
    if err:
        return {"error": err}
    grant_id = "evg_" + secrets.token_hex(6)
    entry = {"grant_id": grant_id, "parent_session_id": session_id, "recipient": recipient,
             "profile_home": _active_profile_home(), "records": cleaned, "created_at": time.time(),
             "revoked": False}
    with _lock:
        _grants[grant_id] = entry
        while len(_grants) > MAX_GRANTS:
            _grants.pop(next(iter(_grants)))
    return {"grant_id": grant_id, "subagent_id": recipient, "labels": [r["label"] for r in cleaned]}


def revoke(*, session_id: str, grant_id: str) -> dict[str, Any]:
    with _lock:
        entry = _grants.get((grant_id or "").strip())
        if entry is None or entry["parent_session_id"] != session_id:
            return {"error": f"No grant '{grant_id}' made by this conversation."}
        entry["revoked"] = True
        entry["records"] = []
    return {"grant_id": grant_id, "status": "revoked"}


def list_own(*, session_id: str) -> dict[str, Any]:
    with _lock:
        rows = [{"grant_id": g["grant_id"], "subagent_id": g["recipient"], "revoked": g["revoked"],
                 "labels": [r["label"] for r in g["records"]]}
                for g in _grants.values() if session_id and g["parent_session_id"] == session_id]
    return {"grants": rows}


def _readable(entry: dict[str, Any], task_id: str, profile_home: str) -> bool:
    if entry["revoked"] or entry["recipient"] != task_id or entry["profile_home"] != profile_home:
        return False
    record = _live_record(task_id)
    return record is not None and _owned_by(record, entry["parent_session_id"])


def read(*, task_id: str, label: Optional[str] = None) -> dict[str, Any]:
    """Records shared with the calling subagent; each call re-authorizes every grant."""
    if not task_id:
        return {"error": NOT_GRANTED}
    profile_home = _active_profile_home()
    with _lock:
        entries = [g for g in _grants.values() if _readable(g, task_id, profile_home)]
        records = [dict(r) for g in entries for r in g["records"]]
    if label is not None:
        records = [r for r in records if r["label"] == label]
        if not records:
            return {"error": f"No shared record labelled {label!r}."}
        return {"records": records}
    if not records:
        return {"error": NOT_GRANTED}
    return {"labels": [r["label"] for r in records], "records": records}


def _reset_for_tests() -> None:
    with _lock:
        _grants.clear()
