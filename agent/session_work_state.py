"""Deterministic per-session work state: machine facts the model must never lose.

Hermes, not the model, owns the live spawn tree (the delegate registry) and the
compression-exhaustion rotation (the gateway). Both write compact facts here so
that (a) the compression summarizer receives them as a deterministic block that
cannot be summarized away, and (b) a session that auto-resets after compression
exhaustion carries a recovery pointer (prior session id) forward.

Split of responsibility this file exists to enforce: deterministic state lives
here and in callers; judgment (what to do about it) stays model-side. Nothing
in this module decides anything — it records, merges and renders.

Failure policy: every public function never raises into its caller. A state file
that cannot be written or read costs observability, never a turn, a steer, or a
session reset.
"""

from __future__ import annotations

import json
import logging
import re
import threading
import time
from pathlib import Path
from typing import Any, Optional

logger = logging.getLogger("agent.session_work_state")

# Session ids are timestamp_hex; reject anything path-shaped before it touches the filesystem.
_SAFE_SESSION_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")

# Appended event lists are capped so a long-lived session cannot grow the file without bound.
_MAX_EVENTS = 40

# Keys whose JSON blocks are appended (newest last) rather than replaced.
_APPEND_KEYS = frozenset({"events"})

_write_lock = threading.Lock()


def _state_dir() -> Path:
    """The profile-scoped work-state directory (created on demand, like other cache dirs)."""
    from hermes_constants import get_hermes_home

    path = Path(get_hermes_home()) / "cache" / "work-state"
    try:
        path.mkdir(parents=True, exist_ok=True)
    except OSError as exc:  # pragma: no cover - unwritable home is catastrophic elsewhere
        logger.debug("work-state dir unavailable (%s)", exc)
    return path


def _session_file(session_id: str) -> Optional[Path]:
    """The state file for a session id, or None when the id is unsafe/empty."""
    sid = (session_id or "").strip()
    if not _SAFE_SESSION_ID.match(sid):
        return None
    return _state_dir() / f"{sid}.json"


def read_state(session_id: str) -> dict[str, Any]:
    """The recorded state for a session; ``{}`` when missing, unreadable or corrupt.

    A corrupt file is never repaired in place (the writer owns merges); callers
    get an empty dict and the next write replaces it wholesale.
    """
    path = _session_file(session_id)
    if path is None:
        return {}
    try:
        with open(path, "r", encoding="utf-8-sig") as handle:
            data = json.load(handle)
    except FileNotFoundError:
        return {}
    except (OSError, ValueError) as exc:
        logger.debug("work-state unreadable for %s (%s)", session_id, type(exc).__name__)
        return {}
    return data if isinstance(data, dict) else {}


def update_state(session_id: str, **fields: Any) -> bool:
    """Merge ``fields`` into the session's state file (create when absent).

    Top-level keys are replaced; keys in ``_APPEND_KEYS`` extend the recorded
    list (capped at ``_MAX_EVENTS``). ``updated_at`` is stamped by this function,
    never by callers. Returns True when the write landed.
    """
    path = _session_file(session_id)
    if path is None:
        return False
    payload: dict[str, Any] = dict(fields)
    payload["updated_at"] = time.time()
    with _write_lock:
        current = read_state(session_id)
        for key in _APPEND_KEYS:
            incoming = payload.get(key)
            if isinstance(incoming, list):
                existing = current.get(key)
                merged = list(existing) if isinstance(existing, list) else []
                merged.extend(incoming)
                payload[key] = merged[-_MAX_EVENTS:]
        current.update(payload)
        tmp = path.with_suffix(".json.tmp")
        try:
            with open(tmp, "w", encoding="utf-8") as handle:
                json.dump(current, handle, ensure_ascii=False, sort_keys=True)
            tmp.replace(path)
        except OSError as exc:
            logger.debug("work-state write failed for %s (%s)", session_id, exc)
            try:
                tmp.unlink(missing_ok=True)
            except OSError:
                pass
            return False
    return True


def record_subagent_event(session_id: str, kind: str, subagent_id: str, **fields: Any) -> bool:
    """Append one deterministic control-plane event (steer/stop) for a session.

    The delegate registry owns the spawn tree and calls this on every successful
    steer/stop with the owning session id, so the summary block can name the live
    children and what was last sent to each. No-op (returns False) without a
    usable session id.
    """
    if not session_id or not subagent_id:
        return False
    event: dict[str, Any] = {"kind": kind, "subagent_id": subagent_id, "at": time.time()}
    event.update({k: v for k, v in fields.items() if k != "at"})
    return update_state(session_id, events=[event])


def record_rotation(new_session_id: str, old_session_id: str, reason: str) -> bool:
    """Record a compression-exhaustion rotation so the fresh session can recover.

    The gateway calls this when it auto-resets a route to a fresh session; the
    fresh session's first compression (or any state read) sees ``recovered_from``
    naming the exhausted predecessor.
    """
    if not new_session_id or not old_session_id:
        return False
    return update_state(
        new_session_id,
        recovered_from=old_session_id,
        rotation_reason=reason or "unknown",
    )


def live_subagents(session_id: str) -> list:
    """Best-effort live-children view for this session from the delegate registry.

    Only metadata the registry already exposes publicly (id, goal, status) is
    used; the registry itself stays the authority and this is a rendering
    convenience for the summary block.
    """
    try:
        from tools import delegate_tool_registry as registry

        payload = registry._list_payload_for_session(session_id)
    except (ImportError, AttributeError, RuntimeError) as exc:
        # Rendering convenience only: registry absence/damage must not break the block.
        logger.debug("live-subagent lookup failed for %s (%s)", session_id, type(exc).__name__)
        return []
    out = []
    for entry in payload.get("subagents", []):
        out.append(
            {
                "subagent_id": entry.get("subagent_id"),
                "goal": str(entry.get("goal") or "")[:120],
                "status": entry.get("status"),
            }
        )
    return out


def format_block(session_id: str, *, max_chars: int = 1800) -> str:
    """Deterministic text for the compression summary prompt ("" when nothing to say).

    Facts only: live children, recorded control events, and any rotation this
    session recovered from. The summarizer is instructed to preserve this block
    verbatim — it is not a summary of the conversation, it is the machine's own
    ledger.
    """
    if not session_id:
        return ""
    state = read_state(session_id)
    children = live_subagents(session_id)
    if not state and not children:
        return ""
    lines = ["SESSION STATE (deterministic, machine-maintained — preserve verbatim in the summary):"]
    if children:
        lines.append("Live subagents:")
        for child in children:
            goal = (child.get("goal") or "").replace("\n", " ")
            lines.append(f"- {child.get('subagent_id')} [{child.get('status')}]: {goal}")
    else:
        lines.append("Live subagents: none")
    events = state.get("events") or []
    if events:
        lines.append("Recent control events (newest last):")
        for event in events[-8:]:
            goal = str(event.get("goal") or "")
            detail = f" ({goal})" if goal else ""
            lines.append(f"- {event.get('kind')} {event.get('subagent_id')}{detail}")
    if state.get("recovered_from"):
        lines.append(
            f"This session auto-reset from session {state['recovered_from']} "
            f"({state.get('rotation_reason') or 'unknown reason'}); use session_search to recover specific detail from it."
        )
    block = "\n".join(lines)
    return block[:max_chars]