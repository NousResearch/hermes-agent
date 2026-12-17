"""A single-use wakeup raced against one named background result: ``delegate_task(action='deadline')``.

The parent arms a timer on a background delegation its conversation dispatched. Whichever lands first, the
unit's result or the timer, consumes the token under the registry lock (``background._settle_deadline_locked``
is the result's side). A result first cancels the timer and arrives as usual. A timer first starts ONE turn with
a deadline notice; the result, when it lands, is still recorded in the durable ledger but starts no second turn.
A sibling unit's result never touches the token. The timer lives in memory: background work does not outlive
its process, so a restart has nothing left to race."""

from __future__ import annotations

import json
import logging
import threading
import time
from typing import Any, Optional

from agent.subagents import background as ad
from agent.subagents.registry import _list_payload, _resolve_session_lineage
from tools.registry import tool_error

logger = logging.getLogger(__name__)

MIN_SECONDS = 1
MAX_SECONDS = 24 * 3600


def _owned_by(record: dict[str, Any], parent_agent: Any) -> bool:
    """The calling conversation dispatched this unit (compression rotation on either side resolved)."""
    parent_sid = str(getattr(parent_agent, "session_id", "") or "")
    owners = {str(record.get(k) or "") for k in ("parent_session_id", "origin_session_id")} - {""}
    if not parent_sid or not owners:
        return False
    tips = {parent_sid, _resolve_session_lineage(parent_sid, parent_agent)}
    return any(owner in tips or _resolve_session_lineage(owner, parent_agent) in tips for owner in owners)


def _parse_seconds(seconds: Any) -> Optional[int]:
    try:
        value = int(seconds)
    except (TypeError, ValueError):
        return None
    return value if MIN_SECONDS <= value <= MAX_SECONDS else None


def arm_deadline(delegation_id: Optional[str], seconds: Any, parent_agent: Any) -> str:
    """Tool handler for ``action='deadline'``: arm one timer against one owned, still-running delegation."""
    did = (delegation_id or "").strip()
    if not did:
        return tool_error("action='deadline' requires subagent_id: the delegation_id from the spawn response.")
    wait = _parse_seconds(seconds)
    if wait is None:
        return tool_error(f"action='deadline' requires seconds between {MIN_SECONDS} and {MAX_SECONDS}.")
    with ad._records_lock:
        record = ad._records.get(did)
        owners = dict(record) if record is not None else None
    # Ownership may read lineage from storage, so it is checked outside the registry lock; owners never change.
    if record is None or owners is None or not _owned_by(owners, parent_agent):
        return tool_error(f"No background delegation '{did}' dispatched by this conversation.")
    with ad._records_lock:
        if record.get("status") not in ad._ACTIVE_STATES:
            return tool_error(f"Delegation '{did}' already finished: its result arrives as a normal completion.")
        if record.get("_deadline") is not None:
            return tool_error(f"Delegation '{did}' already has a deadline; each delegation takes one.")
        timer = threading.Timer(wait, _fire, args=(did,))
        timer.daemon = True
        record["_deadline"] = {"state": "armed", "timer": timer, "seconds": wait, "armed_at": time.time()}
    timer.start()
    return json.dumps({
        "action": "deadline", "delegation_id": did, "status": "armed", "seconds": wait,
        "note": "Whichever comes first wakes you once: this delegation's result, or a deadline notice after "
                f"{wait}s. If the deadline wins, the later result is stored but does not start another turn. "
                "End your turn now."}, ensure_ascii=False)


def list_with_results_after_deadline(parent_agent: Any) -> str:
    """``action='list'`` for the model: the live roster plus any result its deadline left undelivered."""
    payload = _list_payload(parent_agent)
    if late := results_after_deadline(parent_agent):
        payload.pop("note", None)
        payload["finished_after_deadline"] = late
    return json.dumps(payload, ensure_ascii=False)


def results_after_deadline(parent_agent: Any) -> list[dict[str, Any]]:
    """This conversation's units that finished after their deadline woke it, with their stored results: the
    late result never starts a turn, so ``delegate_task(action='list')`` is where the parent reads it."""
    with ad._records_lock:  # ownership may read lineage from storage: never under the registry lock
        late = [dict(r) for r in ad._records.values()
                if (r.get("_deadline") or {}).get("state") == "fired" and r.get("status") not in ad._LIVE_STATES]
    entries = []
    for record in late:
        if not _owned_by(record, parent_agent):
            continue
        did, goal, status = record["delegation_id"], record.get("goal"), record.get("status")
        stored = ad.get_durable_delegation(did) or {}
        entries.append({"delegation_id": did, "goal": goal, "status": status, "result": stored.get("result")})
    return entries


def _fire(delegation_id: str) -> None:
    """Timer side of the race: consume the token only if the result has not, then push one notice."""
    with ad._records_lock:
        record = ad._records.get(delegation_id)
        if record is None or (token := record.get("_deadline")) is None or token["state"] != "armed":
            return
        token.update(state="fired", fired_at=time.time())
        snapshot = dict(record)
    from terminal_backends.process_registry import process_registry

    evt = {
        "type": "async_delegation", "deadline_notice": True, "delegation_id": delegation_id,
        "session_key": snapshot.get("session_key", ""),
        "origin_ui_session_id": snapshot.get("origin_ui_session_id", ""),
        "origin_session_id": snapshot.get("origin_session_id", ""),
        "parent_session_id": snapshot.get("parent_session_id"),
        "goal": snapshot.get("goal", ""), "role": snapshot.get("role"), "model": snapshot.get("model"),
        "status": "running", "deadline_seconds": token["seconds"],
        "dispatched_at": snapshot.get("dispatched_at") or token["armed_at"], "completed_at": token["fired_at"],
        **({"task_transcripts": dict(snapshot["task_transcripts"])} if snapshot.get("task_transcripts") else {}),
        **{k: snapshot[k] for k in ad._ROUTING_KEYS if snapshot.get(k)}}
    try:
        process_registry.completion_queue.put(evt)
    except Exception as exc:  # pragma: no cover  # health: allow BLE001 -- a timer thread logs the lost wake
        logger.error("Delegation %s: deadline notice could not be queued: %s", delegation_id, exc)
