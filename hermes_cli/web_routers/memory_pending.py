"""Pending memory writes: the desktop review list and its approve/discard actions.

Extracted from ``hermes_cli.web_routers.ops`` (which stays under its line budget). The
payload shapes come from the write-approval gate, so each op is resolved against the live
entries once by ``MemoryStore.preview_pending_operations`` — the desktop shows whole
entries, not the old_text search spans.

An ``all`` action accepts an optional ``{"ids": [...]}`` body: the reviewer acts on exactly
the records it was shown, so writes staged after that list stay pending for a fresh review.
"""

import logging
import re
from typing import Any, Optional

from fastapi import APIRouter, Body, HTTPException
from pydantic import BaseModel

from hermes_cli.web_routers._common import config_scoped_to_thread, destructive_profile

_log = logging.getLogger("hermes_cli.web_server")
router = APIRouter()


class PendingMemoryActionBody(BaseModel):
    """Optional JSON body restricting an ``all`` action to the ids the reviewer saw."""
    ids: Optional[list[str]] = None


def _review_pending_id(pending_id: str) -> str:
    """``all`` (any case) or an 8-hex pending id; 400 before a malformed id can reach disk."""
    if pending_id.lower() == "all":
        return "all"
    if not is_pending_memory_id(pending_id):
        raise HTTPException(status_code=400, detail="Invalid pending memory write id")
    return pending_id


def is_pending_memory_id(pending_id: str) -> bool:
    return bool(re.fullmatch(r"[0-9a-f]{8}", pending_id))


def _selected_ids(target: str, body: Optional[PendingMemoryActionBody]) -> Optional[list[str]]:
    """Ids to restrict an ``all`` action to; None means every pending record. A named id
    stays its own selection, and malformed ids are rejected before they reach the store."""
    if target != "all" or body is None or body.ids is None:
        return None
    selected: list[str] = []
    for pending_id in body.ids:
        if not is_pending_memory_id(pending_id):
            raise HTTPException(status_code=400, detail="Invalid pending memory write id")
        if pending_id not in selected:  # preserve review order, act once per record
            selected.append(pending_id)
    return selected


def _pending_targets(pending_id: str, selected_ids: Optional[list[str]] = None) -> list[dict]:
    """The pending records a review action applies to.

    ``all`` means every record currently on disk, or only *selected_ids* when the reviewer
    sent the list it saw — a record staged since then stays pending. A named id that is
    gone is a 404.
    """
    from approval import write_approval as wa

    if pending_id == "all":
        records = wa.list_pending(wa.MEMORY)
        if selected_ids is None:
            return records
        by_id = {rec.get("id"): rec for rec in records if isinstance(rec, dict)}
        return [by_id[pid] for pid in selected_ids if pid in by_id]
    rec = wa.get_pending(wa.MEMORY, pending_id)
    if rec is None:
        raise HTTPException(status_code=404, detail=f"No pending memory write with id '{pending_id}'.")
    return [rec]


def _pending_item(rec: dict, store, live: dict) -> dict:
    """One pending record as the desktop review list sees it (single-op or batch payload)."""
    from tools.memory_tool_store import _as_text

    payload = rec.get("payload")
    if not isinstance(payload, dict):
        payload = {}
    target = _as_text(payload.get("target")) or "memory"
    action = _as_text(payload.get("action"))
    if action == "batch":
        raw_ops = payload.get("operations")
        op_list = raw_ops if isinstance(raw_ops, list) else []
    else:
        op_list = [payload]
    ops = store.preview_pending_operations(target, op_list, live_cache=live)
    created_at = rec.get("created_at", 0.0)
    return {
        "id": _as_text(rec.get("id")),
        "origin": _as_text(rec.get("origin")) or "foreground",
        "target": target,
        "action": action,
        "created_at": created_at if isinstance(created_at, (int, float)) else 0.0,
        "summary": _as_text(rec.get("summary")),
        "stale": any(o["stale"] for o in ops),
        "unpinned": any(not o["pinned"] for o in ops),
        "operations": ops,
    }


def _unreadable_item(rec: Any) -> dict:
    """Shape-preserving fallback when one malformed record cannot be previewed at all. It
    still appears so the reviewer can discard it, instead of hiding the whole queue."""
    from tools.memory_tool_store import _as_text

    rec = rec if isinstance(rec, dict) else {}
    payload = rec.get("payload")
    if not isinstance(payload, dict):
        payload = {}
    created_at = rec.get("created_at", 0.0)
    return {
        "id": _as_text(rec.get("id")),
        "origin": _as_text(rec.get("origin")) or "foreground",
        "target": _as_text(payload.get("target")) or _as_text(rec.get("target")) or "memory",
        "action": _as_text(payload.get("action")) or _as_text(rec.get("action")),
        "created_at": created_at if isinstance(created_at, (int, float)) else 0.0,
        "summary": _as_text(payload.get("summary")) or _as_text(rec.get("summary")),
        "stale": False,
        "unpinned": True,
        "operations": [],
    }


@router.get("/api/memory/pending")
async def list_pending_memory(profile: Optional[str] = None):
    def _run():
        from approval import write_approval as wa
        from tools.memory_tool import load_local_review_store

        records = wa.list_pending(wa.MEMORY)
        store, live = (load_local_review_store(), {}) if records else (None, {})
        items = []
        for rec in records:
            try:
                items.append(_pending_item(rec, store, live))
            except Exception:  # health: allow BLE001 -- per-record boundary: log the traceback, keep the queue
                _log.exception("Skipping unreadable pending memory record %r", rec)
                items.append(_unreadable_item(rec))
        return {"write_approval": wa.write_approval_enabled(wa.MEMORY), "items": items}

    return await config_scoped_to_thread(profile, _run)


@router.post("/api/memory/pending/{pending_id}/approve")
async def approve_pending_memory(
    pending_id: str,
    body: Optional[PendingMemoryActionBody] = Body(default=None),
    profile: Optional[str] = None,
):
    target = _review_pending_id(pending_id)
    selected_ids = _selected_ids(target, body)
    profile = destructive_profile(profile, "POST /api/memory/pending/{pending_id}/approve")

    def _run():
        from approval import write_approval as wa
        from hermes_cli.write_approval_commands import _apply_one
        from tools.memory_tool import load_local_review_store

        records = _pending_targets(target, selected_ids)
        store = load_local_review_store() if records else None
        applied, failed, warnings = 0, [], []
        for rec in records:
            ok, message, result = _apply_one(wa.MEMORY, rec, store)
            if not ok:  # a stale or unpinned record stays pending for a fresh review
                failed.append({"id": rec["id"], "error": message})
                continue
            applied += 1
            if not wa.discard_pending(wa.MEMORY, rec["id"]):
                warnings.append(
                    f"{rec['id']}: Memory change was applied, but the pending entry could not be cleared from the queue."
                )
            if result.get("cron_warning"):
                warnings.append(f"{rec['id']}: {result['cron_warning']}")
        return {"ok": not failed, "applied": applied, "failed": failed,
                "warnings": warnings, "remaining": wa.pending_count(wa.MEMORY)}

    return await config_scoped_to_thread(profile, _run)


@router.post("/api/memory/pending/{pending_id}/discard")
async def discard_pending_memory(
    pending_id: str,
    body: Optional[PendingMemoryActionBody] = Body(default=None),
    profile: Optional[str] = None,
):
    target = _review_pending_id(pending_id)
    selected_ids = _selected_ids(target, body)
    profile = destructive_profile(profile, "POST /api/memory/pending/{pending_id}/discard")

    def _run():
        from approval import write_approval as wa

        records = _pending_targets(target, selected_ids)
        discarded, failed = 0, []
        for rec in records:
            if wa.discard_pending(wa.MEMORY, rec["id"]):
                discarded += 1
            else:
                failed.append({"id": rec["id"], "error": "Could not discard pending memory write."})
        return {"ok": not failed, "discarded": discarded, "failed": failed,
                "remaining": wa.pending_count(wa.MEMORY)}
    return await config_scoped_to_thread(profile, _run)
