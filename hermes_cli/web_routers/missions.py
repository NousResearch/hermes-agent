"""Missions view routes: read-only registry + operator INBOX/escalation actions.

Backed by :mod:`hermes_cli.mission_registry` over the mission protocol files
under the missions root (``HERMES_MISSIONS_ROOT`` or ``~/plans``). GETs never
write; the two POSTs append to INBOX.md and (approve) release run/PAUSE with
the same token-checked resume transition as ``hermes mission resume``.
"""

from __future__ import annotations

import asyncio
from typing import Optional

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from hermes_cli import mission_registry as registry

router = APIRouter()


class InboxBody(BaseModel):
    text: str


class EscalationBody(BaseModel):
    decision: str
    text: Optional[str] = None


@router.get("/api/missions")
async def get_missions():
    """List mission rows (name, state, cycle, last verdict, age, flags, sessions)."""

    def _run():
        return {"missions": registry.list_missions()}

    return await asyncio.to_thread(_run)


@router.get("/api/missions/{mission_id}")
async def get_mission(mission_id: str):
    """Detail for one mission: goal, state, timeline, supervisor log tail, INBOX, escalation."""

    def _run():
        try:
            return registry.mission_detail(mission_id)
        except registry.MissionNotFound as exc:
            raise HTTPException(status_code=404, detail=str(exc))

    return await asyncio.to_thread(_run)


@router.post("/api/missions/{mission_id}/inbox")
async def post_mission_inbox(mission_id: str, body: InboxBody):
    """Append a human INBOX entry (same format as ``hermes mission inbox``)."""

    def _run():
        try:
            entry = registry.append_inbox_by_id(mission_id, body.text)
        except registry.MissionNotFound as exc:
            raise HTTPException(status_code=404, detail=str(exc))
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        return {"ok": True, "entry": entry}

    return await asyncio.to_thread(_run)


@router.post("/api/missions/{mission_id}/escalation")
async def post_mission_escalation(mission_id: str, body: EscalationBody):
    """Approve (append answer + release PAUSE) or deny (append denial, keep PAUSE)."""

    def _run():
        try:
            result = registry.resolve_escalation_by_id(mission_id, body.decision, body.text)
        except registry.MissionNotFound as exc:
            raise HTTPException(status_code=404, detail=str(exc))
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        return {"ok": True, **result}

    return await asyncio.to_thread(_run)
