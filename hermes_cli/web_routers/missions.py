"""Missions view routes: read-only registry.

Backed by :mod:`hermes_cli.mission_registry` over the mission protocol files
under the missions root. GETs never write; the operator mutation endpoints
(POST /api/missions/{id}/inbox and POST /api/missions/{id}/escalation) live on
the interactive chunk, not in this read-only PR.
"""

from __future__ import annotations

import asyncio

from fastapi import APIRouter, HTTPException

from hermes_cli import mission_registry as registry

router = APIRouter()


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
