"""Missions view routes: read-only registry.

Backed by :mod:`hermes_cli.mission_registry` over the mission protocol files
under the missions root. GETs never write; the operator mutation endpoints
(POST /api/missions/{id}/inbox and POST /api/missions/{id}/escalation) live on
the interactive chunk, not in this read-only PR.
"""

from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, HTTPException

from hermes_cli import mission_registry as registry
from hermes_cli.web_routers._common import config_scoped_to_thread

router = APIRouter()


@router.get("/api/missions")
async def get_missions(profile: Optional[str] = None):
    """List mission rows (name, state, cycle, last verdict, age, flags, sessions).

    ``?profile=`` enters that profile's scope for the request (home + secret scope via
    ``config_scoped_to_thread``), so the registry reads ``<profile home>/plans``; an
    omitted/current profile keeps the unscoped default home's ``~/plans`` tree.
    """

    def _run():
        return {"missions": registry.list_missions()}

    return await config_scoped_to_thread(profile, _run)


@router.get("/api/missions/{mission_id}")
async def get_mission(mission_id: str, profile: Optional[str] = None):
    """Detail for one mission: goal, state, timeline, supervisor log tail, INBOX, escalation."""

    def _run():
        try:
            return registry.mission_detail(mission_id)
        except registry.MissionNotFound as exc:
            raise HTTPException(status_code=404, detail=str(exc))

    return await config_scoped_to_thread(profile, _run)
