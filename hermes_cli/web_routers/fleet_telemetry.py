"""Authenticated read-only fleet telemetry API route for the Hermes dashboard."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Query
from fastapi.responses import JSONResponse

router = APIRouter()

_TOOLS_DIR = Path(r"C:\Users\brook\AppData\Local\hermes\tools")


def _agent_status(info: dict[str, Any]) -> str:
    if int(info.get("api_errors") or 0) > 0 or int(
        info.get("uncategorized_refusals") or 0
    ) > 0:
        return "error"
    if int(info.get("fallbacks") or 0) > 0:
        return "warn"
    return "healthy"


def _overall_status(agents: dict[str, dict[str, Any]]) -> str:
    statuses = {str(a.get("status") or "healthy") for a in agents.values()}
    if "error" in statuses:
        return "error"
    if "warn" in statuses:
        return "warn"
    return "healthy"


def build_fleet_telemetry_payload(hours: float = 24.0) -> dict[str, Any]:
    """Aggregate read-only telemetry across saint, eva, librarian, and ninja."""
    clamped = max(1.0, min(168.0, float(hours)))
    tools_str = str(_TOOLS_DIR)
    if _TOOLS_DIR.is_dir() and tools_str not in sys.path:
        sys.path.insert(0, tools_str)

    from fleet_telemetry_summary import collect_fleet_summary  # type: ignore[import-not-found]

    summary = collect_fleet_summary(window_hours=clamped)
    agents_out: dict[str, dict[str, Any]] = {}
    for name, info in (summary.get("agents") or {}).items():
        enriched = dict(info)
        enriched["status"] = _agent_status(enriched)
        agents_out[name] = enriched

    return {
        "generated_at": summary.get("generated_at"),
        "window_hours": clamped,
        "status": _overall_status(agents_out),
        "agents": agents_out,
        "totals": summary.get("totals") or {},
    }


@router.get("/api/fleet-telemetry")
async def get_fleet_telemetry(
    hours: float = Query(default=24.0, ge=1.0, le=168.0),
) -> JSONResponse:
    """Read-only fleet reliability summary (protected by dashboard auth middleware)."""
    payload = build_fleet_telemetry_payload(hours=hours)
    return JSONResponse(
        payload,
        headers={"Cache-Control": "no-store, no-cache, must-revalidate"},
    )
