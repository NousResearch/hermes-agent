from __future__ import annotations

from typing import Any

import httpx

SYNC_ACTION = "hermesChatSync:syncMyChatsToHermes"
SYNC_TIMEOUT_SECONDS = 600.0


class UnitalkSyncError(Exception):
    def __init__(self, status_code: int, detail: str, cause: str = "") -> None:
        super().__init__(detail)
        self.status_code = status_code
        self.detail = detail
        self.cause = cause


async def sync_my_chats(convex_url: str, token: str, *, transport: httpx.AsyncBaseTransport | None = None) -> dict[str, Any]:
    async with httpx.AsyncClient(timeout=SYNC_TIMEOUT_SECONDS, transport=transport) as client:
        try:
            response = await client.post(
                f"{convex_url.rstrip('/')}/api/action",
                headers={"Authorization": f"Bearer {token}"},
                json={"path": SYNC_ACTION, "args": {}, "format": "json"},
            )
        except httpx.HTTPError as exc:
            raise UnitalkSyncError(502, "Unitalk is unreachable", type(exc).__name__) from None

    try:
        body = response.json()
    except ValueError:
        body = {}

    upstream = body.get("errorMessage")
    cause = f"status {response.status_code}: {upstream}" if upstream else f"status {response.status_code}"
    if response.status_code == 401 or "Unauthorized" in str(upstream or ""):
        raise UnitalkSyncError(401, "Unitalk session is not valid", cause)
    if response.status_code >= 400 or body.get("status") != "success":
        raise UnitalkSyncError(502, "Unitalk chat sync failed", cause)

    return body.get("value") or {}
