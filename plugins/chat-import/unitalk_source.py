from __future__ import annotations

import asyncio
from typing import Any

import httpx

THREADS_QUERY = "chat:getThreads"
MESSAGES_QUERY = "chat:getMessages"
REQUEST_TIMEOUT_SECONDS = 60.0
MAX_PARALLEL_THREADS = 8
SESSION_ERRORS = ("Unauthorized", "Not authenticated")


class UnitalkSourceError(Exception):
    def __init__(self, status_code: int, detail: str, cause: str = "") -> None:
        super().__init__(detail)
        self.status_code = status_code
        self.detail = detail
        self.cause = cause


async def _query(client: httpx.AsyncClient, convex_url: str, token: str, path: str, args: dict[str, Any]) -> Any:
    try:
        response = await client.post(
            f"{convex_url.rstrip('/')}/api/query",
            headers={"Authorization": f"Bearer {token}"},
            json={"path": path, "args": args, "format": "json"},
        )
    except httpx.HTTPError as exc:
        raise UnitalkSourceError(502, "Unitalk is unreachable", type(exc).__name__) from None

    try:
        body = response.json()
    except ValueError:
        body = {}
    if not isinstance(body, dict):
        body = {}

    upstream = str(body.get("errorMessage") or "")
    cause = f"{path} status {response.status_code}" + (f": {upstream}" if upstream else "")
    if response.status_code in (401, 403) or any(marker in upstream for marker in SESSION_ERRORS):
        raise UnitalkSourceError(401, "Unitalk session is not valid", cause)
    if response.status_code >= 400 or body.get("status") != "success":
        raise UnitalkSourceError(502, "Unitalk chats could not be read", cause)
    return body.get("value")


async def fetch_threads(
    convex_url: str, token: str, *, transport: httpx.AsyncBaseTransport | None = None
) -> list[tuple[dict[str, Any], list[Any]]]:
    async with httpx.AsyncClient(timeout=REQUEST_TIMEOUT_SECONDS, transport=transport) as client:
        threads = await _query(client, convex_url, token, THREADS_QUERY, {})
        if not isinstance(threads, list):
            raise UnitalkSourceError(502, "Unitalk chats could not be read", f"{THREADS_QUERY} returned no list")
        gate = asyncio.Semaphore(MAX_PARALLEL_THREADS)

        async def with_messages(thread: dict[str, Any]) -> tuple[dict[str, Any], list[Any]]:
            async with gate:
                messages = await _query(client, convex_url, token, MESSAGES_QUERY, {"threadId": thread["id"]})
            return thread, messages if isinstance(messages, list) else []

        return list(await asyncio.gather(*(
            with_messages(thread)
            for thread in threads
            if isinstance(thread, dict) and isinstance(thread.get("id"), str)
        )))
