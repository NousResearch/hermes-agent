"""Bounded MCP OAuth exchanges that can finish during caller cancellation."""

from __future__ import annotations

import asyncio

import anyio

# Only the exchange gets a grace period, never the cancelled resource request.
_active: set[asyncio.Task] = set()


def is_refresh_exchange(task: asyncio.Task) -> bool:
    return task in _active


async def _exchange(client, request, timeout):
    try:
        with anyio.fail_after(timeout):
            return await client.send(request, auth=None, follow_redirects=False)
    except TimeoutError as exc:
        from tools.mcp.connection import sdk_httpx  # health: allow PLC0415 -- connection imports the auth provider

        raise sdk_httpx().ReadTimeout("MCP OAuth refresh timed out", request=request) from exc


async def finish_refresh(provider, client, request, inner, timeout):
    """Keep SDK response handling and persistence in the task owning the lock and fence."""
    task = asyncio.create_task(_exchange(client, request, timeout))
    _active.add(task)
    cancelled = None
    with anyio.CancelScope() as scope:
        try:
            while not task.done():
                try:
                    await asyncio.shield(task)
                except asyncio.CancelledError as exc:
                    # AnyIO repeats cancellation at checkpoints; asyncio callers may cancel again.
                    scope.shield = True
                    cancelled = exc
            response = task.result()
            await provider._maybe_flag_poisoned_client(response)
            return await inner.asend(response)
        finally:
            _active.discard(task)
            if cancelled is not None:
                raise cancelled from None
