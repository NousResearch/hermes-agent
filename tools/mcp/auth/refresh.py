"""Bounded MCP OAuth exchanges that can finish during caller cancellation."""

from __future__ import annotations

import asyncio
import logging

import anyio

logger = logging.getLogger(__name__)

# Server shutdown can spend 10s waiting for its task before cancelling it.
# Leave cleanup time inside the 15s reload budget, even for a silent issuer.
_CANCEL_GRACE_SECONDS = 3.0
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
    deadline = None
    with anyio.CancelScope() as scope:
        try:
            while not task.done():
                try:
                    await asyncio.shield(task)
                except asyncio.CancelledError as exc:
                    # AnyIO repeats cancellation at checkpoints; asyncio callers may cancel again.
                    if cancelled is None:
                        cancelled = exc
                        scope.shield = True
                        deadline = asyncio.get_running_loop().call_later(_CANCEL_GRACE_SECONDS, task.cancel)
            response = task.result()
            await provider._maybe_flag_poisoned_client(response)
            return await inner.asend(response)
        except Exception as exc:
            if cancelled is not None and not isinstance(exc, StopAsyncIteration):
                # The caller still gets cancellation. Never log response or storage details.
                logger.warning("MCP OAuth refresh failed after cancellation (%s)", type(exc).__name__)
            raise
        finally:
            if deadline is not None:
                deadline.cancel()
            _active.discard(task)
            if cancelled is not None:
                raise cancelled from None
