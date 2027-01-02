"""MCP OAuth refreshes that outlive the request which started them.

A server may replace the refresh token as soon as the request reaches it. Its answer then holds the only usable
one, so dropping a late answer signs the user out.
"""

from __future__ import annotations

import asyncio
import copy
import logging
from pathlib import Path
from typing import Any

from tools.mcp.auth.storage import release_refresh_fence

logger = logging.getLogger(__name__)

# How long an answer is waited for after the request went out. The refresh fence is held meanwhile, so this is
# also how long a server that never answers keeps every process from refreshing this sign-in.
LATE_ANSWER_SECONDS = 120.0
# Server shutdown can spend 10s waiting for its task before cancelling it.
# Leave cleanup time inside the 15s reload budget, even for a silent issuer.
_SHUTDOWN_GRACE_SECONDS = 3.0
_active: dict[asyncio.Task, Path] = {}


def track_refresh(task: asyncio.Task, storage: Any) -> None:
    """Keep *task*, which refreshes the sign-in in *storage*, referenced and known to shutdown until it ends."""
    _active[task] = storage._tokens_path()
    task.add_done_callback(lambda done: _active.pop(done, None))


def is_refresh_exchange(task: asyncio.Task) -> bool:
    return task in _active


def has_active_refreshes(loop: asyncio.AbstractEventLoop | None) -> bool:
    return any(task.get_loop() is loop for task in list(_active))


async def settle_refreshes(token_file: Path | None) -> None:
    """Give the refreshes of a server being shut down a moment to end, then stop them: a server added again must
    not find its sign-in locked by a token endpoint that says nothing. Keyed by the token file, because another
    profile may have a server of the same name."""
    loop = asyncio.get_running_loop()
    tasks = [task for task, path in list(_active.items()) if path == token_file and task.get_loop() is loop]
    if tasks:
        _, stalled = await asyncio.wait(tasks, timeout=_SHUTDOWN_GRACE_SECONDS)
        for task in stalled:
            task.cancel()
        await asyncio.gather(*stalled, return_exceptions=True)


async def save_renewed(provider: Any, storage: Any, prior: Any, response: Any) -> None:
    """Save the grant in *response* in place of *prior*, for the next request to read from the token file."""
    from mcp.shared.auth import OAuthToken  # health: allow PLC0415 -- keep mcp SDK lazy on startup
    from tools.mcp.auth.coordinator import _metadata_issuer  # health: allow PLC0415 -- coordinator imports this module

    response.raise_for_status()
    renewed = OAuthToken.model_validate_json(response.content)
    # A refresh response may omit what did not change (RFC 6749 §6).
    renewed.refresh_token = renewed.refresh_token or prior.refresh_token
    renewed.scope = renewed.scope or prior.scope
    storage.bind_issuer(_metadata_issuer(provider.context) or storage.loaded_issuer)
    with storage.holding(prior) as unchanged:  # a new sign-in or a logout meanwhile wins
        if unchanged:
            await storage.set_tokens(renewed)
            asked_with, not_granted = provider._hermes_not_granted
            if asked_with == prior.access_token:
                provider._hermes_not_granted = (renewed.access_token, not_granted)


async def _exchange(new_client, request):
    # Its own client: the connection's one is closed when the caller's failure ends the connection.
    request.extensions["timeout"] = {**request.extensions["timeout"], "read": LATE_ANSWER_SECONDS}
    try:
        async with new_client() as client, asyncio.timeout(LATE_ANSWER_SECONDS):
            return await client.send(request, auth=None, follow_redirects=False)
    except TimeoutError as exc:
        raise _timed_out(request) from exc


def _timed_out(request):
    from tools.mcp.connection import sdk_httpx  # health: allow PLC0415 -- connection imports the auth provider

    return sdk_httpx().ReadTimeout("MCP OAuth refresh timed out", request=request)


async def finish_refresh(provider, new_client, request, inner, timeout):
    """Send the refresh *request* and step *inner* with the answer. A caller that is cancelled, or has waited
    *timeout*, leaves at once; the refresh then keeps the fence and saves its late answer itself."""
    storage, prior = copy.copy(provider._hermes_storage()), provider.context.current_tokens
    left, fence = False, None

    async def save_late(response) -> None:
        try:
            await save_renewed(provider, storage, prior, response)
            logger.info("MCP OAuth '%s': saved a refresh that was answered late", provider._hermes_server_name)
        except Exception as exc:  # health: allow BLE001 -- nobody is left to raise to; details may hold the token
            logger.warning("MCP OAuth '%s': late refresh was not saved (%s)", provider._hermes_server_name, type(exc).__name__)

    async def run():
        try:
            response = await _exchange(new_client, request)
            if left:
                await save_late(response)
            return response
        except Exception as exc:
            if not left:
                raise
            logger.warning("MCP OAuth '%s': refresh failed after its caller left (%s)",
                           provider._hermes_server_name, type(exc).__name__)
        finally:
            if left and fence is not None:
                release_refresh_fence(fence)

    async def leave() -> None:
        nonlocal left, fence
        if not task.done():
            left = True
            fence, provider._hermes_fence = provider._hermes_fence, None
        elif not task.cancelled() and task.exception() is None:
            await save_late(task.result())

    task = asyncio.create_task(run())
    track_refresh(task, storage)
    try:
        answered, _ = await asyncio.wait({task}, timeout=timeout)
    except asyncio.CancelledError:
        await leave()
        raise
    if not answered:
        await leave()
        raise _timed_out(request)
    response = task.result()
    await provider._maybe_flag_poisoned_client(response)
    return await inner.asend(response)
