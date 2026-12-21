"""One approval-callback listener per port, shared by every Mattermost bot in the process.

Each ``MattermostAdapter`` with approval buttons registers ``(port, secret)`` here. The first
registration on a port binds it; later ones (other profiles under ``multiplex_profiles``) join
the same listener, so N bots need no per-profile port or URL. A press is routed by its path
secret, then by the ``bot_id`` the card carries in its server-only action context, so it
reaches the adapter that posted the card and must pass that adapter's allowlist. The listener
closes when its last adapter unregisters.

Bots that configure different ports get one listener per port. A port held by another process
is NOT stepped past: the card URL (``approval_actions_url``) names the port Mattermost calls,
often through a reverse proxy, so binding a different one would post cards nobody can press.
The bind failure is logged and the adapter falls back to the text prompt.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any, Optional

from plugins.platforms.mattermost.exec_approval import callback_path

logger = logging.getLogger(__name__)


class _Listener:
    def __init__(self, port: int, loop: asyncio.AbstractEventLoop) -> None:
        self.port = port
        self.loop = loop
        self.bound_port: Optional[int] = None
        self.runner: Any = None
        self.adapters: dict[str, list[Any]] = {}  # path secret → adapters registered under it
        self.ready: Optional[asyncio.Task] = None

    async def start(self) -> bool:
        import aiohttp.web

        app = aiohttp.web.Application()
        app.router.add_post(callback_path("{secret}"), self.handle)
        runner = aiohttp.web.AppRunner(app, access_log=None)
        await runner.setup()
        site = aiohttp.web.TCPSite(runner, host="0.0.0.0", port=self.port)
        try:
            await site.start()
        except OSError as exc:  # port in use / not permitted
            logger.error("Mattermost: approval actions endpoint failed to bind port %s: %s", self.port, exc)
            await runner.cleanup()
            return False
        self.runner = runner
        server = getattr(site, "_server", None)
        sockets = getattr(server, "sockets", None) or ()
        self.bound_port = sockets[0].getsockname()[1] if sockets else self.port
        logger.info("Mattermost: approval actions endpoint listening on port %s", self.bound_port)
        return True

    def pick(self, secret: str, payload: Any) -> Optional[Any]:
        """The adapter a press belongs to: the card's ``bot_id``, else the adapter tracking the
        post, else the only adapter on this secret. ``None`` when that cannot be told apart."""
        adapters = self.adapters.get(secret) or []
        if not isinstance(payload, dict):
            return adapters[0] if len(adapters) == 1 else None
        context = payload.get("context")
        bot_id = str(context.get("bot_id") or "") if isinstance(context, dict) else ""
        if bot_id:
            # A card that names its bot goes to that bot or nowhere: never to another bot's allowlist.
            return next((a for a in adapters if getattr(a, "_bot_user_id", "") == bot_id), None)
        post_id = str(payload.get("post_id") or "")
        owner = next((a for a in adapters if post_id and post_id in getattr(a, "_approval_cards", {})), None)
        if owner is not None:
            return owner
        return adapters[0] if len(adapters) == 1 else None

    async def handle(self, request):
        import aiohttp.web

        secret = request.match_info.get("secret", "")
        if secret not in self.adapters:
            return aiohttp.web.json_response({}, status=404)
        try:
            payload = await request.json()
        except ValueError:  # malformed JSON / undecodable body (JSONDecodeError, UnicodeDecodeError)
            return aiohttp.web.json_response({}, status=400)
        adapter = self.pick(secret, payload)
        if adapter is None:
            from plugins.platforms.mattermost.exec_approval import action_response
            return aiohttp.web.json_response(action_response("stale", None))
        return await adapter._handle_approval_payload(payload)


_listeners: dict[int, _Listener] = {}


async def register(adapter: Any, port: int, secret: str) -> bool:
    """Attach *adapter* under *secret* to the listener on *port*, binding it on first use."""
    loop = asyncio.get_running_loop()
    listener = _listeners.get(port)
    if listener is not None and listener.loop is not loop:
        if not listener.loop.is_closed():
            logger.error("Mattermost: approval port %s is served on another event loop", port)
            return False
        _listeners.pop(port, None)  # left behind by a loop that has since closed
        listener = None
    if listener is None:
        listener = _listeners[port] = _Listener(port, loop)
        listener.ready = loop.create_task(listener.start())
    bucket = listener.adapters.setdefault(secret, [])
    if adapter not in bucket:
        bucket.append(adapter)
    assert listener.ready is not None
    if await asyncio.shield(listener.ready):
        return True
    _drop(listener, adapter)
    if _listeners.get(port) is listener:
        _listeners.pop(port, None)  # failed bind: the next registration retries from scratch
    return False


def _drop(listener: _Listener, adapter: Any) -> None:
    for secret in list(listener.adapters):
        bucket = [a for a in listener.adapters[secret] if a is not adapter]
        if bucket:
            listener.adapters[secret] = bucket
        else:
            del listener.adapters[secret]


async def unregister(adapter: Any) -> None:
    """Detach *adapter* everywhere; a listener with no adapters left is closed."""
    for port, listener in list(_listeners.items()):
        _drop(listener, adapter)
        if listener.adapters:
            continue
        if _listeners.get(port) is listener:
            del _listeners[port]
        if listener.ready is not None and not listener.ready.done():
            await asyncio.shield(listener.ready)
        if listener.runner is not None and not listener.loop.is_closed():
            await listener.runner.cleanup()
            listener.runner = None


def bound_port(port: int) -> Optional[int]:
    """The port the listener for *port* actually bound (differs only for ``0``); None if unbound."""
    listener = _listeners.get(port)
    return listener.bound_port if listener is not None else None
