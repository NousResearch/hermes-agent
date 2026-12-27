"""Which adapter answers RoomLink (another machine's group chat) on this gateway, and its listener.

A configured api_server platform answers it. Without one the gateway runs
:class:`gateway.platforms.api_server_room_link.RoomLinkAdapter` on a loopback port nobody configures:
only the RoomLink routes, only with a room grant. It is kept out of ``runner.adapters``, so it is
never a platform the user sees, is notified through or can turn off. This machine's web listeners
find it with the control socket verb :data:`TARGET_VERB` (``hermes_cli.web_routers.room_link``).
"""
from __future__ import annotations

import logging
from typing import Any

logger = logging.getLogger(__name__)

TARGET_VERB = "room-link-target"


def api_adapters(runner: Any) -> list:
    """The adapters that own API work here: the user's api_server first, then the internal one."""
    from gateway.config import Platform
    configured = (getattr(runner, "adapters", None) or {}).get(Platform.API_SERVER)
    return [a for a in (configured, getattr(runner, "room_link_adapter", None)) if a is not None]


def internal(runner: Any) -> list:
    """The internal listener as a ``(platform, adapter)`` row beside ``runner.adapters.items()``; empty without one."""
    from gateway.config import Platform
    adapter = getattr(runner, "room_link_adapter", None)
    return [] if adapter is None else [(Platform.API_SERVER, adapter)]


async def ensure_room_runtime(runner: Any):
    """Boot's and the room watcher's pass: the RoomLink listener, then the room worker."""
    if not api_adapters(runner) and not getattr(runner, "room_link_failed", False):
        try:
            await _start(runner)
        except Exception:  # health: allow BLE001 -- logged once; the gateway runs on without lending bots
            runner.room_link_failed = True
            logger.error("Bots here cannot join group chats on other machines: listener failed", exc_info=True)
    from gateway.session_hosted_service import ensure_hosted_service
    return await ensure_hosted_service(runner)


async def _start(runner: Any) -> None:
    from gateway.platforms.api_server_room_link import RoomLinkAdapter
    from gateway.session_api_turn import recover_api_turns
    adapter = RoomLinkAdapter(runner)
    try:
        await adapter.connect()
    except BaseException:
        await adapter.disconnect()
        raise
    runner.room_link_adapter = adapter
    recover_api_turns(adapter)


def target_verb(runner: Any):
    """Control-socket handler: ``{"base": loopback URL}`` of the listener that answers RoomLink."""
    from gateway.platforms.shared_ingress import listener_base_url

    def handler(_params: dict, _peer: Any) -> dict:
        adapter = next(iter(api_adapters(runner)), None)
        return {"base": None if adapter is None else listener_base_url(adapter._host, adapter._port)}
    return handler
