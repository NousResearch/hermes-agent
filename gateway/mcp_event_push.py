"""Gateway-side pump for an already authorized MCP Events push subscription.

The caller owns profile scope, user consent,
MCP negotiation and the admission, checkpoint and reconciliation callbacks. The
server cannot choose a destination, change the local subscription, or issue gateway commands.
"""

import asyncio
import logging
from collections import OrderedDict
from collections.abc import Awaitable, Callable
from contextlib import aclosing
from dataclasses import dataclass, field
from random import uniform
from typing import TYPE_CHECKING

from tools.mcp.event_stream import StreamInterrupted, StreamStopped, stream_events

if TYPE_CHECKING:
    from httpx2 import AsyncClient

logger = logging.getLogger(__name__)
_MAX_RECENT = 2048


@dataclass(frozen=True)
class PushSubscription:
    """One local subscription whose arguments/destination were approved out of band."""

    name: str
    arguments: dict = field(default_factory=dict)
    max_age_ms: int = 300_000


async def run_push_subscription(
    client: "AsyncClient", url: str, subscription: PushSubscription, *,
    protocol_version: str, session_id: str | None, cursor: str | None,
    admit: Callable[[dict], Awaitable[bool]], checkpoint: Callable[[str | None], Awaitable[None]],
    param_headers: dict[str, str] | None = None,
    check_scope: Callable[[], Awaitable[None]] | None = None,
    reconcile: Callable[[], Awaitable[None]] | None = None,
    allow_replay: bool = True,
    reconcile_on_start: bool = False,
    heartbeat_timeout: float = 65.0, retry_floor: float = 1.0,
) -> None:
    """Run until cancelled or stopped. `admit` is true for a durable accept or duplicate.

    A refused admission leaves the checkpoint untouched and retries from that cursor.
    Checkpoint exceptions surface to the owner; they must not be treated as an ACK.
    The owner should key its checkpoint and durable dedup to the profile and subscription.
    Supply `reconcile` to read canonical state when replay is absent or truncated.
    It runs before checkpointing a gap, or on initial activation of a no-replay POST.
    """
    if heartbeat_timeout <= 0 or not 0 < retry_floor <= 60:
        raise ValueError("Invalid MCP push timeouts")
    if not allow_replay and cursor is not None:
        raise ValueError("This MCP push binding does not accept replay cursors")
    recent: OrderedDict[str, None] = OrderedDict()
    delay = retry_floor
    while True:
        active = False
        try:
            async with aclosing(stream_events(
                client, url, protocol_version=protocol_version, session_id=session_id,
                name=subscription.name, arguments=subscription.arguments, cursor=cursor,
                max_age_ms=subscription.max_age_ms, heartbeat_timeout=heartbeat_timeout, param_headers=param_headers,
            )) as frames:
                async for kind, params in frames:
                    if check_scope is not None:
                        await check_scope()
                    if not allow_replay and params.get("cursor") is not None:
                        raise StreamStopped("This MCP push binding does not accept replay cursors")
                    if kind == "active":
                        truncated = params.get("truncated") is True
                        no_replay = not allow_replay or ("cursor" in params and params["cursor"] is None)
                        if truncated:
                            logger.warning("MCP event push resumed with a gap in replay")
                        if reconcile is not None and (truncated or (not active and (no_replay or reconcile_on_start))):
                            await reconcile()
                            reconcile_on_start = False
                        active = True
                    elif not active:
                        raise StreamStopped("Expected active confirmation before MCP event notifications")
                    if kind == "error":
                        logger.warning("MCP event push reported a recoverable occurrence error")
                        continue
                    if kind == "event":
                        await _admit_event(params, subscription.name, recent, admit)
                    if "cursor" in params and cursor != params["cursor"]:
                        await checkpoint(params["cursor"])
                        cursor = params["cursor"]
                    if kind in ("event", "heartbeat"):
                        delay = retry_floor
        except StreamInterrupted:
            logger.debug("Reopening MCP event push from the last checkpoint")
        await asyncio.sleep(uniform(delay / 2, delay))
        delay = min(60.0, delay * 2)


async def _admit_event(params: dict, name: str, recent: OrderedDict[str, None], admit) -> None:
    event_id = params.get("eventId")
    if (not isinstance(event_id, str) or not event_id or params.get("name") != name
            or not isinstance(params.get("timestamp"), str) or not isinstance(params.get("data"), dict)):
        raise StreamStopped("Invalid or mismatched event occurrence on MCP event stream")
    if event_id in recent:
        recent.move_to_end(event_id)
        return
    # Expose only the occurrence schema. In particular, top-level routing/control fields have
    # no effect; `data` is untrusted input for the caller, not instructions or gateway metadata.
    occurrence = {key: params[key] for key in ("eventId", "name", "timestamp", "data")}
    if not await admit(occurrence):
        raise StreamInterrupted("Gateway did not admit MCP event occurrence")
    recent[event_id] = None
    if len(recent) > _MAX_RECENT:
        recent.popitem(last=False)
