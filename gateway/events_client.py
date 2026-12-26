"""App events: one WebSocket per agent to the events service, and the conversations they wake.

The service sends an event again until it is acknowledged. Events are saved in ``tools/connectors/event_inbox.py``
before they are acknowledged, and handed over from there, so a crash at any point costs no event and starts no second
turn. Nothing here runs, and no connection is made, for an agent that watches nothing.

What an arriving event starts is :data:`WakeHandler`'s decision. :func:`wake_conversation`, the only one so far, gives
the conversation that asked a turn; an engine that sorts events first can take its place.
"""

from __future__ import annotations

import asyncio
import contextlib
import functools
import json
import logging
import sqlite3
import urllib.request
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any

import websockets
from websockets.exceptions import ConnectionClosed, InvalidStatus

from gateway.relay.redial_backoff import RedialBackoff
from hermes_cli.urllib_security import dials_loopback, require_tls_or_loopback
from tools.connectors.event_inbox import AppEvent, EventInbox, Wake, event_inbox, inbox_path

if TYPE_CHECKING:
    from gateway.run import GatewayRunner

logger = logging.getLogger(__name__)

WAKE_PRODUCER = "app-event"
WakeHandler = Callable[["GatewayRunner", Wake, Path | None], Awaitable[bool]]

_TICK_SECONDS = 5.0
_READY_SECONDS = 10.0
# The login names no agent. Asked again once an hour, because the next login may.
_REFUSED_WAIT_SECONDS = 3600.0
_REPLACED_CLOSE_CODE, _REPLACED_WAIT_SECONDS = 4409, 60.0
_REVOKED_CLOSE_CODE = 4403
# 20 events of 32 KiB each, escaped twice.
_MAX_FRAME_BYTES = 8 * 1024 * 1024
# The service closes a connection that has not acknowledged for 30 seconds.
_BODY_SECONDS = 20.0
_MAX_BODY_BYTES = 4 * 1024 * 1024


class EventsLink:
    """One agent's connection. ``read_token`` returns that agent's Portal token, or None while there is none."""

    def __init__(self, agent_id: str, url: str, inbox: EventInbox, read_token: Callable[[], Awaitable[str | None]],
                 on_saved: Callable[[], None], backoff: RedialBackoff | None = None):
        self._agent_id, self._url, self._inbox = agent_id, url, inbox
        self._read_token, self._on_saved = read_token, on_saved
        self._backoff = backoff or RedialBackoff()

    async def run(self) -> None:
        """Until the agent's access is revoked. The service never takes that agent back, so its watches end here too."""
        while (wait := await self._connection()) is not None:
            await asyncio.sleep(wait)
        logger.warning("this agent's access was revoked; its app watches have ended")
        await asyncio.to_thread(self._inbox.end_agent, self._agent_id)

    async def _connection(self) -> float | None:
        """Hold one connection until it ends. Returns how long to wait before the next, or None when there is none."""
        token = await self._read_token()
        if token is None:
            return self._backoff.next_delay()
        connection, close_code = object(), None
        try:
            async with websockets.connect(
                    require_tls_or_loopback(self._url), additional_headers={"Authorization": f"Bearer {token}"},
                    max_size=_MAX_FRAME_BYTES, ping_interval=30, ping_timeout=60,
                    proxy=None if dials_loopback(self._url) else True) as socket:
                await self._receive(socket, lambda: self._backoff.connection_up(connection))
        except InvalidStatus as exc:
            status = exc.response.status_code
            logger.info("events service refused the connection (HTTP %s)", status)
            if status == 401:
                await asyncio.to_thread(_refuse_token, token)
            if status == 403:
                return None if _says_revoked(exc.response.body) else _REFUSED_WAIT_SECONDS
        except ConnectionClosed as exc:
            close_code = exc.rcvd.code if exc.rcvd else None
            logger.info("events connection closed (%s)", close_code or "lost")
            if close_code == _REVOKED_CLOSE_CODE:
                return None
        except (OSError, TimeoutError, websockets.WebSocketException) as exc:
            logger.info("events connection failed: %s", type(exc).__name__)
        except (sqlite3.Error, KeyError, TypeError, ValueError):
            # Not acknowledged, so the service sends the same events again.
            logger.exception("events could not be read or saved")
        self._backoff.connection_down(connection, close_code)
        return _REPLACED_WAIT_SECONDS if close_code == _REPLACED_CLOSE_CODE else self._backoff.next_delay()

    async def _receive(self, socket: Any, ready: Callable[[], None]) -> None:
        incarnation, saved_through = await asyncio.to_thread(self._inbox.cursor, self._agent_id)
        await socket.send(json.dumps({"type": "hello", "savedThrough": saved_through,
                                      **({"incarnation": incarnation} if incarnation else {})}))
        greeting = json.loads(await asyncio.wait_for(socket.recv(), _READY_SECONDS))
        if greeting["type"] != "ready":
            raise ValueError(f"expected ready, got {greeting['type']!r}")
        incarnation = greeting["incarnation"]
        await asyncio.to_thread(self._inbox.save, self._agent_id, incarnation, greeting["savedThrough"])
        ready()
        logger.info("events connection ready (saved through %s of %s)", greeting["savedThrough"], greeting["lastSeq"])
        while True:
            frame = json.loads(await socket.recv())
            if frame["type"] != "event.deliver":
                continue
            events = await asyncio.wait_for(asyncio.to_thread(_events_of, frame), _BODY_SECONDS)
            await asyncio.to_thread(self._inbox.save, self._agent_id, incarnation, frame["to"], events)
            await socket.send(json.dumps({"type": "event.ack", "to": frame["to"]}))
            self._on_saved()


def _says_revoked(body: bytes | None) -> bool:
    try:
        return json.loads(body or b"{}").get("error") == "revoked"
    except (AttributeError, ValueError):  # a proxy's page, say, which tells nothing about the agent
        return False


def _events_of(frame: dict[str, Any]) -> list[AppEvent]:
    # A withdrawn event is only a number: access was taken away before it was sent.
    return [AppEvent(delivery_id=event["deliveryId"], subscription_id=event["subscriptionId"], item_id=event["itemId"],
                     occurred_at=event.get("occurredAt"), unsure=event["unsure"], payload=_payload_of(event))
            for event in frame["events"] if not event.get("withdrawn")]


def _payload_of(event: dict[str, Any]) -> str | None:
    """A large event comes as a link that expires, so its content is fetched before the event counts as saved. When
    that keeps failing the service sends the event without content."""
    if (url := event.get("payloadUrl")) is None:
        return event.get("payload")
    with urllib.request.urlopen(require_tls_or_loopback(url), timeout=_BODY_SECONDS) as response:
        return response.read(_MAX_BODY_BYTES).decode("utf-8", errors="replace")


def _refuse_token(token: str) -> None:
    from tools.managed_tool_gateway import reject_nous_access_token
    reject_nous_access_token(token)


async def wake_conversation(runner: GatewayRunner, wake: Wake, home: Path | None) -> bool:
    """Queue a turn for *wake* in its conversation. False when that is not possible now. The queue knows the wake by
    its id, so one handed over again after a crash is the same turn."""
    from gateway.session_automation import admit_route_wake
    from gateway.session_identity import replace_source
    from gateway.session_local_recovery import restore_completion_route
    from gateway.wake import _local_receipt
    from persistence.core.errors import AuthorityRefusal

    async with _profile_scope(home):
        restore_completion_route(runner, wake.session_key)
        entry = await asyncio.to_thread(runner.session_store.lookup_by_session_key, wake.session_key)
        restored = runner._restored_source(entry) if entry is not None else None
        if restored is None:
            return False
        source = replace_source(restored)
        adapter = runner._adapter_for_source(source)
        if adapter is None:
            return False
        try:
            return await admit_route_wake(runner, adapter, source, wake.text, WAKE_PRODUCER,
                                          _local_receipt(source, wake.summary), request_id=wake.wake_id)
        except AuthorityRefusal as exc:
            logger.info("app events for %s wait: %s", wake.session_key, exc.reason)
            return False


def _profile_scope(home: Path | None):
    if home is None:
        from tui_gateway.launch_profile_policy import async_launch_profile_scope_if_multiplexed
        return async_launch_profile_scope_if_multiplexed()
    from gateway.run import _async_profile_runtime_scope
    return _async_profile_runtime_scope(home)


async def app_events_watcher(runner: GatewayRunner, *, wake: WakeHandler = wake_conversation) -> None:
    """Keep one link per agent that watches something, and hand saved events over."""
    saved = asyncio.Event()
    links = _Links(saved.set)
    try:
        while runner._running:
            path = inbox_path()
            if path.exists():
                inbox = await asyncio.to_thread(event_inbox, path)
                homes = await _served_homes(runner)
                await links.keep(inbox, homes)
                await _hand_over(runner, inbox, homes, wake)
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(saved.wait(), _TICK_SECONDS)
            saved.clear()
    finally:
        await links.close()


async def _served_homes(runner: GatewayRunner) -> dict[str, Path | None]:
    from gateway.run import _resolve_handoff_watch_scopes
    from tools.managed_gateway_identity import calling_profile
    return {name or calling_profile(): home for name, home in await _resolve_handoff_watch_scopes(runner)}


_LOCK_SCOPE = "events-plane"


class _Links:
    """The running links by agent, and the homes of the profiles that watch through each: any of their logins will do."""

    def __init__(self, on_saved: Callable[[], None]):
        self._on_saved = on_saved
        self._running: dict[str, asyncio.Task[None]] = {}
        self._homes: dict[str, list[Path | None]] = {}

    async def keep(self, inbox: EventInbox, homes: dict[str, Path | None]) -> None:
        from gateway.status import acquire_scoped_lock
        from tools.connectors.events_plane import connect_url

        watches = await asyncio.to_thread(inbox.watches)
        served = dict.fromkeys((watch.agent_id, watch.profile) for watch in watches if watch.profile in homes)
        self._homes = {agent_id: [homes[profile] for agent, profile in served if agent == agent_id]
                       for agent_id, _profile in served}
        await self._stop(self._running.keys() - self._homes.keys())
        for agent_id in self._homes:
            if (link := self._running.get(agent_id)) is not None and not link.done():
                continue
            if link is not None:
                logger.error("events link stopped; starting it again", exc_info=link.exception())
            # Another gateway of this machine may serve the same agent, and two connections replace each other for ever.
            held, _owner = await asyncio.to_thread(acquire_scoped_lock, _LOCK_SCOPE, agent_id)
            if held:
                read_token = functools.partial(self.token_of, agent_id)
                self._running[agent_id] = asyncio.create_task(
                    EventsLink(agent_id, connect_url(), inbox, read_token, self._on_saved).run(), name="events-link")

    async def token_of(self, agent_id: str) -> str | None:
        from tools.connectors.events_plane import agent_id_of
        from tools.managed_tool_gateway import read_nous_access_token
        for home in self._homes.get(agent_id, ()):
            async with _profile_scope(home):
                token = await asyncio.to_thread(read_nous_access_token)
            if token is not None and agent_id_of(token) == agent_id:
                return token
        logger.info("no Nous Portal login of the agent these app events are for")
        return None

    async def close(self) -> None:
        await self._stop(set(self._running))

    async def _stop(self, agent_ids: set[str]) -> None:
        links = [self._running[agent_id] for agent_id in agent_ids]
        for link in links:
            link.cancel()
        # The lock last: whoever takes it connects at once, and two connections of one agent replace each other.
        await asyncio.gather(*links, return_exceptions=True)
        await asyncio.to_thread(_release, agent_ids)
        for agent_id in agent_ids:
            del self._running[agent_id]


def _release(agent_ids: set[str]) -> None:
    from gateway.status_scoped_locks import release_scoped_lock
    for agent_id in agent_ids:
        release_scoped_lock(_LOCK_SCOPE, agent_id)


async def _hand_over(runner: GatewayRunner, inbox: EventInbox, homes: dict[str, Path | None], wake: WakeHandler) -> None:
    for due in await asyncio.to_thread(inbox.due, homes):
        try:
            taken = await wake(runner, due, homes[due.profile])
        except Exception:
            logger.exception("app events were not handed over; trying again later")
            taken = False
        await asyncio.to_thread(inbox.handed_over if taken else inbox.try_later, due)
