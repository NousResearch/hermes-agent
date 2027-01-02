"""App events: one WebSocket for each agent to the events service, and the hand-over of what arrived.

The service sends an item again until it is confirmed. Items are saved in ``tools/connectors/event_inbox.py`` before
they are confirmed, and handed over from there by a task of its own, so neither a crash nor a slow receiver costs one.
Whether there is anything to connect for is the service's answer. A login without the ``connector-events`` flag asks
nothing, and no file is made for it. What Hermes does with an item is ``gateway/app_events.py``.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import websockets
from websockets.exceptions import ConnectionClosed, InvalidStatus

from gateway import app_events
from gateway.app_events import AppEvent, AppItems
from gateway.relay.redial_backoff import RedialBackoff
from hermes_cli.config_backend import ConfigBackendUnavailable
from hermes_cli.urllib_security import dials_loopback, require_tls_or_loopback
from tools.connectors.event_inbox import EventInbox, event_inbox, inbox_path
from tools.connectors.events_plane import EventsRefused, agent_id_of, connect_url, has_triggers, refusal_of

if TYPE_CHECKING:
    from gateway.run import GatewayRunner

logger = logging.getLogger(__name__)

TakeAppItems = Callable[["GatewayRunner", AppItems], Awaitable[bool]]

FLAG = "connector-events"
_TICK_SECONDS = 5.0
_LOGIN_SECONDS = 60.0
_AFTER_ERROR_SECONDS = 60.0
_DROP_OLD_SECONDS = 3600.0
_READY_SECONDS = 10.0
_REPLACED_CLOSE_CODE, _REPLACED_WAIT_SECONDS = 4409, 60.0
_REVOKED_CLOSE_CODE = 4403
# Far above 20 events of 32 KiB: a frame over the limit would close the line, and come again.
_MAX_FRAME_BYTES = 8 * 1024 * 1024
_TAKE_SECONDS = 60.0
_NOT_NOW_SECONDS = 300.0
_LOCK_SCOPE = "events-plane"
# A config that cannot be read is a SystemExit, and one that leaves a task ends the gateway's loop.
_ANY_ERROR = (Exception, ConfigBackendUnavailable)


@dataclass(frozen=True)
class LinkEnd:
    """Why a connection is not made again with this token."""

    kind: Literal["revoked", "not_an_agent"]
    token: str = field(repr=False)


class _Connect(websockets.connect):
    """``websockets`` follows a redirect and sends the login along, to whatever address the answer names."""

    def process_redirect(self, exc: Exception) -> Exception:
        return exc


class EventsLink:
    """One agent's connection. ``read_token`` returns that agent's Portal token, or None while there is none.
    ``own_profile`` names the profile that gets what names none. ``on_saved`` gets the number of new items of each
    delivery."""

    def __init__(self, agent_id: str, url: str, inbox: EventInbox, read_token: Callable[[], Awaitable[str | None]],
                 own_profile: Callable[[], str], on_saved: Callable[[int], None], backoff: RedialBackoff | None = None):
        self._agent_id, self._url, self._inbox = agent_id, url, inbox
        self._read_token, self._own_profile, self._on_saved = read_token, own_profile, on_saved
        self._backoff = backoff or RedialBackoff()

    async def run(self) -> LinkEnd:
        while not isinstance(outcome := await self._connection(), LinkEnd):
            await asyncio.sleep(outcome)
        return outcome

    async def _connection(self) -> float | LinkEnd:
        """Hold one connection until it ends. Returns how long to wait before the next one, or why there is none."""
        token = await self._read_token()
        if token is None:
            return self._backoff.next_delay()
        connection, close_code, retry_after = object(), None, 0.0
        try:
            async with _Connect(
                    require_tls_or_loopback(self._url), additional_headers={"Authorization": f"Bearer {token}"},
                    max_size=_MAX_FRAME_BYTES, ping_interval=30, ping_timeout=60,
                    proxy=None if dials_loopback(self._url) else True) as socket:
                await self._receive(socket, lambda: self._backoff.connection_up(connection))
        except InvalidStatus as exc:
            refusal = refusal_of(exc.response.status_code, exc.response.body, exc.response.headers)
            logger.info("events service refused the connection (HTTP %s, %s)", exc.response.status_code, refusal.kind)
            if refusal.kind == "login":
                await asyncio.to_thread(_refuse_token, token)
            elif refusal.kind != "later":
                return LinkEnd(refusal.kind, token)
            retry_after = refusal.retry_after
        except ConnectionClosed as exc:
            close_code = exc.rcvd.code if exc.rcvd else None
            logger.info("events connection closed (%s)", close_code or "lost")
            if close_code == _REVOKED_CLOSE_CODE:
                return LinkEnd("revoked", token)
        except (OSError, TimeoutError, websockets.WebSocketException) as exc:
            logger.info("events connection failed: %s", type(exc).__name__)
        except _ANY_ERROR:
            # What was not confirmed comes again.
            logger.exception("app events could not be received; trying again")
        self._backoff.connection_down(connection, close_code)
        if close_code == _REPLACED_CLOSE_CODE:
            return _REPLACED_WAIT_SECONDS
        return max(self._backoff.next_delay(), retry_after)

    async def _receive(self, socket: Any, ready: Callable[[], None]) -> None:
        incarnation, saved_through = await asyncio.to_thread(self._inbox.cursor, self._agent_id)
        await socket.send(json.dumps({"type": "hello", "savedThrough": saved_through,
                                      **({"incarnation": incarnation} if incarnation else {})}))
        greeting = json.loads(await asyncio.wait_for(socket.recv(), _READY_SECONDS))
        if greeting["type"] != "ready":
            raise ValueError("the events service did not answer hello with ready")
        incarnation = greeting["incarnation"]
        saved_through, last_seq = _seq(greeting["savedThrough"]), _seq(greeting["lastSeq"])
        await asyncio.to_thread(self._inbox.ready, self._agent_id, incarnation, saved_through, last_seq)
        ready()
        logger.info("events connection ready (saved through %s of %s)", saved_through, last_seq)
        while True:
            frame = json.loads(await socket.recv())
            if frame["type"] != "event.deliver":
                continue
            through = _seq(frame["to"])
            new = await asyncio.to_thread(self._inbox.save, self._agent_id, incarnation, through,
                                          _entries(frame, "items"), _entries(frame, "expired"), self._own_profile())
            self._on_saved(new)  # before the line can drop: what is saved does not come again
            await socket.send(json.dumps({"type": "event.ack", "to": through}))


def _seq(value: Any) -> int:
    if type(value) is not int or not 0 <= value < 2**63:
        raise ValueError("not a sequence number")
    return value


def _entries(frame: dict[str, Any], name: str) -> list[Any]:
    """What is not a list is kept as one entry, because nothing may be confirmed that is not saved."""
    value = frame.get(name, [])
    return value if isinstance(value, list) else [value]


def _refuse_token(token: str) -> None:
    from tools.managed_tool_gateway import reject_nous_access_token
    reject_nous_access_token(token)


def _profile_scope(home: Path | None):
    if home is None:
        from tui_gateway.launch_profile_policy import async_launch_profile_scope_if_multiplexed
        return async_launch_profile_scope_if_multiplexed()
    from gateway.run import _async_profile_runtime_scope
    return _async_profile_runtime_scope(home)


async def _served_homes(runner: GatewayRunner) -> dict[str, Path | None]:
    from gateway.run import _resolve_handoff_watch_scopes
    from tools.managed_gateway_identity import calling_profile
    async with _profile_scope(None):
        own = calling_profile()
    return {name or own: home for name, home in await _resolve_handoff_watch_scopes(runner)}


async def app_events_watcher(runner: GatewayRunner, *, take: TakeAppItems | None = None) -> None:
    """Keep a connection for each agent that has a trigger, and hand over what arrived."""
    arrived = asyncio.Event()

    def on_saved(new: int) -> None:
        if new:
            runner._scale_to_zero_note_real_inbound()
        arrived.set()  # also without a new item: this can be the end of a backlog that held the others back

    async with asyncio.TaskGroup() as tasks:
        tasks.create_task(_Links(runner, on_saved).run(), name="events-links")
        tasks.create_task(_HandOver(runner, take, arrived).run(), name="events-hand-over")


_Login = tuple[Path | None, str]  # a profile's home and the token on its disk


def _by_agent(logins: dict[str, _Login]) -> dict[str, dict[str, _Login]]:
    agents: dict[str, dict[str, _Login]] = {}
    for name, login in logins.items():
        if (agent_id := agent_id_of(login[1])) is not None:
            agents.setdefault(agent_id, {})[name] = login
    return agents


@dataclass
class _Agent:
    """One agent that a served profile is signed in as, and what the service last said about it."""

    homes: dict[str, Path | None] = field(default_factory=dict)  # by profile
    saved: frozenset[str] = field(default=frozenset(), repr=False)  # the tokens on disk
    asked: frozenset[str] = field(default=frozenset(), repr=False)  # the tokens on disk when it was last asked
    refused: set[str] = field(default_factory=set, repr=False)  # the tokens it was revoked with
    times: int = 0  # event_ask.times when it was last asked
    ask_at: float | None = 0.0  # when to ask without another reason
    has_triggers: bool | None = None  # None: not known yet
    backoff: RedialBackoff = field(default_factory=lambda: RedialBackoff(5, 900))
    link: asyncio.Task[LinkEnd] | None = None

    def should_ask(self, times: int) -> bool:
        if self.saved <= self.refused:
            return False
        return (times != self.times or not self.saved <= self.asked
                or (self.ask_at is not None and time.monotonic() >= self.ask_at))


class _Links:
    """Asks the service for each agent whether it has a trigger, and holds its connection while it has."""

    def __init__(self, runner: GatewayRunner, on_saved: Callable[[int], None]):
        self._runner, self._on_saved = runner, on_saved
        self._agents: dict[str, _Agent] = {}
        self._logins: dict[str, _Login] = {}  # by profile
        self._times = 0
        self._logins_at = 0.0

    async def run(self) -> None:
        try:
            while self._runner._running:
                wait = _TICK_SECONDS
                try:
                    await self.keep()
                except _ANY_ERROR:
                    logger.exception("app event connections could not be checked; trying again later")
                    wait = _AFTER_ERROR_SECONDS
                await asyncio.sleep(wait)
        finally:
            await asyncio.gather(*map(self._close, self._agents), return_exceptions=True)

    async def keep(self) -> None:
        # Read before the question: a trigger that is written meanwhile then asks once more.
        times = await asyncio.to_thread(_asked_times)
        if times != self._times or time.monotonic() >= self._logins_at:
            await self._read_logins()
            self._times, self._logins_at = times, time.monotonic() + _LOGIN_SECONDS
        for agent_id, agent in self._agents.items():
            if agent.link is not None and agent.link.done():
                await self._ended(agent_id, agent.link)
            if agent.should_ask(times):
                await self._ask(agent_id, times)
            if agent.has_triggers and agent.link is None:
                await self._open(agent_id)
            elif agent.has_triggers is False:
                await self._close(agent_id)
        self._runner._app_triggers_wanted = any(agent.has_triggers is not False for agent in self._agents.values())

    async def _logins_on_disk(self) -> dict[str, _Login]:
        """By profile, without network. A login that cannot be read now counts as unchanged."""
        logins: dict[str, _Login] = {}
        for name, home in (await _served_homes(self._runner)).items():
            try:
                async with _profile_scope(home):
                    token = await asyncio.to_thread(_saved_token)
            except _ANY_ERROR:
                logger.exception("the login of profile %s could not be read for app events", name)
                token = self._logins[name][1] if name in self._logins else None
            if token is not None:
                logins[name] = home, token
        return logins

    async def _read_logins(self) -> None:
        agents = _by_agent(logins := await self._logins_on_disk())
        if self._agents.keys() - agents.keys():
            # The profiles are read one after another, so a login that moves meanwhile can be in none of them.
            # Whoever signed in before the other profile signed out is there by now.
            agents = _by_agent(logins := await self._logins_on_disk())
        self._logins = logins
        for agent_id in self._agents.keys() - agents.keys():
            await self._close(agent_id)
            del self._agents[agent_id]
        for agent_id, served in agents.items():
            agent = self._agents.setdefault(agent_id, _Agent())
            agent.homes = {name: home for name, (home, _token) in served.items()}
            agent.saved = frozenset(token for _home, token in served.values())

    async def _login(self, agent_id: str) -> tuple[Path | None, str] | None:
        """The first usable login of the agent, refreshed when it is about to expire."""
        agent = self._agents[agent_id]
        for home in agent.homes.values():
            try:
                async with _profile_scope(home):
                    token = await asyncio.to_thread(_live_token, agent_id, frozenset(agent.refused))
            except _ANY_ERROR:
                logger.exception("a login for app events could not be read; trying the next one")
                continue
            if token is not None:
                return home, token
        logger.info("no usable Nous Portal login of the agent that app events are for")
        return None

    async def token_of(self, agent_id: str) -> str | None:
        login = await self._login(agent_id)
        return login[1] if login else None

    async def _ask(self, agent_id: str, times: int) -> None:
        agent = self._agents[agent_id]
        login = await self._login(agent_id)
        # Whatever happens below, only a clear answer ends the asking.
        agent.times, agent.asked = times, agent.saved
        agent.ask_at = time.monotonic() + (delay := agent.backoff.next_delay())
        if login is None:
            return
        home, token = login
        agent.asked = agent.saved | {token}
        try:
            async with _profile_scope(home):
                agent.has_triggers = await asyncio.to_thread(has_triggers, token)
        except EventsRefused as refusal:
            if refusal.kind == "revoked":
                await self._revoked(agent_id, token)
                return
            if refusal.kind != "not_an_agent":
                if refusal.kind == "login":
                    await asyncio.to_thread(_refuse_token, token)
                agent.ask_at = time.monotonic() + max(delay, refusal.retry_after)
                return
            agent.has_triggers = False
        agent.ask_at, agent.backoff.attempt = None, 0

    async def _revoked(self, agent_id: str, token: str) -> None:
        """The service takes the agent back only with another login, so nothing is asked before there is one."""
        agent = self._agents[agent_id]
        await self._close(agent_id)
        if (path := inbox_path()).exists():
            await asyncio.to_thread(lambda: event_inbox(path).end_agent(agent_id))
        agent.refused.add(token)
        agent.has_triggers, agent.ask_at = False, None
        logger.warning("this agent's access to app events was revoked")

    async def _ended(self, agent_id: str, link: asyncio.Task[LinkEnd]) -> None:
        await self._close(agent_id)
        if (error := link.exception()) is not None:
            logger.error("events connection stopped; starting it again", exc_info=error)
            return
        end, agent = link.result(), self._agents[agent_id]
        if end.kind == "revoked":
            await self._revoked(agent_id, end.token)
        else:
            agent.has_triggers, agent.asked = False, agent.saved | {end.token}

    async def _open(self, agent_id: str) -> None:
        from gateway.status import acquire_scoped_lock

        url, inbox = connect_url(), await asyncio.to_thread(event_inbox, inbox_path())
        # Another gateway of this machine may serve the same agent, and two connections replace each other for ever.
        held, _owner = await asyncio.to_thread(acquire_scoped_lock, _LOCK_SCOPE, agent_id)
        if held:
            agent = self._agents[agent_id]
            # The gateway's own profile comes first. Read at each delivery, because that profile can sign out.
            link = EventsLink(agent_id, url, inbox, lambda: self.token_of(agent_id),
                              lambda: next(iter(agent.homes)), self._on_saved)
            agent.link = asyncio.create_task(link.run(), name="events-link")

    async def _close(self, agent_id: str) -> None:
        from gateway.status_scoped_locks import release_scoped_lock

        agent = self._agents[agent_id]
        if agent.link is None:
            return
        agent.link.cancel()
        # The lock last: whoever takes it connects at once.
        await asyncio.gather(agent.link, return_exceptions=True)
        await asyncio.to_thread(release_scoped_lock, _LOCK_SCOPE, agent_id)
        agent.link = None


def _asked_times() -> int:
    path = inbox_path()
    return event_inbox(path).asked() if path.exists() else 0


def _saved_token() -> str | None:
    from tools.gateway_skills import token_flags
    from tools.managed_tool_gateway import peek_nous_access_token
    return peek_nous_access_token() if FLAG in token_flags() else None


def _agent_id() -> str | None:
    """The agent the profile is signed in as, also with a login that has expired."""
    from tools.managed_tool_gateway import peek_nous_access_token
    return agent_id_of(peek_nous_access_token())


def _live_token(agent_id: str, refused: frozenset[str]) -> str | None:
    from tools.managed_tool_gateway import peek_nous_access_token, read_nous_access_token
    if peek_nous_access_token() in refused:
        return None
    token = read_nous_access_token()
    return token if token is not None and token not in refused and agent_id_of(token) == agent_id else None


class _HandOver:
    """Offers each served profile what waits for it, in a task of its own for each profile."""

    def __init__(self, runner: GatewayRunner, take: TakeAppItems | None, arrived: asyncio.Event):
        self._runner, self._take, self._arrived = runner, take, arrived
        self._running: dict[str, asyncio.Task[None]] = {}
        self._again: set[str] = set()  # profiles for which something may have arrived during their hand-over
        self._not_before: dict[str, float] = {}
        self._drop_old_at = 0.0

    async def run(self) -> None:
        try:
            while self._runner._running:
                wait = _TICK_SECONDS
                try:
                    if (path := inbox_path()).exists():
                        await self._start(await asyncio.to_thread(event_inbox, path))
                except _ANY_ERROR:
                    logger.exception("app events could not be handed over; trying again later")
                    wait = _AFTER_ERROR_SECONDS
                with contextlib.suppress(TimeoutError):
                    await asyncio.wait_for(self._arrived.wait(), wait)
                self._arrived.clear()
        finally:
            for task in self._running.values():
                task.cancel()
            await asyncio.gather(*self._running.values(), return_exceptions=True)

    async def _start(self, inbox: EventInbox) -> None:
        if time.monotonic() >= self._drop_old_at:
            await asyncio.to_thread(inbox.drop_old)
            self._drop_old_at = time.monotonic() + _DROP_OLD_SECONDS
        for profile, home in (await _served_homes(self._runner)).items():
            running = self._running.get(profile)
            if running is not None and not running.done():
                self._again.add(profile)
            elif time.monotonic() >= self._not_before.get(profile, 0.0):
                self._running[profile] = asyncio.create_task(self._offer(inbox, profile, home),
                                                             name="events-hand-over-profile")

    async def _offer(self, inbox: EventInbox, profile: str, home: Path | None) -> None:
        try:
            while True:
                async with _profile_scope(home):
                    agent_id = await asyncio.to_thread(_agent_id)
                    items = await asyncio.to_thread(inbox.waiting, profile, agent_id) if agent_id else ()
                    if not items:
                        return
                    apps = {item.app for item in items if isinstance(item, AppEvent)}
                    off = await asyncio.to_thread(_apps_off, apps)
                    held = {item.id for item in items if isinstance(item, AppEvent) and item.app in off}
                    if held:
                        await asyncio.to_thread(inbox.taken, profile, held)
                    items = tuple(item for item in items if item.id not in held)
                    if not items:
                        continue
                    ids = [item.id for item in items]
                    take = self._take or app_events.take_app_items
                    try:
                        taken = await asyncio.wait_for(take(self._runner, AppItems(profile, home, items)), _TAKE_SECONDS)
                    except _ANY_ERROR:
                        logger.exception("%d app items were not taken; trying again later", len(ids))
                        await asyncio.to_thread(inbox.failed, profile, ids)
                        continue
                if not taken:
                    self._not_before[profile] = time.monotonic() + _NOT_NOW_SECONDS
                    return
                await asyncio.to_thread(inbox.taken, profile, ids)
        except _ANY_ERROR:
            logger.exception("app events could not be handed over; trying again later")
            self._not_before[profile] = time.monotonic() + _NOT_NOW_SECONDS
        finally:
            if profile in self._again:
                self._again.remove(profile)
                self._arrived.set()


def _apps_off(apps: set[str]) -> set[str]:
    """The apps this profile has turned off with ``hermes connectors disable``."""
    from tools.connectors.gateway.config import connector_allowed, load_config
    if not load_config().enabled:
        return apps
    return {app for app in apps if not connector_allowed(app)}
