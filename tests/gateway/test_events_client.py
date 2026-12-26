"""App events against a stand-in for the events service that keeps its promises: it sends an event again until the
event is acknowledged, believes ``savedThrough`` only with the incarnation it gave out, and closes with 1012 to restart.
"""

import asyncio
import dataclasses
import json
import os
import signal
import subprocess
import sys
from contextlib import asynccontextmanager
from pathlib import Path

import pytest
import websockets

from approval.context import _UNATTENDED_TURN_STARTERS
from gateway.config import GatewayConfig
from gateway.events_client import EventsLink, _Links, wake_conversation
from gateway.platforms.event import MessageEvent
from gateway.relay.redial_backoff import RedialBackoff
from gateway.run import GatewayRunner
from gateway.session_authority import initialize_session_authority
from gateway.session_contract import SessionActor
from gateway.session_local import create_local_session
from hermes_constants import get_hermes_home
from tests.gateway.test_automation_compression_media import _admit_human, _discord_owner
from tests.waiting import async_wait_until
from tools.connectors.event_inbox import AppEvent, EventInbox, LocalWatch

INCARNATION = "0b0e7a52-6a0f-4b7e-9d0c-0c8a3f1f2b11"


def _watch(session_key="agent:main:discord:dm:42", what="new issues in hermes"):
    return LocalWatch("sub-1", "watch_1", "inst_1", "default", session_key, "GitHub", what)


class Service:
    def __init__(self, events):
        self.events = [{"seq": n, "deliveryId": f"d-{n}", "subscriptionId": "sub-1", "target": "", "itemId": f"i-{n}",
                        "revision": 1, "unsure": False, "payload": json.dumps({"title": f"Issue {n}"})}
                       for n in range(1, events + 1)]
        self.acked, self.hellos, self.sent = 0, [], []
        self.incarnation, self.restart_after, self.comes_back_as = INCARNATION, None, INCARNATION
        self.all_acked = asyncio.Event()

    async def __call__(self, socket):
        hello = json.loads(await socket.recv())
        self.hellos.append((hello.get("incarnation"), hello["savedThrough"]))
        if hello.get("incarnation") == self.incarnation:
            self.acked = max(self.acked, hello["savedThrough"])
        await socket.send(json.dumps({"type": "ready", "incarnation": self.incarnation, "savedThrough": self.acked,
                                      "lastSeq": len(self.events)}))
        # Two events a frame, the next frame sent before the last is acknowledged.
        frames = [self.events[at:at + 2] for at in range(self.acked, len(self.events), 2)]
        for frame in frames:
            self.sent += [event["seq"] for event in frame]
            await socket.send(json.dumps({"type": "event.deliver", "from": frame[0]["seq"], "to": frame[-1]["seq"],
                                          "events": frame, "expired": []}))
        while self.acked < len(self.events):
            self.acked = json.loads(await socket.recv())["to"]
            if self.restart_after is not None and self.acked >= self.restart_after:
                self.restart_after = None
                if self.comes_back_as != self.incarnation:
                    self.incarnation, self.acked = self.comes_back_as, 0
                await socket.close(1012, "restart")
                return
        self.all_acked.set()
        await socket.wait_closed()

    @asynccontextmanager
    async def serving(self):
        async with websockets.serve(self, "127.0.0.1", 0) as server:
            yield f"ws://127.0.0.1:{server.sockets[0].getsockname()[1]}"


def _link(url, inbox):
    async def token():
        return "token"

    return EventsLink("inst_1", url, inbox, token, lambda: None, RedialBackoff(0.01, 0.01))


@asynccontextmanager
async def _linked(url, inbox):
    link = asyncio.create_task(_link(url, inbox).run())
    try:
        yield
    finally:
        link.cancel()
        await asyncio.gather(link, return_exceptions=True)


@asynccontextmanager
async def _refusing(error):
    """A service that answers the upgrade with 403 *error*, or without one accepts it and then closes with 4403."""
    async def revoke(socket):
        await socket.recv()
        await socket.close(4403, "revoked")

    def refuse(connection, _request):
        return connection.respond(403, json.dumps({"error": error})) if error else None

    async with websockets.serve(revoke, "127.0.0.1", 0, process_request=refuse) as server:
        yield f"ws://127.0.0.1:{server.sockets[0].getsockname()[1]}"


def _titles(inbox):
    return [json.loads(row["payload"])["title"] for row in inbox._read("SELECT payload FROM event_inbox ORDER BY rowid")]


# The real client in a process of its own, which dies on the first event at the moment named by argv.
_DYING_CLIENT = """
import asyncio, os, signal, sys, threading
from pathlib import Path
from gateway.events_client import EventsLink
from tools.connectors.event_inbox import EventInbox

url, path, moment = sys.argv[1:]
inbox = EventInbox(Path(path))
save = inbox.save
def die():
    os.kill(os.getpid(), signal.SIGKILL)
    threading.Event().wait()  # macOS lets a thread run on for a moment after the signal
def dying(agent_id, incarnation, through, events=()):
    if events and moment == "before the save":
        die()
    save(agent_id, incarnation, through, events)
    if events:
        die()
inbox.save = dying
async def token():
    return "token"
asyncio.run(EventsLink("inst_1", url, inbox, token, lambda: None).run())
"""


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("moment, resumes_at", [("before the save", 0), ("after the save, before the acknowledgement", 2)])
@pytest.mark.asyncio
async def test_a_client_killed_around_the_save_loses_nothing_and_keeps_nothing_twice(tmp_path, moment, resumes_at):
    path = tmp_path / "event_inbox.db"
    EventInbox(path).add_watch(_watch())
    service = Service(events=3)
    async with service.serving() as url:
        dead = await asyncio.to_thread(
            subprocess.run, [sys.executable, "-c", _DYING_CLIENT, url, str(path), moment], cwd=Path.cwd(), timeout=60,
            env={**os.environ, "PYTHONPATH": os.getcwd()}, capture_output=True)
        assert dead.returncode == -signal.SIGKILL, dead.stderr.decode()
        assert service.acked == 0, "it died before it could acknowledge"
        inbox = EventInbox(path)
        async with _linked(url, inbox):
            await asyncio.wait_for(service.all_acked.wait(), 10)
    assert service.hellos == [(None, 0), (INCARNATION, resumes_at)]
    assert _titles(inbox) == ["Issue 1", "Issue 2", "Issue 3"]


@pytest.mark.asyncio
@pytest.mark.parametrize("comes_back_as", [INCARNATION, "9c1f6c1e-3f55-4f0a-8a53-1d1b0f3f7a22"],
                         ids=["the same service", "one whose database was replaced"])
async def test_a_service_restart_in_the_middle_of_a_burst_delivers_every_event_once(tmp_path, comes_back_as):
    inbox = EventInbox(tmp_path / "event_inbox.db")
    inbox.add_watch(_watch())
    service = Service(events=8)
    service.restart_after, service.comes_back_as = 2, comes_back_as
    async with service.serving() as url, _linked(url, inbox):
        await asyncio.wait_for(service.all_acked.wait(), 10)
    assert len(service.hellos) == 2
    assert len(service.sent) > 8, "events on their way during the restart were sent again"
    assert _titles(inbox) == [f"Issue {n}" for n in range(1, 9)]


@pytest.mark.asyncio
@pytest.mark.parametrize("refusal", [None, "revoked"], ids=["while connected", "when it dials"])
async def test_a_revoked_agent_stops_dialling_and_its_watches_end_here_too(tmp_path, refusal):
    inbox = EventInbox(tmp_path / "event_inbox.db")
    other = dataclasses.replace(_watch(), subscription_id="sub-3", agent_id="inst_2")
    for watch in (_watch(), dataclasses.replace(_watch(), subscription_id="sub-2"), other):
        inbox.add_watch(watch)
    inbox.save("inst_1", INCARNATION, 2, [AppEvent(f"d-{n}", f"sub-{n}", "i", None, False, "{}") for n in (1, 2)])
    assert len(inbox.due(["default"])) == 1, "one wake holds the events of both watches"
    async with _refusing(refusal) as url:
        await asyncio.wait_for(_link(url, inbox).run(), 10)
    assert inbox.watches() == [other]
    assert inbox.due(["default"]) == [], "what it left waiting wakes nobody"


@pytest.mark.asyncio
async def test_a_login_that_names_no_agent_ends_no_watch(tmp_path):
    inbox = EventInbox(tmp_path / "event_inbox.db")
    inbox.add_watch(_watch())
    async with _refusing("not_an_agent") as url:
        assert await _link(url, inbox)._connection() == 3600, "an ordinary redial waits at most 0.01 seconds here"
    assert inbox.watches() == [_watch()]


@pytest.mark.asyncio
async def test_another_gateway_may_connect_only_after_this_connection_is_closed(tmp_path, monkeypatch):
    happened, closing, may_close = [], asyncio.Event(), asyncio.Event()

    async def slow_to_close(_self):
        try:
            await asyncio.Event().wait()
        finally:
            closing.set()
            await may_close.wait()
            happened.append("closed")

    monkeypatch.setattr("gateway.events_client.EventsLink.run", slow_to_close)
    monkeypatch.setattr("gateway.status_scoped_locks.release_scoped_lock", lambda *_lock: happened.append("lock free"))
    monkeypatch.setenv("HERMES_GATEWAY_LOCK_DIR", str(tmp_path / "locks"))
    inbox = EventInbox(tmp_path / "event_inbox.db")
    inbox.add_watch(_watch())
    links = _Links(lambda: None)
    await links.keep(inbox, {"default": None})
    inbox.end_watch("sub-1")
    stopping = asyncio.create_task(links.keep(inbox, {"default": None}))
    await asyncio.wait_for(closing.wait(), 10)
    await asyncio.wait({stopping}, timeout=0.2)
    may_close.set()
    await asyncio.wait_for(stopping, 10)
    assert happened == ["closed", "lock free"]


@pytest.mark.asyncio
async def test_a_profile_that_signs_out_does_not_stop_the_events_of_another_with_the_same_agent(tmp_path, monkeypatch):
    signed_in = {"work": "h.eyJhZ2VudF9pZCI6Imluc3RfMSJ9.work", "home": "h.eyJhZ2VudF9pZCI6Imluc3RfMSJ9.home"}
    homes = {name: tmp_path / name for name in signed_in}
    for home in homes.values():
        home.mkdir()
    monkeypatch.setattr("tools.managed_tool_gateway.read_nous_access_token", lambda: signed_in.get(get_hermes_home().name))
    monkeypatch.setattr("gateway.events_client.EventsLink.run", lambda _self: asyncio.Event().wait())
    monkeypatch.setenv("HERMES_GATEWAY_LOCK_DIR", str(tmp_path / "locks"))
    inbox = EventInbox(tmp_path / "event_inbox.db")
    for name in homes:
        inbox.add_watch(dataclasses.replace(_watch(), subscription_id=name, profile=name))
    links = _Links(lambda: None)
    try:
        await links.keep(inbox, homes)
        assert await links.token_of("inst_1") == signed_in.pop("work")
        assert await links.token_of("inst_1") == signed_in["home"]
        inbox.end_watch("home")
        await links.keep(inbox, homes)
        assert await links.token_of("inst_1") is None, "a profile that watches nothing lends no login"
    finally:
        await links.close()


@pytest.mark.asyncio
async def test_a_desktop_or_terminal_chat_nobody_looks_at_gets_its_turn_and_nobody_approves_for_it(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    runner = GatewayRunner(GatewayConfig(sessions_dir=tmp_path / "sessions"))
    authority = await initialize_session_authority(runner, profile_id="default", instance_id="owner")
    viewer = SessionActor("me", "default", frozenset({"session:create", "session:submit", "session:read"}), "viewer")
    chat = create_local_session(authority, viewer, {"request_id": "cli", "source": "cli", "model": "m", "toolsets": []})
    turns = []

    async def turn(event):
        turns.append(event)
        return "[SILENT]"

    monkeypatch.setattr(runner, "_handle_message", turn)
    inbox = EventInbox(tmp_path / "event_inbox.db")
    inbox.add_watch(_watch(authority.sessions[chat.session_id].route))
    inbox.save("inst_1", INCARNATION, 1, [AppEvent("d-1", "sub-1", "i-1", None, False, "{}")])
    [wake] = inbox.due(["default"])
    assert await wake_conversation(runner, wake, None)
    await async_wait_until(lambda: turns, timeout=10, what="the turn")
    assert [(event.text, event.turn_origin() in _UNATTENDED_TURN_STARTERS) for event in turns] == [(wake.text, True)]


@pytest.mark.asyncio
async def test_a_wake_handed_over_twice_is_one_turn(tmp_path, monkeypatch):
    """The gateway dies after it queued the turn and before the inbox noted that. Meanwhile more arrives, and the agent
    rewords the watch: neither may change what is handed over again."""
    runner, _, authority, source = await _discord_owner(tmp_path, monkeypatch)
    root = (await _admit_human(runner, authority, MessageEvent(text="hi", source=source, message_id="h"))).ref.session_id
    key = runner.session_store._generate_session_key(source)
    inbox = EventInbox(tmp_path / "event_inbox.db")
    inbox.add_watch(_watch(key))
    service = Service(events=1)
    async with service.serving() as url, _linked(url, inbox):
        await asyncio.wait_for(service.all_acked.wait(), 10)

    [wake] = inbox.due(["default"])
    assert await wake_conversation(runner, wake, None)
    inbox.add_watch(_watch(key, what="urgent issues only"))
    inbox._db.execute("INSERT INTO event_inbox VALUES ('d-2', 'sub-1', 'i-2', NULL, 0, '{}', 9e9, NULL)")
    [again] = EventInbox(tmp_path / "event_inbox.db").due(["default"])
    assert await wake_conversation(runner, again, None)
    inbox.handed_over(again)

    rows = authority.persistence.admissions.list(session_id=root, pending_only=False)
    assert [row.payload["text"] for row in rows] == ["hi", wake.text]
    assert "new issues in hermes" in wake.text and "Issue 1" in wake.text
    assert inbox.due(["default"]) == [], "the next events wait, so that a busy app is not one turn per event"
    inbox.save("inst_1", INCARNATION, 1, [AppEvent("d-1", "sub-1", "i-1", None, False, "{}")])
    monkeypatch.setattr("tools.connectors.event_inbox.WAKE_GAP_SECONDS", 0)
    [later] = inbox.due(["default"])
    assert "item i-2" in later.text and "item i-1" not in later.text, "an event that came again wakes nobody again"
