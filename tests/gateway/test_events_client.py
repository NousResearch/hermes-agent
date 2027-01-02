"""App events against a stand-in for the events service that keeps its promises: it sends an item again until the item is
confirmed, believes ``savedThrough`` only with the incarnation it gave out, and closes with 1012 to restart.
"""

import asyncio
import contextlib
import functools
import itertools
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
import websockets

from gateway import app_events, events_client
from gateway.app_events import AppEvent, AppMissed, AppNotice, NotChecked
from gateway.relay.redial_backoff import RedialBackoff
from gateway.run import GatewayRunner
from hermes_cli.config_backend import ConfigBackendUnavailable
from hermes_cli.profile_identity import migrate_profile_identity, purge_profile_identity
from hermes_constants import get_hermes_home, reset_hermes_home_override, set_hermes_home_override
from tests.tools.test_gateway_skills import _sign_in
from tests.waiting import async_wait_until
from tools.connectors.event_inbox import EventInbox, inbox_path

MESSAGES = json.loads((Path(__file__).parents[1] / "fixtures/app_events/messages.json").read_text(encoding="utf-8"))
INCARNATION = MESSAGES["ready"]["incarnation"]


def event(seq, *, profile="default", app="github", **fields):
    return {"seq": seq, "kind": "event", "id": f"dlv_{seq}", "event_id": f"evt_{seq}", "at": "2026-12-30T16:33:00Z",
            "trigger": {"id": "atrg_x", "version": 1, "type": "T", "what": "w", "profile": profile},
            "app": app, "account_id": "acct_1", "account": "work", "item": f"i-{seq}", "not_checked": [],
            "event": {"title": f"Issue {seq}"}, "left_out": [], "data_use": [], **fields}


class Service:
    """``GET /v1/events/triggers`` and the WebSocket, on one port."""

    def __init__(self, *items, per_frame=20, expired=()):
        self.items, self.per_frame, self.expired = list(items), per_frame, list(expired)
        self.incarnation, self.acked = INCARNATION, 0
        self.triggers = (200, {"triggers": MESSAGES["triggers"]}, {})  # one paused trigger
        self.dial_refusal = None  # (status, body, headers)
        self.refused_logins = set()
        self.held_back_from = None  # the first number that does not go out yet
        self.close_after_hello = self.goes_wrong = None
        self.restart_after = self.comes_back_as = None
        self.asks, self.hellos, self.acks, self.sent, self.open = [], [], [], [], 0
        self.changed = asyncio.Condition()

    @property
    def last_seq(self):
        return max((item["seq"] for item in self.items), default=0)

    async def add(self, *items):
        async with self.changed:
            self.items += items
            self.changed.notify_all()

    async def drop(self):
        await self.socket.close(1012)

    def answer(self, connection, request):
        if request.path == "/v1/events/triggers":
            self.asks.append((time.monotonic(), request.headers["Authorization"], request.headers["x-hermes-profile"]))
            refused = request.headers["Authorization"] in self.refused_logins
            return self._respond(connection, *((401, {"error": "unauthorized"}, {}) if refused else self.triggers))
        return self._respond(connection, *self.dial_refusal) if self.dial_refusal else None

    @staticmethod
    def _respond(connection, status, body, headers):
        response = connection.respond(status, json.dumps(body))
        for name, value in headers.items():
            response.headers[name] = value
        return response

    async def connected(self, socket):
        hello = json.loads(await socket.recv())
        self.hellos.append((hello.get("incarnation"), hello["savedThrough"]))
        if self.goes_wrong:
            goes_wrong, self.goes_wrong = self.goes_wrong, None
            await goes_wrong(socket)
            await socket.wait_closed()
            return
        if self.close_after_hello:
            await socket.close(self.close_after_hello)
            return
        if hello.get("incarnation") == self.incarnation:
            self.acked = max(self.acked, hello["savedThrough"])
        await socket.send(json.dumps({**MESSAGES["ready"], "incarnation": self.incarnation, "savedThrough": self.acked,
                                      "lastSeq": self.last_seq}))
        await socket.send(json.dumps({"type": "event.future"}))
        self.open, self.socket = self.open + 1, socket
        sender = asyncio.create_task(self._send(socket, self.acked))
        try:
            async for message in socket:
                self.acked = json.loads(message)["to"]
                self.acks.append(self.acked)
                if self.restart_after is not None and self.acked >= self.restart_after:
                    self.restart_after = None
                    if self.comes_back_as != self.incarnation:
                        self.incarnation, self.acked = self.comes_back_as, 0
                    await socket.close(1012, "restart")
        finally:
            self.open -= 1
            sender.cancel()

    async def _send(self, socket, sent):
        """The next frame goes out before the last is confirmed."""
        while True:
            async with self.changed:
                await self.changed.wait_for(lambda: self.last_seq > sent and sent + 1 != self.held_back_from)
            frame = [item for item in self.items if item["seq"] > sent][:self.per_frame]
            expired = [gap for gap in self.expired if gap["to"] > sent]
            await socket.send(json.dumps({"type": "event.deliver", "from": sent + 1, "to": frame[-1]["seq"],
                                          "items": frame, "expired": expired}))
            sent = frame[-1]["seq"]
            self.sent += [item["seq"] for item in frame]


class Machine:
    """A Hermes root that is signed in as ``agent_1``, with a gateway that serves its profiles."""

    def __init__(self, home):
        self.home, self.calls, self.rounds = home, [], 0
        self.runner = SimpleNamespace(_running=True, config=SimpleNamespace(multiplex_profiles=True), _last_inbound_at=0.0)
        self.runner._scale_to_zero_note_real_inbound = functools.partial(
            GatewayRunner._scale_to_zero_note_real_inbound, self.runner)
        self.sign_in()

    @property
    def inbox(self):
        return EventInbox(self.home / "event_inbox.db")

    def waiting(self, profile):
        return self.inbox.waiting(profile, "agent_1")

    async def logins_read(self):
        """Until the logins have been read again from the start."""
        rounds = self.rounds
        await async_wait_until(lambda: self.rounds >= rounds + 2, what="another look at the logins")

    def sign_in(self, home=None, **claims):
        _sign_in(home or self.home, **{"agent_id": "agent_1", "flags": ["connector-events"], **claims})

    def profile(self, name):
        home = self.home / "profiles" / name
        home.mkdir(parents=True)
        (home / "config.yaml").write_text("{}\n")
        return home

    async def take(self, _runner, waiting):
        self.calls.append(waiting)
        return True

    def taken(self, profile=None):
        return [item for call in self.calls for item in call.items if profile in (None, call.profile)]

    @contextlib.asynccontextmanager
    async def receiving(self, service, monkeypatch, take=None):
        async with websockets.serve(service.connected, "127.0.0.1", 0, process_request=service.answer) as server:
            monkeypatch.setenv("EVENTS_GATEWAY_URL", f"ws://127.0.0.1:{server.sockets[0].getsockname()[1]}")
            watcher = asyncio.create_task(events_client.app_events_watcher(self.runner, take=take or self.take))
            try:
                yield
                assert not watcher.done(), watcher
            finally:
                watcher.cancel()
                await asyncio.gather(watcher, return_exceptions=True)


@pytest.fixture
def machine(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setenv("HERMES_GATEWAY_LOCK_DIR", str(tmp_path / "locks"))
    monkeypatch.setattr("tools.managed_tool_gateway._REFUSED_BEARERS", set())  # every test signs in with the same token
    monkeypatch.setattr(events_client, "_TICK_SECONDS", 0.02)
    monkeypatch.setattr(events_client, "_LOGIN_SECONDS", 0.04)
    monkeypatch.setattr(events_client, "RedialBackoff", lambda *_windows: RedialBackoff(0.01, 0.01))
    machine, read_logins = Machine(tmp_path), events_client._Links._read_logins

    async def counted(links):
        await read_logins(links)
        machine.rounds += 1

    monkeypatch.setattr(events_client._Links, "_read_logins", counted)
    return machine


async def _several_ticks():
    """Long enough for the loops to do what they must not do."""
    await asyncio.sleep(0.3)  # health: allow HX013 -- the claim is that nothing happens meanwhile


@pytest.mark.asyncio
async def test_the_service_s_example_messages_arrive_as_sent(machine, monkeypatch):
    machine.profile("work")
    machine.inbox._db.execute("INSERT INTO event_chat VALUES ('c_7Qm', 'default', 'agent:main:cli:dm:1')")
    frame = MESSAGES["deliver"]
    service = Service(*frame["items"], expired=frame["expired"])
    async with machine.receiving(service, monkeypatch):
        await async_wait_until(lambda: len(machine.taken()) == 9, what="every item")
    assert service.acks == [18] and len(service.hellos) == 1
    assert machine.runner._last_inbound_at > 0, "an event that arrives keeps a woken machine awake"
    assert sorted(call.profile for call in machine.calls) == ["default", "work"], "one call each"

    sent = {item["id"]: item for item in frame["items"] if item["kind"] == "event"}
    events = {item.id: item for item in machine.taken() if isinstance(item, AppEvent)}
    assert events.keys() == sent.keys()
    for item_id, raw in sent.items():
        got = events[item_id]
        assert (got.event, got.item, got.event_id, got.account_id, got.account, got.app, got.at) == (
            raw["event"], raw["item"], raw["event_id"], raw["account_id"], raw["account"], raw["app"], raw["at"])
        assert vars(got.trigger) == raw["trigger"]
        assert (list(got.data_use), list(got.left_out)) == (raw["data_use"], raw["left_out"])
    assert events["dlv_1"].not_checked == (NotChecked("issue.type", "missing"),)
    assert [item.id for item in machine.taken("work")] == ["dlv_4"]
    assert (events["dlv_1"].session_key, events["dlv_4"].chat, events["dlv_4"].session_key) == (
        "agent:main:cli:dm:1", None, None)
    notices = [item for item in machine.taken("default") if isinstance(item, AppNotice)]
    assert [(n.notice, n.trigger_ids, n.session_keys, n.reason) for n in notices] == [
        ("sign_in_expired", ("atrg_1",), ("agent:main:cli:dm:1",), ""),
        ("sign_in_back", ("atrg_1",), ("agent:main:cli:dm:1",), ""),
        ("trigger_stopped", ("atrg_1",), ("agent:main:cli:dm:1",), "The app no longer reports this."),
        ("access_removed", ("atrg_3",), (), "")]
    assert [item.count for item in machine.taken() if isinstance(item, AppMissed)] == [7]


@pytest.mark.asyncio
async def test_no_item_can_close_the_line(machine, monkeypatch, caplog):
    without_id, unknown = event(4), event(6, app="new_app", chat="c_gone", not_checked="?", event=["x"], new_field=1)
    del without_id["id"], without_id["app"], without_id["data_use"]
    service = Service(event(1, event={"text": "x" * 2_000_000}), {"seq": 2, "kind": "withdrawn"},
                      {"seq": 3, "kind": "future", "id": "f", "secret": "private words"}, without_id,
                      event(5, id="dlv_\ud800", data_use=["no_such_promise"], event={"text": "private words"}), unknown)
    async with machine.receiving(service, monkeypatch):
        await async_wait_until(lambda: len(machine.taken()) == 4, what="the four events")
        await _several_ticks()
    assert service.acks == [6] and len(service.hellos) == 1
    whole, nameless, bound, strange = machine.taken()
    assert len(whole.event["text"]) == 2_000_000
    assert (nameless.id, nameless.app) == (f"{INCARNATION}:4", "")
    assert nameless.data_use == ("no_training", "zero_retention"), "unknown never means free"
    assert (bound.event, bound.left_out, bound.data_use) == ({}, ("*",), ("no_such_promise",))
    assert (strange.app, strange.chat, strange.session_key, strange.not_checked, strange.event) == (
        "new_app", "c_gone", None, (), {})
    assert "private words" not in caplog.text
    [(body,)] = machine.inbox._db.execute("SELECT body FROM event_inbox WHERE kind = 'future'")
    assert json.loads(body)["secret"] == "private words", "a newer version can still read it"


@pytest.mark.asyncio
async def test_what_waited_comes_in_one_call(machine, monkeypatch):
    monkeypatch.setattr(events_client, "_TICK_SECONDS", 60)  # an arrival is handed over at once, not at the next tick
    service = Service(*(event(n) for n in range(1, 41)), *({"seq": n, "kind": "withdrawn"} for n in range(41, 46)))
    service.held_back_from = 41
    async with machine.receiving(service, monkeypatch):
        await async_wait_until(lambda: service.acks == [20, 40], what="the first two deliveries")
        await _several_ticks()
        assert not machine.calls, "more is on its way"
        service.held_back_from = None
        await service.add()
        await async_wait_until(lambda: machine.calls, what="the call")
        await service.add(event(46))
        await async_wait_until(lambda: len(machine.taken()) == 41, what="the next event")
    assert service.acks == [20, 40, 45, 46]
    assert [len(call.items) for call in machine.calls] == [40, 1]


@pytest.mark.asyncio
async def test_as_shipped_events_are_confirmed_and_wait(machine, monkeypatch):
    offers = []

    async def shipped(runner, waiting):
        offers.append(waiting)
        return await app_events.take_app_items(runner, waiting)

    (machine.home / "event_inbox.db").touch(0o644)  # as a copy by hand can leave it
    service = Service(event(1))
    async with machine.receiving(service, monkeypatch, take=shipped):
        await async_wait_until(lambda: offers, what="the offer")
        await service.add(event(2))
        await async_wait_until(lambda: service.acks == [1, 2], what="the confirmations")
        await _several_ticks()
    assert len(offers) == 1, "not now means for five minutes"
    assert [item.id for item in machine.waiting("default")] == ["dlv_1", "dlv_2"]
    tables = machine.inbox._db.execute("SELECT name FROM sqlite_master WHERE type = 'table'").fetchall()
    assert {name for (name,) in tables} == {"event_cursor", "event_inbox", "event_chat", "event_ask"}
    assert machine.inbox._db.execute("PRAGMA synchronous").fetchone()[0] == 2, "FULL: a power cut loses nothing saved"
    if os.name == "posix":
        assert {file.stat().st_mode & 0o777 for file in machine.home.glob("event_inbox.db*")} == {0o600}


@pytest.mark.parametrize("home, root", [
    ("", ""), ("profiles/work", ""), ("cache/scratch/staging", "cache/scratch/staging"),
    ("cache/scratch/staging/profiles/work", "cache/scratch/staging")])
def test_a_home_of_its_own_under_the_real_one_has_its_own_inbox(tmp_path, monkeypatch, home, root):
    real = tmp_path / ".hermes"
    (real / home).mkdir(parents=True)
    monkeypatch.setattr("hermes_constants._get_platform_default_hermes_home", lambda: real)
    monkeypatch.setenv("HERMES_HOME", str(real / home))
    assert inbox_path() == real / root / "event_inbox.db"
    token = set_hermes_home_override(real / "profiles" / "served")  # a turn of a profile this gateway serves
    try:
        assert inbox_path() == real / root / "event_inbox.db"
    finally:
        reset_hermes_home_override(token)


def test_what_was_handed_over_leaves_no_text_in_the_files(tmp_path):
    def text_left():
        return [name for name in ("event_inbox.db", "event_inbox.db-wal")
                if (tmp_path / name).exists() and b"Quarterly numbers" in (tmp_path / name).read_bytes()]

    inbox = EventInbox(tmp_path / "event_inbox.db")  # stays open, as in a running gateway
    for seq, text in ((1, "Quarterly numbers"), (2, "Quarterly numbers " * 2000)):
        inbox.save("agent_1", INCARNATION, seq, [event(seq, event={"subject": text})])
    assert text_left()
    inbox.taken("default", ["dlv_1"])
    inbox.end_agent("agent_1")
    assert text_left() == []


def test_the_gateway_starts_it_with_the_other_watchers_of_a_machine_that_has_an_owner():
    started = []
    GatewayRunner._start_owner_watchers(SimpleNamespace(
        _scale_to_zero_should_arm=lambda: False, _log_scale_to_zero_not_armed_reason=lambda: None,
        _start_status_report_watcher=lambda: None, _spawn_supervised=lambda _start, name: started.append(name)))
    assert started == ["app_events_watcher"]


@pytest.mark.asyncio
async def test_one_bad_item_does_not_hold_back_the_rest(machine, monkeypatch):
    monkeypatch.setattr("tools.connectors.event_inbox._MAX_RETRY_SECONDS", 0.02)
    tried = []

    async def take(runner, waiting):
        tried.append(len(waiting.items))
        if any(item.id == "dlv_3" for item in waiting.items):
            raise RuntimeError("cannot save this one")
        return await machine.take(runner, waiting)

    async with machine.receiving(Service(*(event(n) for n in range(1, 6))), monkeypatch, take=take):
        await async_wait_until(lambda: len(machine.taken()) == 4, what="the other four")
    assert tried[:3] == [5, 5, 5] and set(tried[3:]) == {1}
    assert [item.id for item in machine.taken()] == ["dlv_1", "dlv_2", "dlv_4", "dlv_5"]


@pytest.mark.asyncio
async def test_an_event_that_arrives_while_a_hand_over_ends_does_not_wait_for_the_next_tick(machine, monkeypatch):
    monkeypatch.setattr(events_client, "_TICK_SECONDS", 60)
    service, look, loop, late = Service(event(1)), EventInbox.waiting, asyncio.get_running_loop(), []

    def waiting(*args):
        items = look(*args)
        if machine.calls and not items and not late:
            late.append(True)  # the hand-over has found nothing more, and now something arrives
            asyncio.run_coroutine_threadsafe(service.add(event(2)), loop).result(10)
            asyncio.run_coroutine_threadsafe(_several_ticks(), loop).result(10)
        return items

    monkeypatch.setattr(EventInbox, "waiting", waiting)
    async with machine.receiving(service, monkeypatch):
        await async_wait_until(lambda: len(machine.taken()) == 2, what="the late event")


def test_a_call_holds_a_limited_amount_and_the_rest_follows(machine, monkeypatch):
    machine.inbox.save("agent_1", INCARNATION, 3, [event(1), event(2, event={"text": "x" * 900}), event(3)])
    monkeypatch.setattr("tools.connectors.event_inbox.MAX_CALL_BYTES", 600)
    for expected in (["dlv_1"], ["dlv_2"], ["dlv_3"], []):
        ids = [item.id for item in machine.waiting("default")]
        assert ids == expected
        machine.inbox.taken("default", ids)


@pytest.mark.asyncio
async def test_a_slow_function_delays_neither_confirmations_nor_another_profile(machine, monkeypatch):
    machine.profile("work")
    cancelled = []

    async def take(runner, waiting):
        if waiting.profile == "default":
            try:
                await asyncio.Event().wait()
            finally:
                cancelled.append(waiting)
        return await machine.take(runner, waiting)

    service = Service(event(1))
    async with machine.receiving(service, monkeypatch, take=take):
        await async_wait_until(lambda: service.acks == [1], what="the first confirmation")
        await service.add(event(2), event(3, profile="work"))
        await async_wait_until(lambda: machine.taken("work"), what="the other profile")
        assert service.acks == [1, 3] and not cancelled
    monkeypatch.setattr(events_client, "_TAKE_SECONDS", 0.05)
    async with machine.receiving(service, monkeypatch, take=take):
        await async_wait_until(lambda: len(cancelled) >= 2, what="the time limit")
        await async_wait_until(lambda: machine.inbox._db.execute(
            "SELECT count(*) FROM event_inbox WHERE tries > 0").fetchone()[0] == 2, what="the noted failure")


@pytest.mark.asyncio
async def test_it_connects_only_while_the_service_says_that_there_is_a_trigger(machine, monkeypatch):
    service = Service()
    there_is_one, service.triggers = service.triggers, (200, {"triggers": []}, {})
    async with machine.receiving(service, monkeypatch):
        await async_wait_until(lambda: machine.runner.__dict__.get("_app_triggers_wanted") is False, what="the no")
        await _several_ticks()
        assert (len(service.asks), service.hellos) == (1, [])

        service.triggers = there_is_one
        machine.inbox.ask_again()  # as another process does after a change
        await async_wait_until(lambda: service.open, what="the connection")
        assert machine.runner._app_triggers_wanted
        await _several_ticks()
        assert len(service.asks) == 2

        service.triggers = (200, {"triggers": []}, {})
        machine.inbox.ask_again()
        await async_wait_until(lambda: not service.open, what="the close")
    assert service.asks[0][2] == "default"


@pytest.mark.asyncio
@pytest.mark.parametrize("trouble", [(503, {"error": "not_ready"}, {"Retry-After": "1"}), (403, {"error": "forbidden"}, {}),
                                     (404, "Not Found", {}), (302, {}, {"Location": "/login"}), (200, "a sign-in page", {})],
                         ids=["not ready", "another 403", "a proxy's 404", "a redirect", "not an answer"])
async def test_no_clear_answer_is_never_a_no(machine, monkeypatch, trouble):
    service = Service(event(1))
    there_is_one, service.triggers = service.triggers, trouble
    async with machine.receiving(service, monkeypatch):
        await async_wait_until(lambda: len(service.asks) >= 2, what="the second question")
        if "Retry-After" in trouble[2]:
            assert service.asks[1][0] - service.asks[0][0] >= 1
        assert service.hellos == [] and machine.runner._app_triggers_wanted, "unknown keeps the gateway up"
        service.triggers = there_is_one
        await async_wait_until(lambda: service.open, what="the connection")

        service.triggers, asked = trouble, len(service.asks)
        machine.inbox.ask_again()
        await async_wait_until(lambda: len(service.asks) > asked, what="a question during the connection")
        await _several_ticks()
        assert service.open and len(service.hellos) == 1


@pytest.mark.asyncio
async def test_a_config_that_cannot_be_read_costs_a_retry_and_no_event_and_no_gateway(machine, monkeypatch):
    for name in ("_AFTER_ERROR_SECONDS", "_NOT_NOW_SECONDS"):
        monkeypatch.setattr(events_client, name, 0.02)
    machine.profile("broken")
    machine.sign_in(machine.profile("work"))
    unreadable = {"broken"}

    def fails(name, *times):
        real, calls = getattr(events_client, name), itertools.count(1)

        def call(*args):
            if next(calls) in times:
                raise ConfigBackendUnavailable("no config now")  # a SystemExit, which would end the loop
            return real(*args)

        monkeypatch.setattr(events_client, name, call)

    for name in ("has_triggers", "_apps_off", "_asked_times"):
        fails(name, 1)
    read, live = events_client._saved_token, events_client._live_token

    def saved_token():
        if get_hermes_home().name in unreadable:
            raise ConfigBackendUnavailable("no config now")
        return read()

    def live_token(*args):
        if get_hermes_home() == machine.home:  # the first of two profiles with this agent
            raise ConfigBackendUnavailable("no config now")
        return live(*args)

    monkeypatch.setattr(events_client, "_saved_token", saved_token)
    monkeypatch.setattr(events_client, "_live_token", live_token)
    service = Service(event(1))
    async with machine.receiving(service, monkeypatch):
        await async_wait_until(machine.taken, what="the event")
        unreadable.update((machine.home.name, "work"))
        await _several_ticks()
        assert service.open and len(service.hellos) == 1 and machine.runner._app_triggers_wanted, "that is no sign-out"


@pytest.mark.asyncio
async def test_what_names_no_profile_goes_to_one_that_is_signed_in_as_the_agent(machine, monkeypatch):
    machine.sign_in(flags=[])
    work = machine.profile("work")
    machine.sign_in(work)
    nameless = event(2)
    del nameless["trigger"]["profile"]
    notice = {**MESSAGES["deliver"]["items"][4], "chats": []}
    service = Service({**notice, "seq": 1}, nameless)
    async with machine.receiving(service, monkeypatch):
        await async_wait_until(lambda: len(machine.taken("work")) == 2, what="the notice and the event")
        machine.sign_in(machine.profile("other"))
        machine.sign_in(work, flags=[])
        await machine.logins_read()
        service.expired = [{"from": 3, "to": 4}]
        await service.add({**notice, "seq": 5, "id": "ntc_late"})
        await async_wait_until(lambda: machine.taken("other"), what="the notice and what was missed, after work signed out")
        assert len(service.hellos) == 1
    assert {type(item) for item in machine.taken("other")} == {AppNotice, AppMissed} and not machine.taken("default")


def test_waiting_events_and_chats_go_along_when_a_profile_is_renamed_and_go_when_it_is_deleted(machine, monkeypatch):
    monkeypatch.setattr("hermes_cli.profiles._live_default_multiplexer", lambda: False)
    chat = machine.inbox.chat_id_for("work", "agent:work:telegram:dm:42")
    machine.inbox.save("agent_1", INCARNATION, 2, [event(1, profile="work", chat=chat), event(2)])
    office = machine.profile("office")
    assert migrate_profile_identity("work", "office")
    [moved] = machine.waiting("office")
    assert (moved.trigger.profile, moved.session_key) == ("office", "agent:office:telegram:dm:42")
    assert machine.inbox.chat_id_for("office", "agent:office:telegram:dm:42") == chat and not machine.waiting("work")
    shutil.rmtree(office)
    assert purge_profile_identity("office")
    assert not machine.waiting("office") and [item.id for item in machine.waiting("default")] == ["dlv_2"]
    assert machine.inbox.chat_id_for("office", "agent:office:telegram:dm:42") != chat


@pytest.mark.asyncio
async def test_a_login_without_the_flag_asks_nothing_and_makes_no_file(machine, monkeypatch):
    machine.sign_in(flags=["hosted-artifacts"])
    service = Service(event(1))
    async with machine.receiving(service, monkeypatch):
        await _several_ticks()
        assert service.asks == [] and not (machine.home / "event_inbox.db").exists()
        machine.sign_in()
        await async_wait_until(machine.taken, what="the event after a sign-in with the flag")


@pytest.mark.asyncio
@pytest.mark.parametrize("where", ["while connected", "when it dials", "when it asks"])
async def test_a_revoked_agent_is_quiet_until_the_next_sign_in(machine, monkeypatch, where):
    machine.inbox.save("agent_1", INCARNATION, 1, [event(1, profile="elsewhere")])
    service, refusal = Service(event(2)), (403, {"error": "revoked"}, {})
    there_is_one = service.triggers
    if where == "while connected":
        service.close_after_hello = 4403
    elif where == "when it dials":
        service.dial_refusal = refusal
    else:
        service.triggers = refusal
    async with machine.receiving(service, monkeypatch):
        await async_wait_until(lambda: machine.runner.__dict__.get("_app_triggers_wanted") is False, what="the end")
        await _several_ticks()
        machine.inbox.ask_again()
        await _several_ticks()
        assert len(service.asks) == 1 and len(service.hellos) == (where == "while connected")
        assert machine.inbox._db.execute("SELECT count(*) FROM event_inbox").fetchone()[0] == 0

        service.close_after_hello, service.dial_refusal, service.triggers = None, None, there_is_one
        machine.sign_in(jti="new")
        await async_wait_until(machine.taken, what="the event after the sign-in")
    assert len(service.asks) == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("answer", ["another 403", "a redirect"])
async def test_another_refusal_deletes_nothing_and_takes_the_login_nowhere_else(machine, monkeypatch, answer):
    machine.inbox.save("agent_1", INCARNATION, 1, [event(1, profile="elsewhere")])
    service = Service(event(2))
    service.dial_refusal = (403, {"error": "forbidden"}, {})
    elsewhere = []

    def another_host(connection, request):
        elsewhere.append(request.headers.get("Authorization"))
        return service._respond(connection, 403, {"error": "revoked"}, {})

    async with websockets.serve(service.connected, "127.0.0.1", 0, process_request=another_host) as server:
        if answer == "a redirect":
            service.dial_refusal = (302, {}, {"Location": f"ws://127.0.0.1:{server.sockets[0].getsockname()[1]}/"})
        async with machine.receiving(service, monkeypatch):
            await _several_ticks()
            service.dial_refusal = None
            await async_wait_until(machine.taken, what="the event")
    assert elsewhere == []
    assert machine.inbox._db.execute("SELECT body FROM event_inbox WHERE id = 'dlv_1'").fetchone()[0]


@pytest.mark.asyncio
async def test_a_login_that_names_no_agent_is_not_tried_again_before_it_changes(machine, monkeypatch):
    machine.sign_in(machine.profile("work"), sub="work")  # two logins of one agent
    service = Service(event(1))
    service.dial_refusal = (403, {"error": "not_an_agent"}, {})
    async with machine.receiving(service, monkeypatch):
        await async_wait_until(lambda: machine.runner.__dict__.get("_app_triggers_wanted") is False, what="the end")
        await _several_ticks()
        assert len(service.asks) == 1
        service.dial_refusal = None
        machine.sign_in(jti="new")
        await async_wait_until(machine.taken, what="the event after the sign-in")


@pytest.mark.asyncio
async def test_an_event_counts_when_the_line_drops_between_saving_and_confirming(machine, monkeypatch):
    monkeypatch.setattr(events_client, "_TICK_SECONDS", 60)
    service, save = Service(event(1)), EventInbox.save

    def save_and_lose_the_line(*args):
        new = save(*args)
        asyncio.run_coroutine_threadsafe(service.drop(), loop).result(10)
        return new

    loop = asyncio.get_running_loop()
    monkeypatch.setattr(EventInbox, "save", save_and_lose_the_line)
    async with machine.receiving(service, monkeypatch):
        await async_wait_until(machine.taken, what="the event")
        assert machine.runner._last_inbound_at > 0
    assert service.acks == []


@pytest.mark.asyncio
async def test_an_event_goes_to_the_profile_of_its_trigger_and_to_no_other(machine, monkeypatch, caplog):
    machine.inbox._db.execute("INSERT INTO event_chat VALUES ('c_1', 'default', 'agent:main:cli:dm:1')")
    service = Service(event(1, profile="work", chat="c_1"), event(2))
    async with machine.receiving(service, monkeypatch):
        await async_wait_until(lambda: service.acks == [2] and machine.taken(), what="the event for default")
        await _several_ticks()
        assert [item.id for item in machine.taken()] == ["dlv_2"], "nobody gets what is for a missing profile"
        home = machine.profile("work")
        machine.sign_in(home, agent_id="agent_2", flags=[])
        await _several_ticks()
        assert not machine.taken("work"), "nor does another agent"
        machine.sign_in(home, flags=[])
        await async_wait_until(lambda: machine.taken("work"), what="the event for the new profile")
    [call] = [call for call in machine.calls if call.profile == "work"]
    assert (call.home, call.items[0].chat, call.items[0].session_key) == (home, "c_1", None)

    inbox = machine.inbox
    inbox.save("agent_1", INCARNATION, 3, [event(3, profile="gone")])
    inbox._db.execute("UPDATE event_inbox SET received_at = received_at - 7.9 * 86400")
    inbox.drop_old()
    assert machine.waiting("gone")
    inbox._db.execute("UPDATE event_inbox SET received_at = received_at - 0.2 * 86400")
    inbox.drop_old()
    assert not machine.waiting("gone") and "dropped 1 app items for profile gone" in caplog.text


@pytest.mark.asyncio
@pytest.mark.parametrize("meanwhile", ["signed out", "another agent"])
async def test_what_waits_is_only_for_the_agent_it_came_for(machine, monkeypatch, meanwhile):
    notice = {**MESSAGES["deliver"]["items"][4], "chats": []}
    machine.inbox.save("agent_1", INCARNATION, 3, [event(1), notice], [{"from": 3, "to": 3}])
    if meanwhile == "signed out":
        (machine.home / "auth.json").write_text('{"version": 1, "providers": {}}')
    else:
        machine.sign_in(agent_id="agent_2", flags=[])
    async with machine.receiving(Service(), monkeypatch):
        await _several_ticks()
        assert not machine.calls
        machine.sign_in(flags=[])
        await async_wait_until(lambda: len(machine.taken()) == 3, what="all three, for the same agent again")


@pytest.mark.asyncio
@pytest.mark.parametrize("wrong", ["silent", "a broken number", "replaced"])
async def test_a_connection_that_goes_wrong_is_made_again(machine, monkeypatch, wrong):
    monkeypatch.setattr(events_client, "_READY_SECONDS", 0.05)
    monkeypatch.setattr(events_client, "_REPLACED_WAIT_SECONDS", 1.0)

    async def goes_wrong(socket):
        if wrong == "a broken number":
            await socket.send(json.dumps({**MESSAGES["ready"], "savedThrough": 0, "lastSeq": 1}))
            await socket.send(json.dumps({"type": "event.deliver", "from": 1, "to": "1", "items": [event(1)], "expired": []}))
        elif wrong == "replaced":
            await socket.close(4409)

    service, started = Service(event(1)), time.monotonic()
    service.goes_wrong = goes_wrong
    async with machine.receiving(service, monkeypatch):
        await async_wait_until(machine.taken, what="the event")
    assert len(service.hellos) == 2 and service.acks == [1]
    assert wrong != "replaced" or time.monotonic() - started >= 1, "two machines that replace each other do not race"


def test_a_backlog_that_never_ends_holds_events_back_for_a_limited_time(machine):
    machine.inbox.ready("agent_1", INCARNATION, 0, 9)
    machine.inbox.save("agent_1", INCARNATION, 1, [event(1)])
    machine.inbox._db.execute("UPDATE event_cursor SET ready_at = ready_at - 25")
    assert not machine.waiting("default")
    machine.inbox._db.execute("UPDATE event_cursor SET ready_at = ready_at - 10")
    assert machine.waiting("default")


def test_every_gap_counts_once_when_a_delivery_is_split_differently_the_second_time(machine):
    first, second = {"from": 3, "to": 5}, {"from": 8, "to": 9}
    machine.inbox.save("agent_1", INCARNATION, 5, [], [first])
    machine.inbox.save("agent_1", INCARNATION, 9, [], [first, second])
    assert [item.count for item in machine.waiting("default")] == [3, 2]


@pytest.mark.asyncio
async def test_events_of_an_app_that_a_profile_turned_off_are_confirmed_and_not_handed_over(machine, monkeypatch):
    work = machine.profile("work")
    monkeypatch.setattr(events_client, "_NOT_NOW_SECONDS", 0.05)
    offers = []

    async def not_now(_runner, waiting):
        offers.append((waiting.profile, [item.app for item in waiting.items]))
        return False

    service = Service(event(1, profile="work", app="gmail"), event(2, profile="work"), event(3, app="gmail"))
    async with machine.receiving(service, monkeypatch, take=not_now):
        await async_wait_until(lambda: ("work", ["gmail", "github"]) in offers, what="the first offer")
        (work / "config.yaml").write_text("tools: {connectors: {disabled_connectors: [gmail]}}\n")
        await async_wait_until(lambda: ("work", ["github"]) in offers, what="an offer without the app")
    assert ("default", ["gmail"]) in offers and service.acks == [3]
    assert machine.inbox._db.execute("SELECT id, body FROM event_inbox WHERE body IS NULL").fetchone()[0] == "dlv_1"
    (work / "config.yaml").write_text("{}\n")
    await service.add(event(4, profile="work", app="gmail"))
    async with machine.receiving(service, monkeypatch):
        await async_wait_until(lambda: len(machine.taken("work")) == 2, what="the events after it is on again")
        (work / "config.yaml").write_text("tools: {connectors: {enabled: false}}\n")
        await service.add(event(5, profile="work"))
        await async_wait_until(lambda: machine.inbox._db.execute(
            "SELECT 1 FROM event_inbox WHERE id = 'dlv_5' AND body IS NULL").fetchone(), what="the event with all apps off")
    assert [item.id for item in machine.taken("work")] == ["dlv_2", "dlv_4"]


@pytest.mark.asyncio
@pytest.mark.parametrize("comes_back_as", [INCARNATION, "9c1f6c1e-3f55-4f0a-8a53-1d1b0f3f7a22"],
                         ids=["the same service", "one whose database was replaced"])
async def test_a_service_restart_in_the_middle_of_a_burst_hands_every_event_over_once(machine, monkeypatch, comes_back_as):
    service = Service(*(event(n) for n in range(1, 9)), per_frame=2)
    service.restart_after, service.comes_back_as = 2, comes_back_as
    async with machine.receiving(service, monkeypatch):
        await async_wait_until(lambda: service.acked == 8 and len(machine.taken()) == 8, what="all of them")
        await _several_ticks()
    assert len(service.hellos) == 2 and len(service.sent) > 8, "some were sent again"
    assert [item.id for item in machine.taken()] == [f"dlv_{n}" for n in range(1, 9)]


@pytest.mark.asyncio
async def test_another_gateway_may_connect_only_after_this_connection_is_closed(machine, monkeypatch):
    happened, closing, may_close = [], asyncio.Event(), asyncio.Event()

    async def slow_to_close(_self):
        try:
            await asyncio.Event().wait()
        finally:
            closing.set()
            await may_close.wait()
            happened.append("closed")

    monkeypatch.setattr(events_client.EventsLink, "run", slow_to_close)
    monkeypatch.setattr("gateway.status_scoped_locks.release_scoped_lock", lambda *_lock: happened.append("lock free"))
    monkeypatch.setattr(events_client, "has_triggers", lambda _token: True)
    links = events_client._Links(machine.runner, lambda _new: None)
    await links.keep()
    machine.sign_in(flags=[])
    links._logins_at = 0.0
    stopping = asyncio.create_task(links.keep())
    await asyncio.wait_for(closing.wait(), 10)
    await asyncio.wait({stopping}, timeout=0.2)
    may_close.set()
    await asyncio.wait_for(stopping, 10)
    assert happened == ["closed", "lock free"]


@pytest.mark.asyncio
async def test_a_profile_that_signs_out_does_not_stop_the_events_of_another_with_the_same_agent(machine, monkeypatch):
    work = machine.profile("work")
    machine.sign_in(work, sub="work")
    service = Service(event(1))
    async with machine.receiving(service, monkeypatch):
        await async_wait_until(machine.taken, what="the first event")
        machine.sign_in(flags=[])
        await _several_ticks()
        await service.add(event(2))
        await async_wait_until(lambda: len(machine.taken()) == 2, what="the next event")
        assert len(service.hellos) == 1
        machine.sign_in(work, flags=[])
        await async_wait_until(lambda: not service.open, what="the close after the last sign-out")


@pytest.mark.asyncio
async def test_a_refused_login_is_not_used_again_while_another_profile_has_one(machine, monkeypatch):
    machine.sign_in(machine.profile("work"), sub="work")
    service = Service(event(1))
    service.refused_logins.add(f"Bearer {json.loads((machine.home / 'auth.json').read_text())['providers']['nous']['access_token']}")
    async with machine.receiving(service, monkeypatch):
        await async_wait_until(machine.taken, what="the event")
        await _several_ticks()
    assert [profile for _at, _login, profile in service.asks] == ["default", "work"]


# The real client in a process of its own, which dies at the moment named by argv.
_DYING_CLIENT = """
import asyncio, os, signal, sys, threading
from types import SimpleNamespace
from gateway.events_client import app_events_watcher
from tools.connectors.event_inbox import EventInbox

moment, save, taken = sys.argv[1], EventInbox.save, EventInbox.taken
def die(*_args):
    os.kill(os.getpid(), signal.SIGKILL)
    threading.Event().wait()  # macOS lets a thread run on for a moment after the signal
def dying(*args):
    save(*args)
    die()
if moment == "before the save":
    EventInbox.save = die
elif moment == "after the save":
    EventInbox.save = dying
else:
    EventInbox.taken = die
async def take(_runner, waiting):
    print(*(item.id for item in waiting.items), flush=True)
    return True
runner = SimpleNamespace(_running=True, config=SimpleNamespace(multiplex_profiles=False),
                         _scale_to_zero_note_real_inbound=lambda: None)
asyncio.run(app_events_watcher(runner, take=take))
"""


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("moment, acked, handed_over", [
    ("before the save", [], ""), ("after the save", [], ""), ("after the function returned", [2], "dlv_1 dlv_2")])
@pytest.mark.asyncio
async def test_a_client_that_is_killed_loses_nothing(machine, monkeypatch, moment, acked, handed_over):
    service = Service(event(1), event(2, data_use=["no_training"]))
    async with websockets.serve(service.connected, "127.0.0.1", 0, process_request=service.answer) as server:
        dead = await asyncio.to_thread(
            subprocess.run, [sys.executable, "-c", _DYING_CLIENT, moment], cwd=Path.cwd(), timeout=60, capture_output=True,
            text=True, env={**os.environ, "PYTHONPATH": os.getcwd(),
                            "EVENTS_GATEWAY_URL": f"http://127.0.0.1:{server.sockets[0].getsockname()[1]}"})
    assert (dead.returncode, dead.stdout.strip()) == (-signal.SIGKILL, handed_over), dead.stderr
    assert service.acks == acked
    async with machine.receiving(service, monkeypatch):
        await async_wait_until(lambda: len(machine.taken()) == 2, what="both events")
        await _several_ticks()
    assert [(item.id, item.data_use) for item in machine.taken()] == [("dlv_1", ()), ("dlv_2", ("no_training",))]
