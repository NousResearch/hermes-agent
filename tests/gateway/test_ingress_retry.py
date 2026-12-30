"""A passing fault while a Buzz message is received is tried again, a bounded number of times.

Real GatewayRunner.start()/stop(), SessionAuthority and Buzz connect()/poll/cursor file; stand-ins are the
relay (buzz CLI), a slow second platform that keeps the startup gate closed, and the model turn. The fault
is injected where the message is admitted, where the reader hands it over, or where startup replays it.
Runs in both busy text modes: ``queue`` may merge quick messages from one sender into one turn.
"""
import asyncio
import dataclasses
import json

import pytest

from gateway import ingress_retry
from gateway.config import GatewayConfig, Platform, PlatformConfig
from gateway.platform_registry import platform_registry
from gateway.platforms.base import SendResult
from gateway.platforms.event import MessageEvent
from gateway.run import GatewayRunner
from gateway.session_authority import initialize_session_authority
from gateway.session_results import execution_result
from hermes_constants import get_hermes_home
from persistence.core.errors import AuthorityRefusal
from tests.gateway.test_buzz_adapter import BuzzAdapter, CHANNEL, OTHER_PUBKEY, SELF_PUBKEY
from tests.gateway.test_startup_restart_race import StartupRaceAdapter
from tests.waiting import async_wait_until

TRIES, REPLAY_TRIES = 4, 3


@pytest.fixture(autouse=True)
def short_delays(monkeypatch):
    monkeypatch.setattr(ingress_retry, "RETRY_DELAYS", (0.01,) * (TRIES - 1))
    monkeypatch.setattr(ingress_retry, "REPLAY_DELAYS", (0.01,) * (REPLAY_TRIES - 1))


@pytest.fixture(autouse=True, params=["interrupt", "queue"])
def busy_text_mode(request, monkeypatch):
    monkeypatch.setenv("HERMES_GATEWAY_BUSY_TEXT_MODE", request.param)


class Relay:
    """Durable relay: every event stays fetchable; honours --since like the real one."""

    def __init__(self):
        self.events, self.reads = [], 0

    def post(self, event_id, created_at, text=None, author=OTHER_PUBKEY):
        self.events.append({"id": event_id, "pubkey": author, "content": text or f"@Chip {event_id}",
                            "created_at": created_at,
                            "kind": 9, "tags": [["h", CHANNEL], ["p", SELF_PUBKEY]]})

    async def cli(self, args, *, input_text=None):
        cmd = tuple(args[:2])
        if cmd == ("users", "get"):
            return 0, json.dumps([{"pubkey": SELF_PUBKEY, "display_name": "Chip"}]), ""
        if cmd == ("channels", "list"):
            return 0, json.dumps([{"channel_id": CHANNEL, "name": "ops"}]), ""
        if cmd == ("messages", "get"):
            self.reads += 1
            since = int(args[args.index("--since") + 1]) if "--since" in args else 0
            return 0, json.dumps([e for e in self.events if e["created_at"] >= since]), ""
        return 0, "[]", ""


async def boot(monkeypatch, relay, executed, gate: asyncio.Event):
    monkeypatch.setenv("BUZZ_PRIVATE_KEY", "nsec1test")
    monkeypatch.setenv("HERMES_GATEWAY_PLATFORM_CONNECT_TIMEOUT", "300")  # the slow platform holds the gate, not a clock
    monkeypatch.setenv("BUZZ_ALLOW_ALL_USERS", "true")
    monkeypatch.setenv("GATEWAY_ALLOW_ALL_USERS", "true")
    buzz_cfg = PlatformConfig(enabled=True, extra={
        "relay_url": "https://test.relay", "transport": "poll", "channels": [CHANNEL], "cli_path": "/usr/bin/true"})
    slow_cfg = PlatformConfig(enabled=True, token="x")
    runner = GatewayRunner(GatewayConfig(platforms={Platform("buzz"): buzz_cfg, Platform.SLACK: slow_cfg}))
    buzz = BuzzAdapter(buzz_cfg)
    buzz.poll_interval = 0.05
    buzz._run_cli = relay.cli

    async def send(*a, **k):
        return SendResult(success=True, message_id="sent")
    buzz.send = send
    slow = StartupRaceAdapter(Platform.SLACK, wait_for_disconnect=gate)
    monkeypatch.setattr(runner, "_create_adapter", lambda p, c: buzz if p == Platform("buzz") else slow)
    # A platform whose packages are missing installs in the background and holds no gate.
    monkeypatch.setattr(platform_registry, "needs_install", lambda _name: False, raising=False)

    async def turn(event, source, quick_key, run_generation):
        executed.extend(line.removeprefix("@Chip ") for line in event.text.splitlines())
        execution_result.get()["result"] = {"final_response": "ok", "messages": []}
        return "ok"
    monkeypatch.setattr(runner, "_handle_message_with_agent", turn)
    # Group Chat hosting needs the control server start_gateway() builds; unrelated to this path.
    import gateway.session_hosted_service as hosted

    async def no_hosted(_runner):
        return None
    monkeypatch.setattr(hosted, "ensure_hosted_service", no_hosted)
    await initialize_session_authority(runner, profile_id="default", instance_id=f"boot-{id(runner)}")
    return runner, asyncio.create_task(runner.start())


def saved_seen():
    path = get_hermes_home() / "buzz" / "channel-cursors.json"
    return json.loads(path.read_text())["channels"][CHANNEL]["seen"] if path.exists() else []


async def reads_go_on(relay):
    """Two more reads: the reader finished the batch before, with any cursor write it was going to make."""
    target = relay.reads + 2
    await async_wait_until(lambda: relay.reads >= target, timeout=30, what="two more relay reads")


async def gated_boot(monkeypatch, text=None):
    """Boot once, then receive ``hop`` while the gate is still closed."""
    relay, executed, gate = Relay(), [], asyncio.Event()
    relay.post("old", 1000)  # history: the first-ever boot seeds it as seen
    runner, start = await boot(monkeypatch, relay, executed, gate)
    await async_wait_until(lambda: "old" in saved_seen(), timeout=30, what="first seed")
    relay.post("hop", 1010, text)
    await async_wait_until(lambda: [e.message_id for e in runner._startup_restore_queue] == ["hop"],
                           timeout=30, what="hop parked by the gate")
    await reads_go_on(relay)
    return relay, executed, gate, runner, start


async def finish(relay, executed, gate, runner, start):
    """Open the gate; a later message proves intake is alive and the cursor moves past both."""
    gate.set()
    await asyncio.wait_for(start, 60)
    relay.post("later", 1020)
    await async_wait_until(lambda: "later" in executed, timeout=30, what="later message to run")
    await async_wait_until(lambda: {"hop", "later"} <= set(saved_seen()), timeout=30, what="cursor to move on")
    await runner.stop()
    await asyncio.to_thread(runner.session_store.close_all_db_handles)
    return executed


def tries(gated):
    return REPLAY_TRIES if gated else TRIES


class Faulty:
    """Raises for the named message ``times`` times, before or after doing the real work."""

    def __init__(self, real, times, *, named="hop", error=OSError, after=False):
        self.real, self.times, self.named, self.error, self.after, self.calls = real, times, named, error, after, 0

    def _hit(self, args, kwargs):
        ids = [getattr(a, "message_id", None) for a in args] + [kwargs.get("request_id")]
        if self.named not in ids:
            return False
        self.calls += 1
        return self.calls <= self.times

    def write(self, *args, **kwargs):  # the admission's off-loop store write
        hit = self._hit(args, kwargs)
        if hit and not self.after:
            raise self.error("injected")
        row = self.real(*args, **kwargs)
        if hit:
            raise self.error("injected")
        return row

    async def handle(self, *args, **kwargs):
        if self._hit(args, kwargs):
            raise self.error("injected")
        return await self.real(*args, **kwargs)


async def running(monkeypatch):
    relay, executed, gate = Relay(), [], asyncio.Event()
    relay.post("old", 1000)
    gate.set()
    runner, start = await boot(monkeypatch, relay, executed, gate)
    await asyncio.wait_for(start, 60)
    await async_wait_until(lambda: "old" in saved_seen(), timeout=30, what="first seed")
    await async_wait_until(lambda: not runner._startup_restore_in_progress, timeout=30, what="the startup gate to open")
    return relay, executed, gate, runner, start


def buzz_of(runner):
    return runner._create_adapter(Platform("buzz"), None)  # ``boot`` pins it; not listed yet while gated


def fault_at(monkeypatch, runner, where, times, **kw):
    owner, name, kind = {"admission": (runner.session_authority, "_admit_native_write", "write"),
                         "dispatch": (buzz_of(runner), "handle_message", "handle")}[where]
    fault = Faulty(getattr(owner, name), times, **kw)
    monkeypatch.setattr(owner, name, getattr(fault, kind))
    return fault


@pytest.mark.asyncio
@pytest.mark.parametrize("where", ["admission", "dispatch"])
async def test_message_hit_by_a_passing_fault_still_runs_once(monkeypatch, where):
    state = await running(monkeypatch)
    relay, _executed, _gate, runner, _start = state
    fault = fault_at(monkeypatch, runner, where, TRIES - 1)
    relay.post("hop", 1010)
    await async_wait_until(lambda: fault.calls >= TRIES, timeout=30, what="the last try")
    assert await finish(*state) == ["hop", "later"]


@pytest.mark.asyncio
@pytest.mark.parametrize("where", ["admission", "dispatch"])
async def test_startup_replay_hit_by_a_passing_fault_still_runs_once(monkeypatch, where):
    state = await gated_boot(monkeypatch)
    fault = fault_at(monkeypatch, state[3], where, REPLAY_TRIES - 1)
    assert await finish(*state) == ["hop", "later"]
    assert fault.calls == REPLAY_TRIES


@pytest.mark.asyncio
@pytest.mark.parametrize("where", ["admission", "dispatch"])
@pytest.mark.parametrize("gated", [True, False], ids=["startup", "running"])
async def test_message_that_always_fails_is_given_up_and_holds_nothing_back(monkeypatch, where, gated):
    state = await (gated_boot if gated else running)(monkeypatch)
    relay, executed, gate, runner, _start = state
    fault = fault_at(monkeypatch, runner, where, 10**6)
    if not gated:
        relay.post("hop", 1010)
        await async_wait_until(lambda: fault.calls >= TRIES, timeout=30, what="the last try")
    assert await finish(*state) == ["later"]  # and the cursor passed both
    assert fault.calls == tries(gated)
    runner, start = await boot(monkeypatch, relay, executed, gate)
    await asyncio.wait_for(start, 60)
    relay.post("after", 1030)
    await async_wait_until(lambda: "after" in executed, timeout=30, what="a message after the restart")
    assert executed == ["later", "after"], "a later boot replayed a message that was given up"
    await runner.stop()
    await asyncio.to_thread(runner.session_store.close_all_db_handles)


@pytest.mark.asyncio
async def test_fault_after_the_row_committed_does_not_run_it_twice(monkeypatch):
    state = await running(monkeypatch)
    relay, _executed, _gate, runner, _start = state
    fault = fault_at(monkeypatch, runner, "admission", 1, after=True)
    relay.post("hop", 1010)
    await async_wait_until(lambda: fault.calls >= 2, timeout=30, what="the second try")
    assert await finish(*state) == ["hop", "later"]


@pytest.mark.asyncio
async def test_refusal_is_not_tried_again(monkeypatch):
    state = await running(monkeypatch)
    relay, _executed, _gate, runner, _start = state
    fault = fault_at(monkeypatch, runner, "admission", 10**6, error=lambda _m: AuthorityRefusal("queue_full"))
    relay.post("hop", 1010)
    await async_wait_until(lambda: fault.calls, timeout=30, what="the refusal")
    assert await finish(*state) == ["later"]
    assert fault.calls == 1


@pytest.mark.asyncio
async def test_decision_raised_through_a_try_is_not_tried_again():
    from gateway.ingress_retry import NotAFault, RetryBudget, retry_ingress
    tries = []

    async def attempt():
        tries.append(1)
        raise NotAFault

    with pytest.raises(NotAFault):
        await retry_ingress(attempt, "Admission", RetryBudget())
    assert tries == [1]


@pytest.mark.asyncio
async def test_stop_during_the_wait_still_fences_the_message(monkeypatch):
    """The retry stays inside the route's turn, so a /stop that lands between two tries cancels it."""
    state = await running(monkeypatch)
    relay, _executed, _gate, runner, _start = state
    authority, fenced = runner.session_authority, []
    real = authority._admit_native_write

    def write(*args, **kwargs):
        if kwargs.get("request_id") == "hop" and not fenced:
            fenced.append(True)
            for route in list(authority._route_turns):
                authority.fence_route(route)
            raise OSError("injected")
        return real(*args, **kwargs)
    monkeypatch.setattr(authority, "_admit_native_write", write)
    relay.post("hop", 1010)
    await async_wait_until(lambda: fenced, timeout=30, what="the stop")
    assert await finish(*state) == ["later"]


@pytest.mark.asyncio
@pytest.mark.parametrize("how", ["stop", "crash"])
async def test_restart_between_two_tries_fetches_the_message_again(monkeypatch, how):
    """The saved cursor stays behind a message still being tried, so the next boot runs it, once."""
    monkeypatch.setattr(ingress_retry, "RETRY_DELAYS", (60.0,))
    relay, executed, gate, runner, _start = await running(monkeypatch)
    fault = fault_at(monkeypatch, runner, "admission", 1)
    relay.post("hop", 1010)
    await async_wait_until(lambda: fault.calls, timeout=30, what="the first failure")
    await reads_go_on(relay)
    assert "hop" not in saved_seen()
    cursor = get_hermes_home() / "buzz" / "channel-cursors.json"
    crashed = cursor.read_bytes()
    await runner.stop()
    await asyncio.to_thread(runner.session_store.close_all_db_handles)
    if how == "crash":
        cursor.write_bytes(crashed)  # what a killed process leaves
    state = await boot(monkeypatch, relay, executed, gate)
    assert await finish(relay, executed, gate, *state) == ["hop", "later"]


@pytest.mark.asyncio
async def test_try_refused_by_a_drain_is_answered(monkeypatch):
    """A try that wakes in a drain, before its task is cancelled, is refused like any input arriving then:
    the sender is told, so the cursor moves on and the next boot does not run what was refused."""
    monkeypatch.setattr(ingress_retry, "RETRY_DELAYS", (1.0,))
    relay, executed, gate, runner, _start = await running(monkeypatch)
    told = []

    async def send(chat_id, content, reply_to=None, **_kwargs):
        told.append(reply_to)
        return SendResult(success=True, message_id="sent")
    monkeypatch.setattr(buzz_of(runner), "send", send)
    fault = fault_at(monkeypatch, runner, "admission", 1)
    relay.post("hop", 1010)
    await async_wait_until(lambda: fault.calls, timeout=30, what="the first failure")
    runner._draining = True
    await async_wait_until(lambda: "hop" in saved_seen(), timeout=30, what="the refusal to free the cursor")
    assert told == ["hop"]
    await runner.stop()
    await asyncio.to_thread(runner.session_store.close_all_db_handles)
    state = await boot(monkeypatch, relay, executed, gate)
    assert await finish(relay, executed, gate, *state) == ["later"]


@pytest.mark.asyncio
async def test_stop_command_between_two_tries_does_not_wait_for_them(monkeypatch):
    """The held cursor never holds a command: /stop lands at once, drops the message and frees the cursor."""
    monkeypatch.setattr(ingress_retry, "RETRY_DELAYS", (60.0,))
    state = await running(monkeypatch)
    relay, _executed, _gate, runner, _start = state
    fault = fault_at(monkeypatch, runner, "admission", 1)
    relay.post("hop", 1010)
    await async_wait_until(lambda: fault.calls, timeout=30, what="the first failure")
    relay.post("halt", 1011, "@Chip /stop")
    await async_wait_until(lambda: {"hop", "halt"} <= set(saved_seen()), timeout=30, what="the stop to land")
    assert await finish(*state) == ["later"]


@pytest.mark.asyncio
async def test_replay_and_its_admission_share_one_budget(monkeypatch):
    """One fault at the hand-over leaves the admission inside it one try less, not a budget of its own."""
    state = await gated_boot(monkeypatch)
    runner = state[3]
    handed = fault_at(monkeypatch, runner, "dispatch", 1)
    written = fault_at(monkeypatch, runner, "admission", 10**6)
    assert await finish(*state) == ["later"]
    assert (handed.calls, written.calls) == (2, REPLAY_TRIES - 1)


@pytest.mark.asyncio
@pytest.mark.parametrize("where", ["admission", "dispatch"])
async def test_replays_that_always_fail_share_one_window(monkeypatch, where):
    """However many parked messages keep failing, the gate opens within the window."""
    relay, executed, gate, runner, start = await gated_boot(monkeypatch)
    monkeypatch.setattr(ingress_retry, "REPLAY_DELAYS", (0.5, 2.0))
    parked = ["hop", *(f"bad{i}" for i in range(4))]
    for at, name in enumerate(parked[1:], 1011):
        relay.post(name, at, author=f"{at:064x}")  # separate senders: queue mode merges one sender's messages
    await async_wait_until(lambda: len(runner._startup_restore_queue) == len(parked), timeout=30, what="all parked")
    for name in parked:
        fault_at(monkeypatch, runner, where, 10**6, named=name)
    drained, real = [], runner._drain_startup_restore_queue

    async def drain():
        loop = asyncio.get_running_loop()
        began = loop.time()
        try:
            return await real()
        finally:
            drained.append(loop.time() - began)
    monkeypatch.setattr(runner, "_drain_startup_restore_queue", drain)
    assert await finish(relay, executed, gate, runner, start) == ["later"]
    assert drained[0] < 5, "failing replays held the gate one after the other"
    assert set(parked) <= set(saved_seen())


def test_rewritten_copy_of_a_replay_shares_its_budget():
    """A ``pre_gateway_dispatch`` plugin that rewrites the text replaces the event."""
    event = MessageEvent(text="hop", source=None)
    event._startup_retry = budget = ingress_retry.RetryBudget(())
    assert dataclasses.replace(event, text="rewritten")._startup_retry is budget


@pytest.mark.asyncio
async def test_message_given_up_does_not_hold_back_its_own_batch(monkeypatch):
    """The relay serves the pair once, in one read: the healthy one must run from that read."""
    state = await running(monkeypatch)
    relay, _executed, _gate, runner, _start = state
    fault = fault_at(monkeypatch, runner, "dispatch", 10**6)

    async def once(args, **kwargs):
        answer = await relay.cli(args, **kwargs)
        if tuple(args[:2]) == ("messages", "get"):
            relay.events.clear()
        return answer
    monkeypatch.setattr(buzz_of(runner), "_run_cli", once)
    relay.post("hop", 1010)
    relay.post("mate", 1011)
    await async_wait_until(lambda: {"hop", "mate"} <= set(saved_seen()), timeout=30, what="the cursor to pass both")
    assert await finish(*state) == ["mate", "later"]
    assert fault.calls == TRIES


async def busy_chat(monkeypatch, delay):
    """A chat whose turn is running, and a follow-up whose first admission try failed."""
    monkeypatch.setattr(ingress_retry, "RETRY_DELAYS", (delay,))
    state = await running(monkeypatch)
    relay, _executed, _gate, runner, _start = state
    release, turn = asyncio.Event(), runner._handle_message_with_agent

    async def slow(event, *args, **kwargs):
        if "busy" in event.text:
            await asyncio.wait_for(release.wait(), 60)
        return await turn(event, *args, **kwargs)
    monkeypatch.setattr(runner, "_handle_message_with_agent", slow)
    relay.post("busy", 1005)
    await async_wait_until(lambda: "busy" in saved_seen(), timeout=30, what="the running turn")
    fault = fault_at(monkeypatch, runner, "admission", 1)
    relay.post("hop", 1010)
    await async_wait_until(lambda: fault.calls, timeout=30, what="the first failure")
    return state, fault, release


@pytest.mark.asyncio
async def test_stop_of_a_busy_chat_lands_between_two_tries(monkeypatch):
    """It does not wait out the delay, and the follow-up sent before it never runs."""
    state, fault, release = await busy_chat(monkeypatch, 3.0)
    relay, _executed, _gate, runner, _start = state
    landed, stop = [], runner._hm_stop_owner_turn

    async def spy(*args, **kwargs):
        landed.append(fault.calls)
        return await stop(*args, **kwargs)
    monkeypatch.setattr(runner, "_hm_stop_owner_turn", spy)
    relay.post("halt", 1011, "@Chip /stop")
    await async_wait_until(lambda: landed, timeout=30, what="the stop to land")
    assert landed == [1]  # before the second try
    await async_wait_until(lambda: {"hop", "halt"} <= set(saved_seen()), timeout=30, what="the cursor to pass both")
    release.set()
    assert "hop" not in await finish(*state)


@pytest.mark.asyncio
async def test_refused_stop_between_two_tries_keeps_the_follow_up(monkeypatch):
    state, fault, release = await busy_chat(monkeypatch, 3.0)
    relay, executed, _gate, runner, _start = state
    asked = []

    async def denied(_source, name, _args):
        asked.append((name, fault.calls))
        return "not allowed"
    monkeypatch.setattr(runner, "_slash_access_reply", denied)
    relay.post("halt", 1011, "@Chip /stop")
    await async_wait_until(lambda: asked, timeout=30, what="the refused stop")
    assert asked == [("stop", 1)]  # judged between the two tries
    await async_wait_until(lambda: fault.calls == 2, timeout=30, what="the second try")
    release.set()
    await async_wait_until(lambda: "hop" in executed, timeout=30, what="the kept follow-up")
    assert (await finish(*state)).count("hop") == 1


@pytest.mark.asyncio
async def test_other_commands_still_wait_for_the_follow_up(monkeypatch):
    """Only a command that fences the chat may pass: /restart must not close admission on this input."""
    state, fault, release = await busy_chat(monkeypatch, 2.0)
    relay, _executed, _gate, runner, _start = state
    seen, status = [], runner._handle_status_command

    async def spy(event):
        seen.append(fault.calls)
        return await status(event)
    monkeypatch.setattr(runner, "_handle_status_command", spy)
    relay.post("ask", 1011, "@Chip /status")
    await async_wait_until(lambda: seen, timeout=30, what="the status command")
    assert seen == [2]
    release.set()
    assert "hop" in await finish(*state)


@pytest.mark.asyncio
@pytest.mark.parametrize("allowed", [True, False])
async def test_stop_passes_a_follow_up_in_line_behind_the_retry(monkeypatch, allowed):
    """A second follow-up waits in the chat's line, not in the reader: a /stop drops both, a refused one neither."""
    state, fault, release = await busy_chat(monkeypatch, 4.0)
    relay, executed, _gate, runner, _start = state
    judged = []

    async def access(_source, name, _args):
        judged.append(fault.calls)
        return None if allowed else "not allowed"
    monkeypatch.setattr(runner, "_slash_access_reply", access)
    relay.post("mate", 1011)
    await async_wait_until(lambda: len(buzz_of(runner).__dict__.get("_uncommitted_inputs", ())) == 2, timeout=30,
                           what="the second follow-up, a group of its own, to get in line")
    relay.post("halt", 1012, "@Chip /stop")
    await async_wait_until(lambda: judged, timeout=30, what="the stop")
    assert judged == [1]
    assert not {"hop", "mate"} & set(saved_seen())  # the cursor stays behind both
    await async_wait_until(lambda: {"hop", "mate", "halt"} <= set(saved_seen()), timeout=30, what="the cursor")
    release.set()
    if not allowed:
        await async_wait_until(lambda: "mate" in executed, timeout=30, what="the kept follow-ups")
    ran = [text for text in await finish(*state) if text in ("hop", "mate")]
    assert ran == ([] if allowed else ["hop", "mate"])
