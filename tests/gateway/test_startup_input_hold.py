"""A Buzz message received while the startup-restore gate is closed survives a restart.

The gate parks it in memory. The saved receive cursor must stay behind it until it is durably
admitted, or the next boot never fetches it again. Real GatewayRunner.start()/stop(), SessionAuthority
and Buzz connect()/poll/cursor file; stand-ins are the relay (buzz CLI), a slow second platform that
keeps the gate closed, and the model turn. Runs in both busy text modes: ``queue`` may merge quick
messages from one sender into one turn, so turns are compared by text, line by line.
"""
import asyncio
import json

import pytest

from gateway.config import GatewayConfig, Platform, PlatformConfig
from gateway.platforms.base import SendResult
from gateway.run import GatewayRunner
from gateway.session_authority import initialize_session_authority
from gateway.session_results import execution_result
from hermes_constants import get_hermes_home
from tests.gateway.test_buzz_adapter import BuzzAdapter, CHANNEL, OTHER_PUBKEY, SELF_PUBKEY
from tests.gateway.test_startup_restart_race import StartupRaceAdapter
from tests.waiting import async_wait_until


STRANGER_PUBKEY = "e" * 64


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


async def graceful_restart(runner, start):
    runner.request_restart(detached=False, via_service=True)
    await asyncio.wait_for(runner.wait_for_shutdown(), 60)
    await asyncio.wait_for(start, 60)
    await asyncio.to_thread(runner.session_store.close_all_db_handles)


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


@pytest.mark.asyncio
async def test_parked_message_runs_once_and_the_cursor_then_passes_it(monkeypatch):
    state = await gated_boot(monkeypatch)
    assert "hop" not in saved_seen()
    assert await finish(*state) == ["hop", "later"]


@pytest.mark.asyncio
@pytest.mark.parametrize("graceful", [True, False], ids=["graceful-restart", "killed"])
async def test_parked_message_runs_once_after_a_restart(monkeypatch, graceful):
    relay, executed, _gate, runner, start = await gated_boot(monkeypatch)
    path = get_hermes_home() / "buzz" / "channel-cursors.json"
    at_kill = path.read_bytes()
    await graceful_restart(runner, start)
    if graceful:
        assert "hop" not in saved_seen(), "the shutdown saved the cursor past a message it dropped"
    else:
        path.write_bytes(at_kill)  # a kill saves nothing on its way out
    gate = asyncio.Event()
    runner, start = await boot(monkeypatch, relay, executed, gate)
    assert await finish(relay, executed, gate, runner, start) == ["hop", "later"]


def live_watchers(runner):
    return [t for t in runner._background_tasks
            if not t.done() and getattr(t, "_hermes_supervised_watcher", False)]


@pytest.mark.asyncio
async def test_restart_during_the_restore_starts_no_watchers_and_reports_no_readiness(monkeypatch):
    """The restore returns into a stopped gateway: start() must end there, not finish the boot."""
    import hermes_cli.observability.shared_metrics_startup as metrics
    spawned, ready = [], []
    spawn = GatewayRunner._start_spawn_background_watchers

    def spy_spawn(self):
        spawned.append(self)
        spawn(self)
    monkeypatch.setattr(GatewayRunner, "_start_spawn_background_watchers", spy_spawn)
    monkeypatch.setattr(metrics, "record_process_ready", lambda surface, **_k: ready.append(surface))
    relay, executed, _gate, runner, start = await gated_boot(monkeypatch)
    await graceful_restart(runner, start)  # start() has returned: anything it spawned is live now
    assert runner._shutdown_event.is_set()
    assert (spawned, ready, live_watchers(runner)) == ([], [], [])

    gate = asyncio.Event()  # normal boot still finishes: watchers start and readiness is reported
    runner, start = await boot(monkeypatch, relay, executed, gate)
    gate.set()
    await asyncio.wait_for(start, 60)
    assert spawned == [runner] and ready == ["gateway_boot"]
    assert live_watchers(runner)
    await runner.stop()
    await asyncio.to_thread(runner.session_store.close_all_db_handles)


@pytest.mark.asyncio
async def test_second_message_for_the_same_chat_in_one_batch_survives_too(monkeypatch):
    """It finds the first one's session busy, so it takes the other path through ``handle_message``."""
    relay, executed, gate = Relay(), [], asyncio.Event()
    relay.post("old", 1000)
    runner, start = await boot(monkeypatch, relay, executed, gate)
    await async_wait_until(lambda: "old" in saved_seen(), timeout=30, what="first seed")
    relay.post("hop", 1010)
    relay.post("hop2", 1011)
    await async_wait_until(lambda: runner._startup_restore_queue, timeout=30, what="hop parked by the gate")
    await reads_go_on(relay)
    assert not {"hop", "hop2"} & set(saved_seen())
    await graceful_restart(runner, start)
    assert not {"hop", "hop2"} & set(saved_seen())
    gate = asyncio.Event()
    runner, start = await boot(monkeypatch, relay, executed, gate)
    # Once each. Queue mode may merge the replayed first message behind the second, restart or not.
    assert sorted(await finish(relay, executed, gate, runner, start)) == ["hop", "hop2", "later"]
    assert "hop2" in saved_seen()


@pytest.mark.asyncio
async def test_input_that_needs_no_admission_does_not_hold_the_cursor(monkeypatch):
    """A command, and a message from a sender the gateway refuses, are done without an admission row."""
    relay, executed, gate, runner, start = await gated_boot(monkeypatch, "@Chip /whoami")
    allowed = runner._is_user_authorized_for_source
    monkeypatch.setattr(runner, "_is_user_authorized_for_source",
                        lambda source, **kw: source.user_id != STRANGER_PUBKEY and allowed(source, **kw))
    relay.post("refused", 1011, author=STRANGER_PUBKEY)
    await async_wait_until(lambda: len(runner._startup_restore_queue) == 2, timeout=30, what="second message parked")
    assert await finish(relay, executed, gate, runner, start) == ["later"]
    assert "refused" in saved_seen()


@pytest.mark.asyncio
async def test_shutdown_that_cancels_the_replay_before_its_commit_keeps_the_cursor(monkeypatch):
    """The gate opened and the replay began, but its admission never committed: still not durable."""
    relay, executed, gate, runner, start = await gated_boot(monkeypatch)
    entered = asyncio.Event()

    async def stuck(*_a, **_k):
        entered.set()
        await asyncio.Event().wait()
    monkeypatch.setattr(runner, "_hm_admit_to_fifo", stuck)
    gate.set()
    await asyncio.wait_for(entered.wait(), 30)
    runner._restart_drain_timeout = 0.2
    await runner.stop()  # not a restart request: that one waits for the stuck message
    await asyncio.wait_for(start, 60)
    await asyncio.to_thread(runner.session_store.close_all_db_handles)
    assert "hop" not in saved_seen()
    gate = asyncio.Event()
    runner, start = await boot(monkeypatch, relay, executed, gate)
    assert await finish(relay, executed, gate, runner, start) == ["hop", "later"]
