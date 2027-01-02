"""Two internal wakes dispatched while a turn runs each run exactly one turn.

A wake that arrives while its session is busy is handed to the shared-runtime busy
dispatch. Its observer task re-enters the full inbound handler with no adapter session
guard, so once the running turn ends before that handler claims the session, the
observer starts a turn of its own: the wake ran, yet ``_gateway_accepted`` was never
set and the producer re-injects it (a second run). A second wake admitted in the same
window cold-starts another turn for the same session, and the two race the real turn
lease -- one is rejected with a resend notice although its admission returned.

Real GatewayRunner, DiscordAdapter, SessionAuthority, turn lease and drain over
SQLite; the turn is a stand-in that records the events it ran. The gate parks the
handler at a real await point (``_hm_pre_turn_intercepts``) so the interleaving that
the incident log shows as a timing accident is deterministic here.
"""
import asyncio
from collections import Counter

import pytest

from gateway.config import GatewayConfig, Platform, PlatformConfig
from gateway.platforms.base import SendResult
from gateway.platforms.event import MessageEvent, MessageType
from gateway.run import GatewayRunner
from gateway.session_authority import initialize_session_authority
from gateway.wake import WakeNotAccepted, admit_internal_event
from plugins.platforms.discord.adapter import DiscordAdapter


async def _wait_until(predicate, timeout):
    """Poll ``predicate`` until true; raise AssertionError after ``timeout`` seconds."""
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    while not predicate():
        if loop.time() > deadline:
            raise AssertionError("condition not reached in time")
        await asyncio.sleep(0.01)


async def _wait_bounded(predicate, timeout):
    """Poll ``predicate`` up to ``timeout`` seconds, then give up silently."""
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    while not predicate() and loop.time() < deadline:
        await asyncio.sleep(0.01)


async def _settle(task):
    """The admission's outcome: None when it returned, else the WakeNotAccepted it raised."""
    try:
        await asyncio.wait_for(task, 15)
        return None
    except WakeNotAccepted as exc:
        return exc


def _wake(source, text):
    return MessageEvent(text=text, message_type=MessageType.TEXT, source=source, internal=True,
                        metadata={"notification_category": "result"})


@pytest.mark.asyncio
async def test_two_internal_wakes_are_each_admitted_once(monkeypatch):
    monkeypatch.setenv("DISCORD_ALLOWED_USERS", "42")
    monkeypatch.setenv("HERMES_TURN_LEASE_TIMEOUT", "1")
    runner = GatewayRunner(GatewayConfig(group_sessions_per_user=False))
    adapter = DiscordAdapter(PlatformConfig(enabled=True, token="fixture-token", typing_indicator=False,
                                            extra={"group_sessions_per_user": False}))

    async def send(chat_id, content, reply_to=None, metadata=None):
        return SendResult(success=True, message_id="sent")
    monkeypatch.setattr(adapter, "send", send)
    adapter.gateway_runner = runner
    runner.adapters = {Platform.DISCORD: adapter}
    runner._draining = False
    await initialize_session_authority(runner, profile_id="default", instance_id="owner")
    runner._wire_adapter_handlers(adapter, busy_text_mode="queue")
    source = adapter.build_source(chat_id="dm", chat_type="dm", user_id="42")
    key = adapter._source_session_key(source)

    ran = Counter()
    running_turn, running_done = asyncio.Event(), asyncio.Event()
    finish_turn = asyncio.Event()

    async def turn(event, source, quick_key, run_generation):
        ran[event.text] += 1
        if event.text == "running":
            running_turn.set()
            try:
                await finish_turn.wait()
            finally:
                running_done.set()
        from gateway.session_results import execution_result
        captured = execution_result.get()
        if captured is not None:  # what the real turn publishes for the drain-pending recursion
            captured["result"] = {"final_response": "ok", "messages": []}
        return "ok"
    monkeypatch.setattr(runner, "_handle_message_with_agent", turn)

    gates = {"wake-1": asyncio.Event(), "wake-2": asyncio.Event()}
    parked = []
    intercepts = runner._hm_pre_turn_intercepts

    async def gated_intercepts(event, source, quick_key, is_internal):
        gate = gates.get(event.text)
        if gate is not None:
            parked.append(event.text)
            await gate.wait()
        return await intercepts(event, source, quick_key, is_internal)
    monkeypatch.setattr(runner, "_hm_pre_turn_intercepts", gated_intercepts)

    # One turn is running when the two wakes arrive, 20 ms apart (the incidents' pair).
    await adapter.handle_message(MessageEvent(text="running", message_type=MessageType.TEXT, source=source))
    await asyncio.wait_for(running_turn.wait(), 10)
    first = asyncio.create_task(admit_internal_event(adapter, _wake(source, "wake-1")))
    # The incidents' pair arrival spacing is the input under test (<= 50 ms, D1), not a wait.
    await asyncio.sleep(0.02)  # health: allow HX013 -- the 20 ms gap between the two admissions IS the incident's pair spacing
    second = asyncio.create_task(admit_internal_event(adapter, _wake(source, "wake-2")))
    # Both observers are dispatched before the running turn ends. On the fixed code
    # they never reach the gate at all, so this wait is bounded and gives up.
    await _wait_bounded(lambda: len(parked) == 2, 1.0)
    finish_turn.set()
    # The running turn's sentinel is released before the parked observers may continue:
    # otherwise they would still see a running session and queue (the fixed behaviour).
    await asyncio.wait_for(running_done.wait(), 10)
    await _wait_until(lambda: not runner._is_session_running(key), 10)

    gates["wake-1"].set()
    first_result = await _settle(first)
    gates["wake-2"].set()
    second_result = await _settle(second)
    # The receipt means queued, not executed: run whatever admission retained, as the
    # next turn's drain would, so "admission returned normally ⇒ exactly one turn" holds.
    await _wait_bounded(lambda: not adapter._active_sessions, 10)
    retained = adapter._pending_messages.pop(key, None)
    if retained is None:
        retained = runner._promote_queued_event(key, adapter, None)
    if retained is not None:
        adapter._spawn_drain_task(retained, key)
    await _wait_bounded(lambda: ran["wake-1"] + ran["wake-2"] >= 2, 15)

    outcomes = {"wake-1": first_result, "wake-2": second_result}
    violations = []
    for text, outcome in outcomes.items():
        accepted = outcome is None
        if accepted and ran[text] != 1:
            violations.append(f"{text}: admission returned normally but it ran {ran[text]} turn(s)")
        if ran[text] and outcome is not None:
            violations.append(f"{text}: ran {ran[text]} turn(s) but the producer saw {outcome!r}")
    diagnostics = {
        "ran": dict(ran),
        "pending": sorted(getattr(adapter, "_pending_messages", {})),
        "session_tasks": {k: ("cancelled" if v.cancelled() else "running" if not v.done() else repr(v.exception()))
                          for k, v in getattr(adapter, "_session_tasks", {}).items()},
    }
    assert not violations, (violations, diagnostics)
