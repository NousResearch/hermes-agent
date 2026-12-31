"""A request whose turn exhausted the context is not re-run behind follow-ups the reset re-homed onto
the fresh session: it would answer out of order (#137565 review). Real GatewayRunner, DiscordAdapter
and SessionAuthority over SQLite; the turn is a stand-in."""
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from gateway import session_automation
from gateway.config import GatewayConfig, Platform
from gateway.platforms.event import MessageEvent
from gateway.run import GatewayRunner
from gateway.session import SessionSource
from gateway.session_results import execution_result
from session_rules.turns import STEER_DISPLAY_KIND
from tests.gateway import test_native_fifo_context_exhaustion as fifo
from tests.gateway.test_queued_native_image_session_key import CaptureAdapter

_admit = fifo._admit
native_fifo = fifo.native  # the shared real-authority fixture, registered here under its own name


@pytest.mark.asyncio
@pytest.mark.parametrize("handoff", ["agent:end", "before-reset", "after-reset", "after-wakes", "before-replay", "same-run"])
async def test_only_current_run_resets_and_replays_exhausted_request(monkeypatch, handoff):
    runner = GatewayRunner(GatewayConfig())
    adapter = CaptureAdapter()
    runner.adapters = {Platform.TELEGRAM: adapter}
    source = SessionSource(platform=Platform.TELEGRAM, chat_id="501", chat_type="dm", user_id="42")
    entry = await runner.async_session_store.get_or_create_session(source)
    key = entry.session_key
    generation = runner._begin_session_run_generation(key)
    event = MessageEvent(text="original", source=source, message_id="1")
    pending = MessageEvent(text="new input", source=source, message_id="2")
    owner = Mock()
    reset = runner.async_session_store.reset_session
    successor = None

    async def take_over():
        nonlocal successor
        new_generation = runner._begin_session_run_generation(key)
        adapter._post_delivery_callbacks[key] = (new_generation, owner)
        successor = await reset(key)
        runner._agent_cache[key] = (owner, "new")
        adapter._pending_messages[key] = pending

    async def hook(name, payload):
        if name == handoff:
            await take_over()

    async def rotate(*args, **kwargs):
        if handoff == "before-reset":
            await take_over()
        fresh = await reset(*args, **kwargs)
        if handoff == "after-reset":
            await take_over()
        return fresh

    async def wakes(*args):
        if handoff == "after-wakes":
            await take_over()

    rotate_session = runner._hmwa_rotate_exhausted_session

    async def finish_rotation(*args, **kwargs):
        fresh = await rotate_session(*args, **kwargs)
        if handoff == "before-replay":
            await take_over()
        return fresh

    async def raise_error(exc, *args):
        raise exc

    prepared = SimpleNamespace(
        history=[], message_text=event.text, context_prompt="", title_user_message=event.text,
        persist_user_message=event.text, persist_user_timestamp=None, persist_user_display_kind=None,
        persistence_owner="test",
    )
    setup = (source, entry, key, prepared, [], {}, (None, source))
    monkeypatch.setattr("gateway.run_turn_setup_guard.run_preagent_setup", AsyncMock(return_value=(setup, None)))
    result = {"failed": True, "compression_exhausted": True, "messages": [], "failure_reason": "context_overflow"}
    monkeypatch.setattr(runner, "_run_agent", AsyncMock(return_value=result))
    monkeypatch.setattr(runner, "_hmwa_agent_error_reply", raise_error)
    monkeypatch.setattr(runner, "_clear_session_env", Mock())
    monkeypatch.setattr(runner, "_deliver_turn_response_then_limit_offer", AsyncMock())
    monkeypatch.setattr(runner.hooks, "emit", hook)
    monkeypatch.setattr(runner, "_hmwa_rotate_exhausted_session", finish_rotation)
    monkeypatch.setattr(runner.async_session_store, "reset_session", rotate)
    monkeypatch.setattr(session_automation, "move_route_wakes", wakes)
    await runner._handle_message_with_agent(event, source, key, generation)

    current = runner.session_store.lookup_by_session_key(key)
    if handoff == "same-run":
        assert current.session_id != entry.session_id
        assert adapter._pending_messages[key] is event
    else:
        assert successor is not None
        assert current.session_id == successor.session_id
        assert adapter._pending_messages[key] is pending
        assert runner._agent_cache[key][0] is owner
        assert adapter._post_delivery_callbacks[key] == (runner._current_session_run_generation(key), owner)
        assert not runner._overflow_queue(key)
        runner._deliver_turn_response_then_limit_offer.assert_not_awaited()


@pytest.mark.asyncio
async def test_exhausted_request_is_not_rerun_behind_rehomed_follow_ups(native_fifo, monkeypatch):
    native = native_fifo
    runner, authority, adapter = native.runner, native.authority, native.adapter
    admitted = [await _admit(native, text) for text in ("A", "B")]
    authority.native_waiters.add(admitted[0][1].admission_id)  # an adapter task awaits A's reply
    executed, queued_after_reset = [], []

    async def turn(event, source, session_key, run_generation):
        entry = runner.session_store.lookup_by_session_key(session_key)
        executed.append(event.text)
        captured = execution_result.get()
        if event.text == "A" and executed.count("A") == 1:
            result = {"failed": True, "compression_exhausted": True, "messages": []}
            captured["result"] = result
            await runner._hmwa_compression_exhaustion_reset(result, "copy", entry, session_key, source, event=event)
            queued_after_reset.append(adapter._pending_messages.get(session_key))
        else:
            captured["result"] = {"final_response": "reply", "messages": []}
        return "reply"

    monkeypatch.setattr(runner, "_handle_message_with_agent", turn)
    await authority._drain(admitted[0][1].ref)
    # B was re-homed onto the fresh session; A going back in the head slot would run behind it.
    assert queued_after_reset == [None], "the exhausted request was queued behind a re-homed follow-up"
    assert executed == ["A"], executed


@pytest.mark.asyncio
@pytest.mark.parametrize("role", ["tool", "function"], ids=["tool-result", "legacy-function"])
@pytest.mark.parametrize("offset,shape", [
    (10, "plain"), (10, "anchored"), (2, "anchored"), (10, "rewritten"), (2, "rewritten"),
    (3, "timeout"), (0, "followup"),
])
async def test_compacted_tool_evidence_blocks_exhaustion_replay(native_fifo, monkeypatch, role, offset, shape):
    """A stale pre-compression history_offset must not hide a completed tool from the replay guard.

    Compression can leave fewer messages than the original history_offset. A calendar tool may
    already have booked the appointment, so replaying this request would book it twice.
    """
    native = native_fifo
    runner, authority, adapter = native.runner, native.authority, native.adapter
    _event, admission = await _admit(native, "book the appointment")
    authority.native_waiters.add(admission.admission_id)  # an adapter task awaits the reply
    queued_after_reset = []

    async def turn(event, source, session_key, run_generation):
        entry = runner.session_store.lookup_by_session_key(session_key)
        # A stale offset can overshoot the transcript or land on a correction after the tool.
        result = {
            "failed": True, "compression_exhausted": True, "history_offset": offset,
            "messages": [
                {"role": "user", "content": event.text},
                {"role": role, "name": "calendar_create", "content": "appointment booked"},
            ],
        }
        if shape == "followup":
            result["messages"].append({"role": "user", "content": "next task"})
            result["current_turn_user_idx"] = 2
        elif shape != "plain":
            result["messages"].append({"role": "user", "display_kind": STEER_DISPLAY_KIND, "content": "notify me"})
            if shape == "anchored":
                result["current_turn_user_idx"] = 0
            else:
                result["messages"][0]["content"] = "summary with rewritten request"
            if shape == "timeout":
                result.update(turn_exit_reason="context_compression_timeout", api_calls=1)
        execution_result.get()["result"] = result
        await runner._hmwa_compression_exhaustion_reset(
            result, "copy", entry, session_key, source, event=event,
        )
        queued_after_reset.append(adapter._pending_messages.get(session_key))
        return "copy"

    monkeypatch.setattr(runner, "_handle_message_with_agent", turn)
    await authority._drain(admission.ref)
    assert queued_after_reset == [None], "a finished calendar action must not be replayed"


@pytest.mark.asyncio
@pytest.mark.parametrize("keep_user", [True, False], ids=["user-kept", "user-compacted-away"])
async def test_compacted_assistant_tool_call_blocks_exhaustion_replay(native_fifo, monkeypatch, keep_user):
    """The review's shape: [user, assistant(tool_calls), tool] after compression, history_offset=12.
    With the user row compacted away the turn cannot be bounded, so it is not replayed either."""
    native = native_fifo
    runner, authority, adapter = native.runner, native.authority, native.adapter
    _event, admission = await _admit(native, "book the appointment")
    authority.native_waiters.add(admission.admission_id)  # an adapter task awaits the reply
    queued_after_reset = []

    async def turn(event, source, session_key, run_generation):
        entry = runner.session_store.lookup_by_session_key(session_key)
        call = {"id": "c1", "type": "function", "function": {"name": "calendar_create", "arguments": "{}"}}
        result = {
            "failed": True, "compression_exhausted": True, "history_offset": 12,
            "messages": [
                *([{"role": "user", "content": event.text}] if keep_user else []),
                {"role": "assistant", "content": "", "tool_calls": [call]},
                {"role": "tool", "tool_call_id": "c1", "content": "appointment booked"},
            ],
        }
        execution_result.get()["result"] = result
        await runner._hmwa_compression_exhaustion_reset(result, "copy", entry, session_key, source, event=event)
        queued_after_reset.append(adapter._pending_messages.get(session_key))
        return "copy"

    monkeypatch.setattr(runner, "_handle_message_with_agent", turn)
    await authority._drain(admission.ref)
    assert queued_after_reset == [None], "a finished calendar action must not be replayed"


@pytest.mark.asyncio
@pytest.mark.parametrize("live_waiter,terminal", [
    (True, {}), (False, {}), (True, {"queued_terminal_inbound_id": "next"}), (True, {"queued_terminal_inbound_id": None}),
], ids=["adapter-task-awaits", "relay-or-recovered", "queued", "queued-without-id"])
@pytest.mark.parametrize("preflight", [False, True])
async def test_exhausted_request_is_parked_only_where_an_adapter_task_drains_it(
    native_fifo, monkeypatch, live_waiter, terminal, preflight,
):
    """The retry goes in the adapter's pending slot, which only the adapter task awaiting the native
    waiter drains after the turn. A relay or restart-recovered row has no such task: a retry parked
    there would sit until some unrelated later turn. A queued follow-up cannot use the opening event."""
    native = native_fifo
    runner, authority, adapter = native.runner, native.authority, native.adapter
    _event, admission = await _admit(native, "plan my week")
    if live_waiter:
        authority.native_waiters.add(admission.admission_id)
    queued_after_reset = []

    async def turn(event, source, session_key, run_generation):
        entry = runner.session_store.lookup_by_session_key(session_key)
        result = {"failed": True, "compression_exhausted": True, "messages": [], **terminal}
        if preflight:
            # Compression failed before this request was appended. Only the prior turn acted.
            result.update(turn_exit_reason="context_compression_timeout", api_calls=0, history_offset=2,
                          messages=[{"role": "tool", "content": "old result"}, {"role": "assistant", "content": "done"}])
        execution_result.get()["result"] = result
        await runner._hmwa_compression_exhaustion_reset(result, "copy", entry, session_key, source, event=event)
        queued_after_reset.append(adapter._pending_messages.get(session_key))
        return "copy"

    monkeypatch.setattr(runner, "_handle_message_with_agent", turn)
    await authority._drain(admission.ref)
    parked = queued_after_reset[0]
    if live_waiter and not terminal:
        assert parked is not None and parked.text == "plan my week"
    else:
        assert parked is None
