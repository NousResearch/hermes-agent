"""A request whose turn exhausted the context is not re-run behind follow-ups the reset re-homed onto
the fresh session: it would answer out of order (#137565 review). Real GatewayRunner, DiscordAdapter
and SessionAuthority over SQLite; the turn is a stand-in."""
import pytest

from gateway.session_results import execution_result
from session_rules.turns import STEER_DISPLAY_KIND
from tests.gateway import test_native_fifo_context_exhaustion as fifo

_admit = fifo._admit
native_fifo = fifo.native  # the shared real-authority fixture, registered here under its own name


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
async def test_exhaustion_reset_persistence_leaves_successor_at_zero(native_fifo, monkeypatch):
    """Real-store coverage through persistence: the reset rotates the route to a fresh successor
    mid-turn, then the turn's persistence step runs carrying the exhausted session's provider
    reading. The expected_session_id guard must drop that write, leaving the successor at the
    fresh-entry default (0) — otherwise hygiene reads it as usage and re-compresses every turn."""
    native = native_fifo
    runner, authority = native.runner, native.authority
    _event, admission = await _admit(native, "A")
    seen = {}

    async def turn(ev, source, session_key, run_generation):
        captured = execution_result.get()
        if seen.get("done"):
            captured["result"] = {"final_response": "reply", "messages": []}
            return "reply"
        entry = runner.session_store.lookup_by_session_key(session_key)
        old_sid = entry.session_id
        result = {"failed": True, "compression_exhausted": True, "messages": [],
                  "last_prompt_tokens": 907_317, "session_id": old_sid}
        captured["result"] = result
        _, successor = await runner._hmwa_compression_exhaustion_reset(
            result, "copy", entry, session_key, source, event=ev)
        seen.update(key=session_key, old=old_sid, new=successor.session_id, done=True)
        await runner._hmwa_persist_turn_transcript(
            event=ev, source=source, session_entry=successor, session_key=session_key,
            agent_result=result, agent_messages=[],
            prepared=runner._PreparedTurn([], "", ev.text, None, None, None,
                                          successor.session_id, None),
            response="copy", agent_failed_early=False, hidden_reasoning_incomplete=False,
            is_context_overflow_failure=False,
            usage_session_id=old_sid,  # the effective (and launch) session of the exhausted turn
        )
        return "copy"

    monkeypatch.setattr(runner, "_handle_message_with_agent", turn)
    await authority._drain(admission.ref)
    assert seen["new"] != seen["old"], "the reset must have rotated the real route"
    entry = runner.session_store.lookup_by_session_key(seen["key"])
    assert entry.session_id == seen["new"]
    assert entry.last_prompt_tokens == 0, (
        "the fresh successor inherited the exhausted session's token count under a real store"
    )


@pytest.mark.asyncio
async def test_compression_child_reading_lands_on_adopted_real_route(native_fifo, monkeypatch):
    """A successful compression split adopts a child session mid-run; the runner's effective id
    is the child and the real store route already names it. Persistence must land the child's
    own nonzero reading there (the guard only blocks stale owners, not adopted children)."""
    native = native_fifo
    runner, authority = native.runner, native.authority
    _event, admission = await _admit(native, "A")
    seen = {}

    async def turn(ev, source, session_key, run_generation):
        entry = runner.session_store.lookup_by_session_key(session_key)
        captured = execution_result.get()
        child = entry.session_id + "-child"
        assert runner.session_store.adopt_compression_child(session_key, entry.session_id, child)
        adopted = runner.session_store.lookup_by_session_key(session_key)
        result = {"final_response": "reply", "messages": [],
                  "last_prompt_tokens": 42_000, "session_id": child}
        captured["result"] = result
        seen.update(key=session_key, child=child)
        await runner._hmwa_persist_turn_transcript(
            event=ev, source=source, session_entry=adopted, session_key=session_key,
            agent_result=result, agent_messages=[],
            prepared=runner._PreparedTurn([], "", ev.text, None, None, None, child, None),
            response="reply", agent_failed_early=False, hidden_reasoning_incomplete=False,
            is_context_overflow_failure=False,
            usage_session_id=child,  # effective id != launch id; must still land
        )
        return "reply"

    monkeypatch.setattr(runner, "_handle_message_with_agent", turn)
    await authority._drain(admission.ref)
    entry = runner.session_store.lookup_by_session_key(seen["key"])
    assert entry.session_id == seen["child"]
    assert entry.last_prompt_tokens == 42_000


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
