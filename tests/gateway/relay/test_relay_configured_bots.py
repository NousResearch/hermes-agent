"""``bot_users`` marks a peer bot on the relay too, where the wire carries no bot flag.

Real runner, session authority, relay adapter and WebSocket transport against a fixture connector;
only the model turn is stubbed. It holds a pending approval, as a dangerous command does.
"""

import asyncio
from collections import OrderedDict

import pytest

from approval import gate
from approval.gateway_wait import _ApprovalEntry
from gateway import session_ingress_live_turn
from gateway.session_results import execution_result
from tests.gateway.relay.test_relay_native_turn_lifecycle import _gateway, _stub_model
from tests.waiting import async_wait_until

PEER_BOT = "U-peer"


def _wire(message_id, user_id, text):
    return {"event": {"text": text, "message_id": message_id, "source": {
        "platform": "slack", "chat_type": "group", "chat_id": "C1", "thread_id": "T1", "user_id": user_id}}}


@pytest.mark.asyncio
@pytest.mark.parametrize("extra", [
    pytest.param({"slack": {"bot_users": [PEER_BOT]}}, id="platform-section"),
    pytest.param({"bot_users": [PEER_BOT]}, id="flat"),
    pytest.param({"slack": {"rich_blocks": True}, "bot_users": [PEER_BOT]}, id="flat-beside-a-section"),
])
async def test_a_listed_relay_bot_never_answers_an_approval_with_a_bare_yes(tmp_path, monkeypatch, extra):
    monkeypatch.setattr(session_ingress_live_turn, "_consumed", OrderedDict())  # rows reuse message ids
    pending = {}

    async def blocked(event):
        key = runner._session_key_for_source(event.source)
        entry = pending["entry"] = _ApprovalEntry({"command": "touch marker"})
        gate._gateway_queues[key] = [entry]
        await async_wait_until(entry.event.is_set, timeout=30, what="the approval answered")
        execution_result.get()["result"] = {"final_response": "done", "messages": []}
        return "done"

    async with _gateway(tmp_path, "relay-bot-users") as (runner, authority, _send, _outgoing, adapter):
        adapter.config.extra.update(extra)
        executed = _stub_model(runner, monkeypatch, {"work": blocked})
        deliver = adapter._transport._on_inbound
        try:
            await deliver(_wire("m1", "U-alice", "work"))
            await async_wait_until(lambda: "entry" in pending, timeout=20, what="the approval raised")
            entry = pending["entry"]

            await deliver(_wire("m2", PEER_BOT, "yes"))
            # Its "yes" is conversation: committed behind the running turn, the approval still pending.
            await async_wait_until(
                lambda: entry.event.is_set() or authority.persistence.admissions.match(request_id="m2"),
                timeout=20, what="the bot's message handled")
            assert not entry.event.is_set()

            await deliver(_wire("m3", "U-alice", "yes"))
            await async_wait_until(entry.event.is_set, timeout=20, what="the person's answer")
            assert entry.result == "once"
            assert executed == ["work"]
        finally:
            if "entry" in pending:
                pending["entry"].event.set()
            gate._gateway_queues.clear()
            await asyncio.sleep(0)
