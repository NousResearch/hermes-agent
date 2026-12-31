"""A ``/loop`` that repeats a slash command runs it with the permissions of whoever set the loop.

Real runner, session authority, relay adapter and WebSocket transport against a fixture connector;
only the model turn is stubbed. The conversation's stored origin is its opener, a bot or a person.
"""

import asyncio
import json
import time

import pytest

from gateway.config import GatewayConfig, Platform, PlatformConfig
from gateway.run import GatewayRunner
from gateway.session_results import execution_result
from hermes_cli.loops import list_active_loops, save_loop
from tests.gateway.relay.test_relay_recurring_prompts_fire import _connector_server
from tests.waiting import async_wait_until

BOT, PERSON, MEMBER = "U-peer", "U-alice", "U-bob"


@pytest.mark.asyncio
@pytest.mark.parametrize("opener", [BOT, PERSON])
@pytest.mark.parametrize(("setter", "lists", "runs"), [
    pytest.param(PERSON, {}, True, id="person"),
    pytest.param(BOT, {"group_user_allowed_commands": ["loop"], "group_allow_admin_from": [PERSON]}, False,
                 id="bot-allowed-only-loop"),
    pytest.param(BOT, {"group_user_allowed_commands": ["loop", "version"]}, True, id="bot-allowed-both"),
    pytest.param(MEMBER, {"group_user_allowed_commands": ["loop"], "group_allow_admin_from": [BOT, PERSON]}, False,
                 id="member-allowed-only-loop-in-an-admins-chat"),
    pytest.param(MEMBER, {"group_allow_admin_from": [MEMBER]}, True, id="admin-in-a-non-admins-chat"),
])
async def test_a_command_loop_runs_with_its_setters_permissions(tmp_path, monkeypatch, opener, setter, lists, runs):
    from gateway.relay.adapter import RelayAdapter
    from gateway.relay.ws_transport import WebSocketRelayTransport
    from gateway.session_authority import initialize_session_authority

    async def turn(event, *_args, **_kwargs):
        execution_result.get()["result"] = {"final_response": "reply", "messages": []}
        return "reply"

    async with _connector_server() as (connector, url):
        runner = GatewayRunner(GatewayConfig(sessions_dir=tmp_path / "sessions", platforms={
            Platform.TELEGRAM: PlatformConfig(enabled=False, extra=lists)}))
        monkeypatch.setattr(runner, "_handle_message_with_agent", turn)
        authority = await initialize_session_authority(runner, profile_id="default", instance_id="bot-loops")
        transport = WebSocketRelayTransport(url, "telegram", "fixture-bot", gateway_id="fixture-gateway",
                                            upgrade_secret="fixture-secret", reconnect=False)
        adapter = RelayAdapter(PlatformConfig(enabled=True, extra={"telegram": {"bot_users": [BOT]}}),
                               connector.descriptor, transport)
        adapter.gateway_runner = runner
        runner.adapters[Platform.RELAY] = adapter
        runner._wire_adapter_handlers(adapter)

        def replies():
            return [str(row.get("content")) for row in connector.replies("c1")]

        async def reply_number(count):
            await async_wait_until(lambda: len(replies()) >= count, timeout=20, what=f"reply {count}")
            return replies()[count - 1]

        try:
            assert await adapter.connect()
            ws = await asyncio.wait_for(connector.ready.get(), 5)
            for number, (user, text) in enumerate([(opener, "hello"), (setter, "/loop 30s /version")], 1):
                await ws.send(json.dumps({"type": "inbound", "bufferId": str(number), "event": {
                    "text": text, "message_id": str(number), "source": {
                        "platform": "telegram", "chat_id": "c1", "chat_type": "thread", "thread_id": "t1",
                        "user_id": user}}}) + "\n")
                await reply_number(number)
            [(sid, state)] = list_active_loops()
            state.next_due_at = time.time() - 1
            save_loop(sid, state)
            await async_wait_until(lambda: not runner._running_agents, timeout=20, what="the chat idle")
            await runner._loop_wakeup_fire_one(sid, state, time.time(), set())

            assert ("⛔" not in await reply_number(3)) is runs

            # A loop saved without its setter's id keeps running under the opener's.
            [(sid, state)] = list_active_loops()
            state.route.pop("user_id")
            state.route.pop("is_bot", None)
            state.next_due_at = time.time() - 1
            save_loop(sid, state)
            await async_wait_until(lambda: not runner._running_agents, timeout=20, what="the chat idle")
            await runner._loop_wakeup_fire_one(sid, state, time.time(), set())
            opener_runs = opener in lists.get("group_allow_admin_from", [opener])
            assert ("⛔" not in await reply_number(4)) is opener_runs
        finally:
            await adapter.disconnect()
            authority.persistence.close()


@pytest.mark.parametrize(("route", "runs_as"), [
    ({"user_id": PERSON}, (PERSON, "alt-alice", False)),
    ({"user_id": MEMBER}, (MEMBER, None, False)),
    ({"is_bot": "true"}, (None, None, True)),
], ids=["opener", "another-person", "bot-without-an-id"])
def test_a_command_loop_never_borrows_the_openers_ids_for_another_setter(route, runs_as):
    from gateway.session import SessionSource

    origin = SessionSource(platform=Platform.SIGNAL, chat_id="g", chat_type="group",
                           user_id=PERSON, user_id_alt="alt-alice")
    tick = GatewayRunner._slash_tick_source(origin, route)
    assert (tick.user_id, tick.user_id_alt, tick.is_bot) == runs_as
