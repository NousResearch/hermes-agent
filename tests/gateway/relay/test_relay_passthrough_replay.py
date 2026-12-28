"""Regression for #140260: a forwarded interaction is one delivery, even after reconnect/restart."""
import asyncio
import base64
import json
from unittest.mock import AsyncMock, MagicMock

import pytest

from gateway.config import GatewayConfig, Platform, PlatformConfig
from gateway.platforms.base import _reply_anchor_for_event
from gateway.relay.adapter import RelayAdapter
from gateway.relay.ws_transport import WebSocketRelayTransport
from tests.gateway.relay.test_relay_passthrough import _desc
from gateway.relay.admitted_authors import note_delivered
from gateway.session import SessionSource


def _frame(kind=5, *, interaction_id="interaction-1", buffer_id="buffer-1"):
    data = {2: {"name": "status"}, 3: {"custom_id": "button"},
            5: {"custom_id": "feedback", "components": [
                {"type": 1, "components": [{"type": 4, "custom_id": "title", "value": "marker"}]}]}}[kind]
    payload = {"type": kind, "channel_id": "chat-1", "guild_id": "guild-1", "data": data,
               "member": {"user": {"id": "user-1", "username": "ben"}}}
    if interaction_id is not None:
        payload["id"] = interaction_id
    if kind == 3:
        payload["message"] = {"id": "shared-message"}
    return {"type": "passthrough_forward", "bufferId": buffer_id, "forward": {
        "platform": "discord", "botId": "app", "method": "POST", "path": "/interactions",
        "headers": [], "bodyB64": base64.b64encode(json.dumps(payload).encode()).decode()}}


def _adapter():
    desc = _desc()
    transport = WebSocketRelayTransport("ws://127.0.0.1:1/relay", "discord", "app",
                                        gateway_id="t", upgrade_secret="test-only")
    transport._ws = MagicMock()
    transport._descriptor = desc
    transport._descriptors_by_platform = {"discord": desc}
    adapter = RelayAdapter(PlatformConfig(enabled=True), desc, transport=transport)
    transport.set_passthrough_handler(adapter._on_passthrough)
    note_delivered(SessionSource(platform=Platform.DISCORD, chat_id="chat-1", user_id="user-1",
                                 delivered_via_upstream_relay=True))
    return adapter, transport


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", [2, 3, 5])
@pytest.mark.parametrize("identity", ["buffer", "interaction", "buffer-only", "live"])
async def test_passthrough_replay_dispatches_once(kind, identity):
    adapter, transport = _adapter()
    adapter.handle_message = AsyncMock()
    first = _frame(kind, interaction_id=None if identity == "buffer-only" else "interaction-1",
                   buffer_id=None if identity == "live" else "buffer-1")
    second = json.loads(json.dumps(first))
    if identity == "interaction":
        second["bufferId"] = "buffer-2"
    await transport._handle_frame(json.dumps(first))
    await transport._handle_frame(json.dumps(second))
    assert adapter.handle_message.await_count == 1
    event = adapter.handle_message.await_args.args[0]
    assert event.message_id is None
    assert _reply_anchor_for_event(event) is None


@pytest.mark.asyncio
@pytest.mark.parametrize("error", [RuntimeError("handoff failed"), asyncio.CancelledError()])
async def test_failed_passthrough_handoff_remains_replayable(error):
    adapter, transport = _adapter()
    adapter.handle_message = AsyncMock(side_effect=[error, None])
    frame = json.dumps(_frame(2))
    if isinstance(error, asyncio.CancelledError):
        with pytest.raises(asyncio.CancelledError):
            await transport._handle_frame(frame)
    else:
        await transport._handle_frame(frame)
    await transport._handle_frame(frame)
    assert adapter.handle_message.await_count == 2


@pytest.mark.asyncio
@pytest.mark.parametrize('retry,identity', [
    (retry, identity) for retry in ['in-flight', 'terminal', 'restart', 'reset', 'rewrite-reset']
    for identity in ['interaction', 'buffer-only']
] + [(retry, 'interaction') for retry in [
    'upgrade', 'upgrade-reset', 'upgrade-rewrite-reset', 'conflict-reset', 'upgrade-conflict-reset',
]])
@pytest.mark.parametrize('kind', [3, 5])
async def test_native_interaction_replay_has_one_durable_turn(tmp_path, monkeypatch, caplog, retry, kind, identity):
    from contextlib import AsyncExitStack
    from gateway.run import GatewayRunner
    from gateway.session_authority import initialize_session_authority
    from gateway.session_results import execution_result
    from tests.gateway.relay.test_relay_native_recovery_and_passthrough import (
        _Connector, _wired_relay, websockets,
    )
    from tests.waiting import async_wait_until

    hooks, turns = [], []
    entered, release = asyncio.Event(), asyncio.Event()
    if retry != 'in-flight':
        release.set()
    if retry.endswith('rewrite-reset') or 'conflict' in retry:
        from hermes_cli import lifecycle

        async def hook(name, **kwargs):
            if name == 'pre_gateway_dispatch':
                hooks.append(kwargs['event'].text)
                if retry.endswith('rewrite-reset'):
                    return [{'action': 'rewrite', 'text': 'rewritten: ' + kwargs['event'].text}]
            return []
        monkeypatch.setattr(lifecycle, 'has_hook', lambda name: name == 'pre_gateway_dispatch')
        monkeypatch.setattr(lifecycle, 'ainvoke_hook', hook)

    async def run(event, *_args, **_kwargs):
        turns.append(event.text)
        entered.set()
        await release.wait()
        execution_result.get()['result'] = {'final_response': 'reply ' + event.text, 'messages': []}
        return 'reply ' + event.text

    connector = _Connector('discord')
    stack = AsyncExitStack()
    authority = None
    note_delivered(SessionSource(platform=Platform.DISCORD, chat_id='chat-1', user_id='user-1',
                                 delivered_via_upstream_relay=True))
    async with websockets.serve(connector, '127.0.0.1', 0) as server:
        url = f'ws://127.0.0.1:{server.sockets[0].getsockname()[1]}/relay'

        async def boot(instance):
            runner = GatewayRunner(GatewayConfig(sessions_dir=tmp_path / 'sessions'))
            monkeypatch.setattr(runner, '_handle_message_with_agent', run)
            authority = await initialize_session_authority(runner, profile_id='default', instance_id=instance)
            adapter, ws = await stack.enter_async_context(_wired_relay(runner, connector, url))
            handled = asyncio.Queue()
            original = adapter._transport._passthrough_handler

            async def forward(*args):
                result = await original(*args)
                await handled.put(None)
                return result
            adapter._transport.set_passthrough_handler(forward)
            return runner, authority, adapter, ws, handled

        def settled():
            return (not adapter._background_tasks and not adapter._session_tasks
                    and all(live.task is None or live.task.done() for live in authority.sessions.values()))

        async def deliver(frame):
            frame['forward']['botId'] = 'fixture-bot'
            await ws.send(json.dumps(frame) + '\n')
            await asyncio.wait_for(handled.get(), 10)

        try:
            runner, authority, adapter, ws, handled = await boot('first')
            first = _frame(kind, interaction_id=None if identity == 'buffer-only' else 'interaction-1')
            replay = json.loads(json.dumps(first))
            if identity == 'interaction':
                replay['bufferId'] = 'buffer-2'
            if 'conflict' in retry:
                body = json.loads(base64.b64decode(replay['forward']['bodyB64']))
                body['data']['custom_id'] = 'different-action'
                replay['forward']['bodyB64'] = base64.b64encode(json.dumps(body).encode()).decode()
            with monkeypatch.context() as legacy:
                if retry.startswith('upgrade'):
                    decode = adapter._discord_interaction_to_event

                    def earlier_envelope(*args):
                        # The pre-delivery-id build's real ingress fields, admitted through the
                        # current authority; no hand-written SQLite row bypasses validation.
                        event = decode(*args)
                        event.message_id = event.source.message_id
                        event.delivery_id = None
                        return event
                    legacy.setattr(adapter, '_discord_interaction_to_event', earlier_envelope)
                await deliver(first)
            await async_wait_until(entered.is_set, timeout=20, what='first turn entered')
            if retry != 'in-flight':
                await async_wait_until(settled, timeout=20, what='first turn settled')
            original_row = authority.persistence.admissions.match()[0]
            if retry == 'restart':
                await stack.aclose()
                authority.persistence.close()
                runner, authority, adapter, ws, handled = await boot('second')
            elif retry.endswith('reset'):
                route = original_row.payload['native_text_v1']['route']
                runner.session_store.reset_session(route)
            adapter._seen_inbound.clear()
            await deliver(replay)
            release.set()
            await async_wait_until(settled, timeout=20, what='replay settled')
            rows = authority.persistence.admissions.match()
            assert len(rows) == 1, 'a replay created another durable input'
            text = 'button' if kind == 3 else 'feedback\ntitle: marker'
            if 'conflict' in retry:
                assert hooks == [text], 'a conflicting delivery reran admission hooks'
                assert 'admission_conflict' in caplog.text
            if retry.endswith('rewrite-reset'):
                assert hooks == [text]
                text = 'rewritten: ' + text
            assert turns == [text]
            await deliver(_frame(kind, interaction_id='interaction-2', buffer_id='buffer-3'))
            await async_wait_until(settled, timeout=20, what='different interaction settled')
            assert len(authority.persistence.admissions.match()) == 2
            assert turns == [text, text]
            if 'conflict' in retry:
                assert hooks == [text, text]
        finally:
            release.set()
            await stack.aclose()
            if authority is not None:
                authority.persistence.close()
