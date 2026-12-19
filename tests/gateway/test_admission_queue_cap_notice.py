"""A messaging follow-up past the FIFO cap gets a plain queue_full notice, not a turn error (N62)."""
import asyncio
import logging

import pytest

from gateway.config import GatewayConfig, Platform, PlatformConfig
from gateway.platforms.api_server import APIServerAdapter
from gateway.platforms.event import MessageEvent, MessageType
from gateway.platforms.msgraph_webhook import MSGraphWebhookAdapter
from gateway.run import GatewayRunner
from gateway.session_api import bind_api_session
from gateway.session_api_turn import admit_api_turn_async
from gateway.session_authority import initialize_session_authority
from gateway.session_contract import SessionActor, Submission
from gateway.session_ingress import admit_message
from gateway.session_local import create_local_session
from persistence.authority.vocabulary import ADMISSION_QUEUE_MAX
from persistence.core.errors import AuthorityRefusal
from tests.gateway.test_session_authority_cancel_settlement import ACTOR, REF, _authority, _submit


@pytest.mark.asyncio
async def test_messaging_overflow_is_answered_with_a_queue_full_notice(tmp_path, monkeypatch):
    db, authority = _authority(tmp_path, monkeypatch)
    monkeypatch.setattr(authority, '_schedule', lambda ref: None)  # the running turn never drains

    async def admit_native(event):
        return await authority.submit(ACTOR, Submission(event.text, REF, {'text': event.text}, 'queue'))
    monkeypatch.setattr(authority, 'admit_native', admit_native)
    with db:
        for n in range(ADMISSION_QUEUE_MAX):
            await _submit(authority, f'r{n}')
        event = MessageEvent(text='overflow', source=authority.sessions['s'].source)
        reply = await admit_message(authority, event)
        assert (event.gateway_status, event.gateway_drop_reason) == ('RETRY', None)
        assert reply is not None and 'Too many messages' in reply, reply
        assert len(authority.persistence.admissions.list(session_id='s')) == ADMISSION_QUEUE_MAX


@pytest.mark.asyncio
async def test_messaging_overflow_wakes_idle_full_fifo_and_drains(tmp_path, monkeypatch, caplog):
    from gateway import session_finite

    db, authority = _authority(tmp_path, monkeypatch)
    executed = []

    async def execute(auth, ref, row):
        executed.append(row['payload']['text'])
        return f"reply:{row['payload']['text']}"
    monkeypatch.setattr(session_finite, 'execute_finite_admission', execute)

    async def admit_native(event):
        return await authority.submit(ACTOR, Submission(event.text, REF, {'text': event.text}, 'queue'))
    monkeypatch.setattr(authority, 'admit_native', admit_native)

    with db:
        # Seed a saturated 32/32 FIFO with no running drain (idle / post-pause / post-restart).
        for n in range(ADMISSION_QUEUE_MAX):
            authority.persistence.admissions.admit(
                epoch=authority.epoch, principal_id=ACTOR.subject, session_id='s',
                request_id=f'r{n}', payload={'text': f'r{n}'},
            )
        assert authority.sessions['s'].task is None

        with caplog.at_level(logging.WARNING, logger='hermes_state'):
            reply = await admit_message(authority, MessageEvent(text='overflow', source=authority.sessions['s'].source))
        assert reply is not None and 'Too many messages' in reply
        assert authority.sessions['s'].task is not None
        assert any('queue_full' in rec.message and 's' in rec.message for rec in caplog.records)
        await asyncio.wait_for(authority.sessions['s'].task, 5)
        assert executed == [f'r{n}' for n in range(ADMISSION_QUEUE_MAX)]
        assert authority.persistence.admissions.list(session_id='s') == []

        # Once drained, new messaging input succeeds instead of refusing queue_full forever.
        after = await admit_message(authority, MessageEvent(text='after-drain', source=authority.sessions['s'].source))
        assert after == 'reply:after-drain'


@pytest.mark.asyncio
async def test_admit_native_overflow_wakes_evicted_full_fifo_with_clean_ingress_ctx(tmp_path, monkeypatch):
    from gateway import session_finite
    from gateway.config import GatewayConfig, Platform, PlatformConfig
    from gateway.run import GatewayRunner
    from gateway.session_authority import initialize_session_authority, messaging_admission
    from gateway.session_ingress_context import native_callback
    from plugins.platforms.telegram.adapter import TelegramAdapter

    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    monkeypatch.setenv('TELEGRAM_ALLOWED_USERS', '42')
    runner = GatewayRunner(GatewayConfig())
    adapter = TelegramAdapter(PlatformConfig(enabled=True, token='fixture-token', typing_indicator=False))
    runner.adapters = {Platform.TELEGRAM: adapter}
    authority = await initialize_session_authority(runner, profile_id='default', instance_id='test-native-full')
    runner._wire_adapter_handlers(adapter)
    source = adapter.build_source(chat_id='42', chat_type='dm', user_id='42')
    seq = []

    def event(i):
        return MessageEvent(text=str(i), message_id=str(i), source=source)

    with monkeypatch.context() as m:
        m.setattr(authority, '_schedule', lambda ref: None)
        for i in range(ADMISSION_QUEUE_MAX):
            e = event(i)
            with native_callback(runner, e, tmp_path):
                row = await authority.admit_native(e)
    sid = row.ref.session_id
    del authority.sessions[sid]

    async def execute(auth, ref, r):
        seq.append((r['request_id'], messaging_admission.get()))
    monkeypatch.setattr(session_finite, 'execute_finite_admission', execute)

    try:
        overflow = event(ADMISSION_QUEUE_MAX)
        with native_callback(runner, overflow, tmp_path):
            reply = await admit_message(authority, overflow)
        assert reply is not None and 'Too many messages' in reply
        await asyncio.wait_for(authority.sessions[sid].task, 10)
        assert [rid for rid, _ in seq] == [str(i) for i in range(ADMISSION_QUEUE_MAX)]
        assert all(ctx is None for _, ctx in seq)
        assert authority.persistence.admissions.list(session_id=sid) == []
    finally:
        authority.persistence.close()


@pytest.mark.asyncio
async def test_sibling_admission_paths_wake_idle_full_fifo_on_queue_full(tmp_path, monkeypatch):
    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    runner = GatewayRunner(GatewayConfig())
    authority = await initialize_session_authority(runner, profile_id='default', instance_id='test-sibling-full')
    api = APIServerAdapter(PlatformConfig(enabled=True, extra={'host': '127.0.0.1', 'port': 0}))
    api.gateway_runner = runner
    runner.adapters[Platform.API_SERVER] = api
    msgraph = MSGraphWebhookAdapter(PlatformConfig(enabled=True, extra={
        'host': '127.0.0.1', 'port': 0, 'client_state': 'owned-state',
        'accepted_resources': ['users/owned/messages'], 'prompt': 'hi'}))
    runner.adapters[Platform.MSGRAPH_WEBHOOK] = msgraph
    runner._wire_adapter_handlers(msgraph)
    woken = []
    monkeypatch.setattr(authority, '_schedule', lambda ref: woken.append(ref.session_id))

    def fill(session_id, principal_id, prefix):
        for n in range(ADMISSION_QUEUE_MAX):
            authority.persistence.admissions.admit(epoch=authority.epoch, principal_id=principal_id,
                session_id=session_id, request_id=f'{prefix}-{n}', payload={'text': f'{prefix}-{n}'})

    async def refused_and_woken(session_id, admission):
        with pytest.raises(AuthorityRefusal) as exc:
            await admission
        assert exc.value.reason == 'queue_full'
        assert session_id in woken

    try:
        # Automation (Bot Chats, cron/route wakes, heartbeats, plugin injections).
        actor = SessionActor('uid:1000', 'default', frozenset({
            'session:create', 'session:submit', 'session:read', 'session:control'}), 'local')
        auto_ref = create_local_session(authority, actor, {'source': 'cli'})
        auto_live = authority.sessions[auto_ref.session_id]
        entry = runner.session_store.lookup_by_session_key(auto_live.route)
        fill(auto_ref.session_id, actor.subject, 'auto')
        auto_event = MessageEvent(text='overflow', message_type=MessageType.TEXT, source=auto_live.source,
            internal=True, message_id='auto-overflow',
            metadata={'gateway_session_key': auto_live.route, 'gateway_session_id': entry.session_id})
        await refused_and_woken(auto_ref.session_id, authority.admit_automation(
            runner._adapter_for_source(auto_live.source), auto_event, 'auto-overflow'))

        # API server turns (/v1/chat/completions, /v1/responses, /v1/runs).
        api_ref = bind_api_session(authority, 'api-s1')
        fill(api_ref.session_id, 'api', 'api')
        await refused_and_woken(api_ref.session_id, admit_api_turn_async(
            api, session_id=api_ref.session_id, user_message='overflow', conversation_history=[]))

        # Microsoft Graph webhook notifications.
        graph_source = msgraph.build_source(chat_id='users/owned/messages', chat_type='dm', user_id='graph')
        graph_ref = authority.register(graph_source)
        fill(graph_ref.session_id, 'msgraph:' + authority.sessions[graph_ref.session_id].route, 'graph')
        await refused_and_woken(graph_ref.session_id, msgraph._admit_notification(MessageEvent(
            text='overflow', message_type=MessageType.TEXT, source=graph_source, internal=True,
            message_id='graph-overflow')))
    finally:
        authority.persistence.close()
