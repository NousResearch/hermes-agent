"""Diagnostic-only metadata survives the canonical FIFO, without inference."""
from types import SimpleNamespace

import pytest

from gateway.config import GatewayConfig, Platform, PlatformConfig
from gateway.platforms.event import MessageEvent
from gateway.run import GatewayRunner
from gateway.session_authority import SessionAuthority, admission_row, initialize_session_authority
from gateway.session_contract import SessionActor
from persistence.core.errors import AuthorityRefusal


async def _authority(tmp_path, monkeypatch):
    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    monkeypatch.setattr(SessionAuthority, '_schedule', lambda self, ref: None)
    monkeypatch.setattr('gateway.session_bot._watch_reply', lambda *args: None)
    runner = GatewayRunner(GatewayConfig(sessions_dir=tmp_path / 'sessions'))
    authority = await initialize_session_authority(runner, profile_id='default', instance_id='category-fixture')
    return runner, authority


def test_live_delivery_forwards_diagnostic_category(tmp_path, monkeypatch):
    from bots import live_delivery as live
    calls = []
    monkeypatch.setattr(live, 'authority_delivery', lambda home, params: calls.append(params) or {})
    owner = dict(profile_home=str(tmp_path), session_id='bot', canonical=True,
                 lease_id='fixture', live_session_id='bot')
    live.deliver_to_live_owner(tmp_path, owner, 'warning', notification_category='diagnostic')
    assert calls[0]['notification_category'] == 'diagnostic'


@pytest.mark.asyncio
@pytest.mark.parametrize('category', ['result', 'diagnostic'])
async def test_bot_category_is_committed_restored_and_part_of_retry_identity(tmp_path, monkeypatch, category):
    from gateway.session_bot import deliver
    from gateway.session_local import create_local_session
    from gateway.session_local_title import title_new_session
    from gateway.session_automation import restore_local_automation
    _runner, authority = await _authority(tmp_path, monkeypatch)
    actor = SessionActor('test-owner', 'default', frozenset({'session:create', 'session:submit', 'session:read'}), 'fixture')
    try:
        ref = create_local_session(authority, actor, dict(request_id='bot', source='gui', model='fixture', toolsets=[]))
        title_new_session(authority, ref, 'Bot Chat')
        connection = SimpleNamespace(authority=authority, actor=actor)
        params = dict(id='a' * 32, profile='default', message='notice', notification_category=category)
        first = await deliver(connection, params)
        retry = await deliver(connection, params)
        assert first['admission_id'] == retry['admission_id']
        # Poll the owner's local projection, then explicitly retry its immutable envelope.
        from bots import live_delivery as live
        monkeypatch.setattr(live, 'authority_delivery', lambda *a: pytest.fail('receipt poll opened RPC'))
        replay = live.read_delivery_result(tmp_path, params['id'])
        assert replay is not None
        assert replay.get('notification_category', 'result') == category
        repeated = dict(id=replay['delivery_id'], profile='default', message=replay['message'],
                        notification_category=replay.get('notification_category', 'result'))
        assert (await deliver(connection, repeated))['admission_id'] == first['admission_id']
        row = admission_row(authority.persistence.admissions.get(admission_id=first['admission_id']))
        assert row is not None
        descriptor = row['payload']['local_automation_v1']
        restored = restore_local_automation(authority, ref, row)
        if category == 'diagnostic':
            assert descriptor['notification_category'] == 'diagnostic'
            assert restored.metadata['notification_category'] == 'diagnostic'
        else:
            assert 'notification_category' not in descriptor
            assert 'notification_category' not in restored.metadata
            # Omitted default retains the old request fingerprint.
            assert (await deliver(connection, {k: v for k, v in params.items() if k != 'notification_category'}))['admission_id'] == first['admission_id']
        with pytest.raises(AuthorityRefusal, match='admission_conflict'):
            await deliver(connection, {**params, 'notification_category': 'result' if category == 'diagnostic' else 'diagnostic'})
        assert len(authority.persistence.admissions.list(session_id=ref.session_id, pending_only=False)) == 1
    finally:
        authority.runner.session_store.close_all_db_handles()


@pytest.mark.asyncio
@pytest.mark.parametrize('category', [None, [], {}, 'other'])
async def test_bot_invalid_category_refuses_before_admission(tmp_path, monkeypatch, category):
    from gateway.session_bot import deliver
    _runner, authority = await _authority(tmp_path, monkeypatch)
    actor = SessionActor('test-owner', 'default', frozenset({'session:submit'}), 'fixture')
    try:
        with pytest.raises(AuthorityRefusal, match='invalid_params'):
            await deliver(SimpleNamespace(authority=authority, actor=actor),
                          dict(id='a' * 32, profile='default', message='notice', notification_category=category))
        assert authority.persistence.sessions.get_by_title('Bot Chat') is None
    finally:
        authority.runner.session_store.close_all_db_handles()


@pytest.mark.asyncio
async def test_display_kind_is_a_closed_producer_set(tmp_path, monkeypatch):
    """Only gateway-produced notice kinds ride an automation admission; anything else refuses."""
    from gateway.response_filters import display_kind_for_event, display_metadata_for_event
    from gateway.session_automation import automation_display_metadata
    trusted = {'display_kind': 'process_complete', 'display_text': 'Background Process Finished: true'}
    assert automation_display_metadata(trusted) == trusted
    event = MessageEvent(text='notice', internal=True, metadata=dict(trusted))
    assert display_kind_for_event(event) == 'process_complete'
    assert display_metadata_for_event(event) == {'display_text': trusted['display_text']}
    assert display_kind_for_event(MessageEvent(text='x', metadata=dict(trusted))) is None
    for bad in ({'display_kind': 'hidden', 'display_text': 'x'}, {'display_kind': 'process_complete'},
                {'display_text': 'x'}, {'display_kind': 'process_complete', 'display_text': ''},
                {'display_kind': 'process_complete', 'display_text': 'x' * 2001}):
        with pytest.raises(AuthorityRefusal, match='invalid_params'):
            automation_display_metadata(bad)


@pytest.mark.asyncio
@pytest.mark.parametrize('category', ['result', 'diagnostic'])
async def test_native_automation_category_roundtrip(tmp_path, monkeypatch, category):
    from gateway.session_ingress_context import native_callback, register_transport_home
    from gateway.session_envelope import restore_native
    from plugins.platforms.discord.adapter import DiscordAdapter
    runner, authority = await _authority(tmp_path, monkeypatch)
    adapter = DiscordAdapter(PlatformConfig(enabled=True, token='fixture-token', typing_indicator=False))
    runner.adapters = {Platform.DISCORD: adapter}
    runner._wire_adapter_handlers(adapter)
    register_transport_home(runner, None, tmp_path)
    monkeypatch.setenv('DISCORD_ALLOWED_USERS', '42')
    source = adapter.build_source(chat_id='42', chat_type='dm', user_id='42')
    human = MessageEvent(text='human', source=source, message_id='human')
    try:
        with native_callback(runner, human, tmp_path):
            await authority.admit_native(human)
        route = runner.session_store._generate_session_key(source)
        sid = runner.session_store.peek_session_id(route)
        event = MessageEvent(text='notice', source=source, internal=True,
            metadata={'gateway_session_key': route, 'gateway_session_id': sid, 'notification_category': category,
                      'notification_origin': 'process_registry_synthetic',
                      'original_trigger_message_id': 'producer-context'})
        receipt = await authority.admit_automation(adapter, event, 'notice')
        row = admission_row(authority.persistence.admissions.get(admission_id=receipt.admission_id))
        assert row is not None
        descriptor = row['payload']['native_text_v1']['automation']
        restored = restore_native(row['payload'], runner)
        assert restored.internal
        assert descriptor.get('notification_category', 'result') == category
        assert restored.metadata.get('notification_category', 'result') == category
        assert 'notification_origin' not in descriptor
        assert 'original_trigger_message_id' not in descriptor
        if category == 'result':
            assert 'notification_category' not in descriptor
            event.metadata.pop('notification_category')
            assert (await authority.admit_automation(adapter, event, 'notice')).admission_id == receipt.admission_id
    finally:
        authority.runner.session_store.close_all_db_handles()


_SOURCE = dict(chat_id='42', chat_type='dm', user_id='42', user_name='human')


async def _native_owner(tmp_path, monkeypatch, human_message_id, fields=_SOURCE, **config):
    from gateway.session_ingress_context import native_callback, register_transport_home
    from plugins.platforms.discord.adapter import DiscordAdapter
    runner, authority = await _authority(tmp_path, monkeypatch)
    vars(runner.session_store.config).update(config)
    adapter = DiscordAdapter(PlatformConfig(enabled=True, token='***', typing_indicator=False))
    runner.adapters = {Platform.DISCORD: adapter}
    runner._wire_adapter_handlers(adapter)
    register_transport_home(runner, None, tmp_path)
    monkeypatch.setenv('DISCORD_ALLOWED_USERS', '42')
    source = adapter.build_source(**fields)
    # The committed human turn keeps its platform reply anchor on the source.
    human = MessageEvent(text='human', source=adapter.build_source(**fields, message_id=human_message_id),
                         message_id=human_message_id)
    with native_callback(runner, human, tmp_path):
        await authority.admit_native(human)
    route = runner.session_store._generate_session_key(source)
    metadata = {'gateway_session_key': route, 'gateway_session_id': runner.session_store.peek_session_id(route)}
    return runner, authority, adapter, source, metadata


@pytest.mark.asyncio
async def test_native_completion_wake_admits_when_source_differs_only_by_message_id(tmp_path, monkeypatch):
    """A synthetic wake clears ``message_id`` (#52694/#123097) while the committed human
    envelope keeps it; the admission must still match the route and drop the stale anchor."""
    from gateway.session_envelope import restore_native
    runner, authority, adapter, source, metadata = await _native_owner(tmp_path, monkeypatch, 'human-1')
    try:
        assert source.message_id is None
        event = MessageEvent(text='notice', source=source, internal=True, metadata=dict(metadata))
        receipt = await authority.admit_automation(adapter, event, 'notice')
        row = admission_row(authority.persistence.admissions.get(admission_id=receipt.admission_id))
        assert row is not None
        envelope = row['payload']['native_text_v1']
        assert 'message_id' not in envelope['source']
        assert restore_native(row['payload'], runner).source.message_id is None
        assert (await authority.admit_automation(adapter, event, 'notice')).admission_id == receipt.admission_id
        owner = authority.logical_owner(metadata['gateway_session_id'])
        automation = [r for r in authority.persistence.admissions.list(session_id=owner, pending_only=False)
                      if (r.payload.get('native_text_v1') or {}).get('automation')]
        assert len(automation) == 1
    finally:
        authority.runner.session_store.close_all_db_handles()


@pytest.mark.asyncio
async def test_native_completion_wake_refuses_another_route(tmp_path, monkeypatch):
    _runner, authority, adapter, _source, metadata = await _native_owner(tmp_path, monkeypatch, 'human-1')
    try:
        drifted = adapter.build_source(**_SOURCE, thread_id='7')
        event = MessageEvent(text='notice', source=drifted, internal=True, metadata=dict(metadata))
        with pytest.raises(AuthorityRefusal, match='admission_conflict'):
            await authority.admit_automation(adapter, event, 'notice')
    finally:
        authority.runner.session_store.close_all_db_handles()


@pytest.mark.asyncio
async def test_native_completion_wake_refuses_another_adapter(tmp_path, monkeypatch):
    from plugins.platforms.discord.adapter import DiscordAdapter
    _runner, authority, _adapter, source, metadata = await _native_owner(tmp_path, monkeypatch, 'human-1')
    try:
        stranger = DiscordAdapter(PlatformConfig(enabled=True, token='***', typing_indicator=False))
        event = MessageEvent(text='notice', source=source, internal=True, metadata=dict(metadata))
        with pytest.raises(AuthorityRefusal, match='admission_conflict'):
            await authority.admit_automation(stranger, event, 'notice')
    finally:
        authority.runner.session_store.close_all_db_handles()


@pytest.mark.asyncio
async def test_refused_watch_wake_logs_the_refusal_code(tmp_path, monkeypatch, caplog):
    """A refused wake used to requeue silently; the refusal code is what diagnoses it (#138940)."""
    import logging
    from gateway.session_identity import replace_source
    from gateway.wake import WakeNotAccepted
    runner, authority, _adapter, source, metadata = await _native_owner(tmp_path, monkeypatch, 'human')
    try:
        route = metadata['gateway_session_key']
        # Point the routing entry at another thread: the wake's source no longer names its route.
        runner.session_store._entries[route].origin = replace_source(source, thread_id='7')
        evt = {'type': 'completion', 'session_id': 'proc_x', 'session_key': route, 'platform': 'discord',
               'chat_id': '42', 'chat_type': 'dm', 'exit_code': 0, 'output': 'done', 'started_at': 1.0,
               'parent_session_id': metadata['gateway_session_id']}
        with caplog.at_level(logging.WARNING, logger='gateway.run'):
            with pytest.raises(WakeNotAccepted):
                await runner._inject_watch_notification('[done]', evt, raise_not_accepted=True)
        assert [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING
                and 'not admitted' in r.getMessage()] == [
            'Watch notification not admitted for discord chat=42: admission_conflict']
    finally:
        authority.runner.session_store.close_all_db_handles()


def test_presentation_is_declared_by_the_producer_not_the_trust_flag():
    """A generic internal row is a notice only when its producer declared a background result (the
    turn origin it named, or its admission identity); any other trusted internal event is a person's."""
    from gateway.response_filters import display_kind_for_event, persisted_user_metadata_for_event
    wake = MessageEvent(text='[kanban] Task t_1 completed.', internal=True, metadata={})
    wake.set_turn_origin('kanban_wake')
    cron = MessageEvent(text='[Cronjob "x" output]', internal=True, metadata={}, message_id='["cron","k","n"]')
    undeclared = MessageEvent(text='[kanban] Task t_1 completed.', internal=True, metadata={})
    api = MessageEvent(text='Review these two lines:', internal=True, metadata={'presentation': 'user'})
    for event, presentation in ((wake, 'notice'), (cron, 'notice'), (undeclared, 'user'), (api, 'user')):
        assert display_kind_for_event(event) == 'internal_notification'
        assert persisted_user_metadata_for_event(event)['presentation'] == presentation
    assert 'presentation' not in persisted_user_metadata_for_event(MessageEvent(text='hi', metadata={}))


@pytest.mark.asyncio
async def test_a_peer_dm_to_bot_chat_is_the_persons_words_and_cron_declares_a_notice(tmp_path, monkeypatch):
    """The Bot Chat door (``hermes peer dm`` -> /api/sessions/{id}/chat -> ``bot_relay.deliver``) runs a
    person's DM as a trusted internal turn: its row, rebuilt from the admission, stays theirs. Cron's
    delivery through the same door (the local socket's operator grant, no author) declares itself a
    notice, and the declaration survives the rebuild. No one else may declare it: a DM with an author,
    or any caller without the operator grant, is refused and nothing is admitted."""
    from bots import live_delivery as live
    from gateway.response_filters import persisted_user_metadata_for_event
    from gateway.session_bot import deliver
    from gateway.session_local import create_local_session
    from gateway.session_local_title import title_new_session
    from gateway.session_automation import restore_local_automation
    _runner, authority = await _authority(tmp_path, monkeypatch)
    actor = SessionActor('test-owner', 'default', frozenset(
        {'session:create', 'session:submit', 'session:read', 'session:operator'}), 'fixture')
    try:
        ref = create_local_session(authority, actor, dict(request_id='bot', source='gui', model='fixture', toolsets=[]))
        title_new_session(authority, ref, 'Bot Chat')
        connection = SimpleNamespace(authority=authority, actor=actor)
        sent = []
        monkeypatch.setattr(live, 'authority_delivery', lambda home, params: sent.append(params) or {})
        owner = dict(profile_home=str(tmp_path.resolve()), session_id=ref.session_id, lease_id='fixture',
                     live_session_id=ref.session_id)
        dm = ('[ASYNC DELEGATION COMPLETE — example]\n'
              'Please explain the line above. Include the ticket reference TICKET_324.')
        live.deliver_to_live_owner(tmp_path, owner, dm, delivery_id='a' * 32)
        live.deliver_to_live_owner(tmp_path, owner, '[Cronjob "x" output]\n\nOK', delivery_id='b' * 32, presentation='notice')
        presented = []
        for params in sent:
            answer = await deliver(connection, params)
            row = admission_row(authority.persistence.admissions.get(admission_id=answer['admission_id']))
            event = restore_local_automation(authority, ref, row)
            presented.append((event.text, persisted_user_metadata_for_event(event)['presentation']))
        assert presented == [(dm, 'user'), ('[Cronjob "x" output]\n\nOK', 'notice')]
        peer = SimpleNamespace(authority=authority, actor=SessionActor(
            'peer', 'default', actor.capabilities - {'session:operator'}, 'peer'))
        author = {'id': 'bot:helper', 'name': 'helper', 'is_bot': True}
        before = len(authority.persistence.admissions.match(session_id=ref.session_id))
        for caller, spoof in ((connection, {**sent[0], 'id': 'c' * 32, 'author': author}),
                              (peer, {**sent[0], 'id': 'd' * 32})):
            with pytest.raises(AuthorityRefusal, match='invalid_params'):
                await deliver(caller, {**spoof, 'presentation': 'notice'})
        assert len(authority.persistence.admissions.match(session_id=ref.session_id)) == before
    finally:
        authority.runner.session_store.close_all_db_handles()


@pytest.mark.parametrize('kind,checkpoint', [
    ('kanban', False), ('kanban', True), ('delegation', True), ('cron_run', True), ('diagnostic', True),
])
def test_fifo_wake_after_restore_reaches_only_the_intended_turn(tmp_path, monkeypatch, kind, checkpoint):
    import asyncio
    from gateway.response_filters import display_kind_for_event, persisted_user_metadata_for_event
    from gateway.run_notifications import _watch_notification_metadata
    from gateway.session_automation import admit_route_wake, producer_identity
    from gateway.session_envelope import restore_native
    from tests.agent.test_astra_oauth_native_compaction import (
        _checkpoint_history, _native_codex_agent, _offline_responses,
    )

    async def roundtrip():
        runner, authority, adapter, source, pins = await _native_owner(tmp_path, monkeypatch, 'human-1')
        try:
            if kind == 'kanban':
                assert await admit_route_wake(runner, adapter, source, 'CURRENT_EVENT', 'kanban-wake')
            else:
                producer = dict(type='async_delegation', role=kind, delegation_id='fixture',
                                task_failure_notice=kind == 'diagnostic')
                event = MessageEvent(text='CURRENT_EVENT', internal=True, source=source,
                                     metadata={**pins, **_watch_notification_metadata(producer, source)})
                await authority.admit_automation(adapter, event, producer_identity(runner, producer))
            owner = authority.logical_owner(pins['gateway_session_id'])
            row, = [r for r in authority.persistence.admissions.list(session_id=owner, pending_only=False)
                    if (r.payload.get('native_text_v1') or {}).get('automation')]
            return restore_native(row.payload, runner)
        finally:
            runner.session_store.close_all_db_handles()

    restored = asyncio.run(roundtrip())
    agent = _native_codex_agent('gpt-6.3-astra', tmp_path, monkeypatch)
    requests = _offline_responses(monkeypatch)
    rows = _checkpoint_history(agent.model)
    if not checkpoint:
        rows[-1].pop('codex_reasoning_items')
    result = agent.run_conversation(restored.text, conversation_history=rows,
                                    persist_user_display_kind=display_kind_for_event(restored),
                                    persist_user_display_metadata=persisted_user_metadata_for_event(restored))
    if kind in ('diagnostic', 'cron_run'):
        assert result['api_calls'] == 0 and not requests
    else:
        assert result['final_response'] == 'OK' and len(requests) == 1
        wire = requests[0]['input']
        assert (wire[0].get('type') == 'compaction') is checkpoint
        assert str(wire).count('CURRENT_EVENT') == 1
