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


@pytest.mark.asyncio
async def test_process_heartbeat_tick_persists_hidden_and_stays_silenceable(tmp_path, monkeypatch):
    """Gateway-hosted local sessions persist background-process heartbeat ticks as hidden notices
    (matching CLI and TUI, #178657) on both in-process and managed-worker paths while preserving
    the CLI receipt card and quiet-turn silence."""
    import json
    from agent.completion_notices.rendering import HEARTBEAT_DISPLAY_KIND
    from gateway.reply_delivery import managed_reply_kwargs, settle_managed_reply
    from gateway.response_filters import (
        display_kind_for_event, persisted_user_metadata_for_event, silence_allowed)
    from gateway.run_notifications import _watch_notification_metadata
    from gateway.session_automation import admission_display, admit_process_notice, restore_local_automation
    from gateway.session_local import create_local_session
    from gateway.session_managed_worker import _automation_kind, worker_turn_scope
    runner, authority = await _authority(tmp_path, monkeypatch)
    actor = SessionActor('test-owner', 'default', frozenset({'session:create', 'session:submit', 'session:read'}), 'fixture')
    try:
        ref = create_local_session(authority, actor, dict(request_id='hb-local', source='gui', model='fixture', toolsets=[]))
        live = authority.sessions[ref.session_id]
        evt = {'type': 'heartbeat', 'session_id': 'proc_hb1', 'event_id': 'hb-evt-1', 'session_key': live.route,
               'parent_session_id': ref.session_id, 'command': 'sleep 300', 'output': 'still working',
               'heartbeat_count': 1, 'elapsed_seconds': 125, 'heartbeat_interval': 60}
        metadata = _watch_notification_metadata(evt, live.source)
        event = MessageEvent(text='[Background process proc_hb1 heartbeat #1]', source=live.source,
                             internal=True, reply_expected=False, metadata=metadata)
        event.set_turn_origin('process_notification')
        adapter = runner._adapter_for_source(live.source)
        receipt = await admit_process_notice(runner, authority, adapter, event, evt)
        row = admission_row(authority.persistence.admissions.get(admission_id=receipt.admission_id))
        # In-process restoration path
        restored = restore_local_automation(authority, ref, row)
        assert display_kind_for_event(restored) == HEARTBEAT_DISPLAY_KIND == 'hidden'
        assert persisted_user_metadata_for_event(restored)['presentation'] == 'notice'
        assert restored.reply_expected is False
        assert silence_allowed(display_kind_for_event(restored), restored.reply_expected) is True
        assert admission_display(row['payload'])['display_text']
        # Managed-worker bootstrap and settlement path
        kind = _automation_kind(row)
        assert kind == HEARTBEAT_DISPLAY_KIND == 'hidden'
        frame = {
            'route': live.route,
            'scope': {'execution_id': f'admission-worker:{receipt.admission_id}'},
            'policy': {'request_json': json.dumps({
                'turn_v1': {'automation_kind': kind, 'finite': False, 'unattended': False, 'yolo': False},
            })},
        }
        with worker_turn_scope(frame):
            kwargs = managed_reply_kwargs(frame)
        assert kwargs['persist_user_display_kind'] == 'hidden'
        assert kwargs['persist_user_display_metadata'] == {'presentation': 'notice', 'reply_expected': False}
        result = {'final_response': 'NO_REPLY', 'completed': True}
        assert settle_managed_reply(authority.persistence, result, kind, session_id=ref.session_id) == ''
        assert result['silenced'] is True
    finally:
        authority.runner.session_store.close_all_db_handles()


@pytest.mark.asyncio
async def test_a_quiet_heartbeat_in_a_messaging_chat_sends_no_warning(tmp_path, monkeypatch):
    """A tick answered with silence stays quiet on Discord and Telegram: its stored row still says that
    nobody waits for a reply, also when it runs together with another tick."""
    from gateway.response_filters import display_kind_for_event
    from gateway.session_envelope import restore_native
    from gateway.session_queue_batch import compile_claim
    runner, authority, _adapter, _source, metadata = await _native_owner(tmp_path, monkeypatch, 'human-1')
    try:
        rows = []
        for n in (1, 2):
            evt = {'type': 'heartbeat', 'session_id': f'proc_{n}', 'event_id': f'tick-{n}', 'platform': 'discord',
                   'session_key': metadata['gateway_session_key'], 'chat_id': '42', 'chat_type': 'dm', 'user_id': '42',
                   'parent_session_id': metadata['gateway_session_id'], 'command': 'sleep 300', 'output': 'working',
                   'heartbeat_count': 1, 'elapsed_seconds': 65, 'heartbeat_interval': 60}
            await runner._inject_watch_notification('[still running]', evt, raise_not_accepted=True)
            owner = authority.logical_owner(metadata['gateway_session_id'])
            rows.append(admission_row(authority.persistence.admissions.list(session_id=owner)[-1]))
        for row in (rows[0], compile_claim(dict(rows[0]), rows)):
            restored = restore_native(row['payload'], runner)
            assert display_kind_for_event(restored) == 'hidden'
            assert runner._silence_allowed_for_source(
                restored.source, 'hidden', restored.reply_expected, {'completed': True}) is True
    finally:
        authority.runner.session_store.close_all_db_handles()


@pytest.mark.asyncio
async def test_heartbeat_batched_with_completion_does_not_hide_batch(tmp_path, monkeypatch):
    """If a background-process heartbeat tick is coalesced with a non-heartbeat automation event
    in a single claim batch, the merged batch must not be hidden as a pure heartbeat wake."""
    from gateway.response_filters import display_kind_for_event
    from gateway.run_notifications import _watch_notification_metadata
    from gateway.session_automation import admit_process_notice, restore_local_automation
    from gateway.session_local import create_local_session
    from gateway.session_managed_worker import _automation_kind
    from gateway.session_queue_batch import compile_claim
    runner, authority = await _authority(tmp_path, monkeypatch)
    actor = SessionActor('test-owner', 'default', frozenset({'session:create', 'session:submit', 'session:read'}), 'fixture')
    try:
        ref = create_local_session(authority, actor, dict(request_id='hb-batch', source='gui', model='fixture', toolsets=[]))
        live = authority.sessions[ref.session_id]
        adapter = runner._adapter_for_source(live.source)
        hb_evt = {'type': 'heartbeat', 'session_id': 'proc_hb2', 'event_id': 'hb-evt-2', 'session_key': live.route,
                  'parent_session_id': ref.session_id, 'command': 'sleep 300', 'output': 'still working',
                  'heartbeat_count': 1, 'elapsed_seconds': 65, 'heartbeat_interval': 60}
        hb_event = MessageEvent(text='[Background process proc_hb2 heartbeat #1]', source=live.source,
                                internal=True, reply_expected=False,
                                metadata=_watch_notification_metadata(hb_evt, live.source))
        hb_event.set_turn_origin('process_notification')
        comp_evt = {'type': 'completion', 'session_id': 'proc_done', 'started_at': 12345.0, 'session_key': live.route,
                    'parent_session_id': ref.session_id, 'command': 'echo ok', 'exit_code': 0, 'output': 'ok'}
        comp_event = MessageEvent(text='[Background process proc_done finished]', source=live.source,
                                  internal=True, metadata=_watch_notification_metadata(comp_evt, live.source))
        comp_event.set_turn_origin('process_notification')
        r1 = await admit_process_notice(runner, authority, adapter, hb_event, hb_evt)
        r2 = await admit_process_notice(runner, authority, adapter, comp_event, comp_evt)
        row1 = admission_row(authority.persistence.admissions.get(admission_id=r1.admission_id))
        row2 = admission_row(authority.persistence.admissions.get(admission_id=r2.admission_id))
        merged = compile_claim(row1, [row1, row2])
        restored = restore_local_automation(authority, ref, merged)
        assert display_kind_for_event(restored) == 'internal_notification'
        assert _automation_kind(merged) == 'internal_notification'
        assert restored.reply_expected is None
    finally:
        authority.runner.session_store.close_all_db_handles()


def test_hidden_heartbeat_notice_allows_quiet_empty_exit_and_safe_continuation():
    """A hidden heartbeat notice qualifies as producer bookkeeping for both quiet empty-exit and
    safe continuation, while a human-submitted hidden widget intent does not."""
    from agent.turn_empty_response import _notification_turn_without_tool_round
    from session_rules.safe_continuation import ContinuationReason, _scan_turn
    hb_row = {'role': 'user', 'content': '[Background process proc_1 heartbeat #1]',
              'display_kind': 'hidden', 'display_metadata': {'presentation': 'notice'}}
    widget_row = {'role': 'user', 'content': 'hidden widget intent', 'display_kind': 'hidden'}
    assert _notification_turn_without_tool_round([hb_row]) is True
    assert _notification_turn_without_tool_round([widget_row]) is False
    opener = {'role': 'user', 'content': 'run it'}
    assert _scan_turn([opener, hb_row])[0] is ContinuationReason.NO_VERIFIED_TOOL_RESULT
    assert _scan_turn([opener, widget_row])[0] is ContinuationReason.UNEXPECTED_USER_ROW


@pytest.mark.asyncio
async def test_scheduled_session_heartbeat_stays_internal_notification(tmp_path, monkeypatch):
    """A 4-part scheduled ``/heartbeat`` wake must stay ``internal_notification`` rather than being
    hidden like a 3-part background-process liveness tick."""
    import json
    from gateway.response_filters import display_kind_for_event, persisted_user_metadata_for_event
    from gateway.session_automation import restore_local_automation
    from gateway.session_local import create_local_session
    from gateway.session_managed_worker import _automation_kind
    from session_rules.display_kinds import is_process_heartbeat_identities
    runner, authority = await _authority(tmp_path, monkeypatch)
    actor = SessionActor('test-owner', 'default', frozenset({'session:create', 'session:submit', 'session:read'}), 'fixture')
    try:
        ref = create_local_session(authority, actor, dict(request_id='sched-hb', source='gui', model='fixture', toolsets=[]))
        live = authority.sessions[ref.session_id]
        identity = json.dumps(['heartbeat', ref.session_id, 1700000000.0, 1], separators=(',', ':'))
        assert is_process_heartbeat_identities([identity]) is False
        event = MessageEvent(text='check status', source=live.source, internal=True, message_id=identity,
                             metadata={'gateway_session_key': live.route, 'gateway_session_id': ref.session_id})
        event._heartbeat_session_id = ref.session_id
        assert display_kind_for_event(event) == 'internal_notification'
        assert persisted_user_metadata_for_event(event)['presentation'] == 'notice'
        adapter = runner._adapter_for_source(live.source)
        receipt = await authority.admit_automation(adapter, event, identity)
        row = admission_row(authority.persistence.admissions.get(admission_id=receipt.admission_id))
        restored = restore_local_automation(authority, ref, row)
        assert display_kind_for_event(restored) == 'internal_notification'
        assert restored.reply_expected is None
        assert _automation_kind(row) == 'internal_notification'
    finally:
        authority.runner.session_store.close_all_db_handles()
