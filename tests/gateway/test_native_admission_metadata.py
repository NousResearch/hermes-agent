"""Native admission keeps main's inbound contract: real adapter events run a turn (N78-N80)."""
import ast
from contextlib import nullcontext
from dataclasses import replace
from datetime import timedelta
import json
from pathlib import Path

import pytest

from gateway.config import GatewayConfig, Platform, PlatformConfig
from gateway.platforms.base import SendResult
from gateway.platforms.event import MessageEvent
from gateway.run import GatewayRunner
from gateway.session_authority import initialize_session_authority
from gateway.session_envelope import prepare_native, restore_native, snapshot_native
from gateway.session_ingress_context import native_callback, register_transport_home
from gateway.session_ingress_media import native_inputs_root
from gateway.session_results import execution_result
from persistence.core.errors import AuthorityRefusal
from tests.waiting import async_wait_until
from persistence_assembly import close_stores_under

REPO = Path(__file__).resolve().parents[2]
CHAT = '15551234567@s.whatsapp.net'
VCARD = 'BEGIN:VCARD\nPHOTO;BASE64:' + 'A' * 20000 + '\nEND:VCARD'
# (bridge payload overrides, expected turn text, expected restored metadata)
BRIDGE_SHAPES = [
    ({'body': 'hello', 'nativeType': 'conversation'}, 'hello', {'whatsapp_native_type': 'conversation'}),
    ({'body': 'quoted', 'nativeType': 'extendedTextMessage'}, 'quoted',
     {'whatsapp_native_type': 'extendedTextMessage'}),
    ({'body': '/tmp/report.csv is broken', 'nativeType': 'conversation'}, '/tmp/report.csv is broken',
     {'whatsapp_native_type': 'conversation'}),
    ({'body': '📍 here', 'mediaType': 'location', 'nativeType': 'locationMessage',
      'nativeMetadata': {'location': {'latitude': 1.5, 'longitude': 2.5, 'live': False}}}, '📍 here',
     {'whatsapp_native_type': 'locationMessage',
      'whatsapp_native': {'location': {'latitude': 1.5, 'longitude': 2.5, 'live': False}}}),
    ({'body': '👍', 'mediaType': 'reaction', 'nativeType': 'reactionMessage',
      'nativeMetadata': {'reaction': {'text': '👍', 'messageId': 'x', 'remoteJid': '1', 'participant': ''}}}, '👍',
     {'whatsapp_native_type': 'reactionMessage',
      'whatsapp_native': {'reaction': {'text': '👍', 'messageId': 'x', 'remoteJid': '1', 'participant': ''}}}),
    ({'body': 'Poll: lunch?', 'mediaType': 'poll', 'nativeType': 'pollCreationMessage',
      'nativeMetadata': {'poll': {'question': 'lunch?', 'options': ['a', 'b'], 'selectableCount': 1}}},
     'Poll: lunch?', {'whatsapp_native_type': 'pollCreationMessage',
                      'whatsapp_native': {'poll': {'question': 'lunch?', 'options': ['a', 'b'],
                                                   'selectableCount': 1}}}),
    # A vCard with a photo exceeds the bound: the bulky native block is dropped, the turn still runs.
    ({'body': 'Contact: Ann', 'mediaType': 'contact', 'nativeType': 'contactMessage',
      'nativeMetadata': {'contact': {'displayName': 'Ann', 'vcard': VCARD}}}, 'Contact: Ann',
     {'whatsapp_native_type': 'contactMessage'}),
    # WHATSAPP_FORWARD_OWNER_MESSAGES owner forward: main runs it as a turn, so does the owner.
    ({'body': 'owner typed', 'nativeType': 'conversation', 'fromOwner': True}, '[owner reply] owner typed',
     {'whatsapp_native_type': 'conversation', 'whatsapp_from_owner': True}),
]


@pytest.mark.asyncio
async def test_real_whatsapp_bridge_events_run_a_turn_through_native_admission(tmp_path, monkeypatch):
    from plugins.platforms.whatsapp.adapter import WhatsAppAdapter
    monkeypatch.setenv('WHATSAPP_ALLOWED_USERS', '15551234567')
    runner = GatewayRunner(GatewayConfig(sessions_dir=tmp_path / 'sessions'))
    adapter = WhatsAppAdapter(PlatformConfig(enabled=True, extra={
        'text_batch_delay_seconds': 0, 'session_path': str(tmp_path / 'wa')}))
    adapter.gateway_runner, runner.adapters = runner, {Platform.WHATSAPP: adapter}
    authority = await initialize_session_authority(runner, profile_id='default', instance_id='wa')
    runner._wire_adapter_handlers(adapter)
    sent, turns = [], []

    async def send(chat_id, content, **_):
        sent.append(content)
        return SendResult(success=True, message_id='s')

    async def turn(event, *_args, **_kwargs):
        turns.append((event.text, event.metadata))
        execution_result.get()['result'] = {'final_response': 'ok', 'messages': []}
        return 'ok'

    monkeypatch.setattr(adapter, 'send', send)
    monkeypatch.setattr(runner, '_handle_message_with_agent', turn)
    try:
        for index, (shape, text, metadata) in enumerate(BRIDGE_SHAPES):
            event = await adapter._build_message_event(
                {'messageId': f'm{index}', 'chatId': CHAT, 'senderId': CHAT, **shape})
            adapter._enqueue_text_event(event)
            await async_wait_until(lambda: len(sent) > index and not adapter._background_tasks,
                                   timeout=20, what=f'reply to {shape["nativeType"]}')
            assert sent[index] == 'ok', sent
            assert turns[index] == (text, metadata), turns
    finally:
        close_stores_under(authority.persistence.scope.profile_dir)


@pytest.mark.asyncio
async def test_native_codec_closed_metadata_contract_and_reply_expected(tmp_path, monkeypatch):
    from plugins.platforms.whatsapp.adapter import WhatsAppAdapter
    monkeypatch.setenv('WHATSAPP_ALLOWED_USERS', '15551234567')
    runner = GatewayRunner(GatewayConfig(sessions_dir=tmp_path / 'sessions'))
    adapter = WhatsAppAdapter(PlatformConfig(enabled=True, extra={'session_path': str(tmp_path / 'wa')}))
    runner.adapters = {Platform.WHATSAPP: adapter}
    authority = await initialize_session_authority(runner, profile_id='default', instance_id='codec')
    try:
        event = MessageEvent(text='chatter', source=adapter.build_source(chat_id=CHAT, user_id=CHAT, chat_type='group'),
                             message_id='c1')
        # Slack-style silence policy survives the envelope (N80); unknown stays absent (old digest).
        assert 'reply_expected' not in snapshot_native(runner, event)['native_text_v1']['event']
        assert snapshot_native(runner, event)['native_text_v1']['event']['reply_to_context_explicit'] is True
        for value in (False, True):
            assert restore_native(snapshot_native(runner, replace(event, reply_expected=value))).reply_expected is value
        no_target = snapshot_native(runner, replace(event, reply_to_context_explicit=False))
        assert restore_native(no_target).reply_to_context_explicit is False
        refused = [{'whatsapp_native_type': 'x', 'internal': True}, {'gateway_session_id': 's'},
                   {'_authorization_profile_home': '/x'}, {'arbitrary': 1}, {'whatsapp_native_type': 'x' * 65},
                   {'reply_to_context_explicit': False},
                   {'whatsapp_native': {'gateway_session_id': 's'}}, {'whatsapp_from_owner': 'yes'},
                   {'whatsapp_native': {'poll': {1, 2}}}]
        for metadata in refused:
            with pytest.raises(AuthorityRefusal, match='invalid_params'):
                snapshot_native(runner, replace(event, metadata=metadata))
        for bad in (replace(event, reply_expected='no'), replace(event, reply_to_context_explicit=None),
                    replace(event, text='/new now')):
            with pytest.raises(AuthorityRefusal, match='invalid_params'):
                snapshot_native(runner, bad)
        # MSG-2: an adapter's absent media list (None) is no media at the envelope boundary, with the
        # same fingerprint as []; any other non-list still refuses.
        for name in ('media_urls', 'media_types', 'media_text_inlined'):
            assert snapshot_native(runner, replace(event, **{name: None})) == snapshot_native(runner, event)
            for bad in ('x', ('x',)):
                with pytest.raises(AuthorityRefusal, match='invalid_params'):
                    snapshot_native(runner, replace(event, **{name: bad}))
    finally:
        close_stores_under(authority.persistence.scope.profile_dir)
    # Closed producer matrix: no other adapter stamps MessageEvent.metadata on ordinary inbound,
    # so the WhatsApp keys above are the whole contract. A new producer must extend it here.
    producers = set()
    for path in [*REPO.glob('gateway/platforms/**/*.py'), *REPO.glob('plugins/platforms/**/*.py')]:
        for node in ast.walk(ast.parse(path.read_text(encoding='utf-8'))):
            if (isinstance(node, ast.Call) and getattr(node.func, 'id', getattr(node.func, 'attr', '')) == 'MessageEvent'
                    and any(k.arg == 'metadata' for k in node.keywords)):
                producers.add(path.relative_to(REPO).as_posix())
    assert producers == {'plugins/platforms/whatsapp/adapter.py'}, producers


@pytest.mark.asyncio
@pytest.mark.parametrize('binding', ['direct', 'normal', 'multiplex', 'pre-provenance'])
@pytest.mark.parametrize('explicit', [True, False], ids=['explicit', 'anchor'])
@pytest.mark.parametrize('target', ['target', None])
async def test_native_reply_context_retry_keeps_legacy_receipt_and_new_identity(
        tmp_path, monkeypatch, binding, explicit, target):
    from tests.gateway.test_command_bypass_active_session import _StubAdapter

    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    monkeypatch.setenv('TELEGRAM_ALLOWED_USERS', '42')
    (tmp_path / '.env').write_text('TELEGRAM_ALLOWED_USERS=42\n')
    config = GatewayConfig(multiplex_profiles=binding == 'multiplex', sessions_dir=tmp_path / 'sessions')
    if config.multiplex_profiles:
        config._runtime_profile_homes = (('default', tmp_path),)
    runner = GatewayRunner(config)
    adapter = _StubAdapter(PlatformConfig(enabled=True, token='fixture'), Platform.TELEGRAM)
    runner.adapters = {Platform.TELEGRAM: adapter}
    register_transport_home(runner, None, tmp_path)
    authority = await initialize_session_authority(runner, profile_id=str(tmp_path), instance_id='reply-context')
    monkeypatch.setattr(authority, '_schedule', lambda ref: None)
    source = adapter.build_source(chat_id='42', user_id='42')
    event = MessageEvent(text='same delivery', source=source, message_id='legacy-reply',
                         reply_to_message_id=target, reply_to_context_explicit=explicit)

    def callback(message):
        return nullcontext() if binding == 'direct' else native_callback(runner, message, tmp_path)

    async def admit(message):
        with callback(message):
            return await authority.admit_native(message)

    admissions = authority.persistence.admissions
    try:
        ref = authority.register(source)
        with callback(event):
            legacy = await prepare_native(runner, event)
        envelope = legacy['native_text_v1']
        assert ('provenance' in envelope) == (binding != 'direct')
        if binding == 'multiplex':
            assert 'transport_profile' in envelope['provenance']
        if binding == 'pre-provenance':
            del envelope['provenance']
        envelope['event'].pop('reply_to_context_explicit', None)
        restored = restore_native(legacy, runner)
        assert restored.reply_to_message_id == target
        assert restored.reply_to_context_explicit is (target is None)

        principal = 'messaging:' + json.dumps([source.profile, source.platform.value, source.chat_id,
                                              source.thread_id, source.user_id], separators=(',', ':'))
        old, _ = admissions.admit(epoch=authority.epoch, principal_id=principal, session_id=ref.session_id,
                                   request_id=event.message_id, payload=legacy)
        retry = replace(event, timestamp=event.timestamp + timedelta(seconds=30), channel_context='refetched')
        assert (await admit(retry)).admission_id == old.admission_id
        assert admissions.list(session_id=ref.session_id) == [old]

        with pytest.raises(AuthorityRefusal, match='admission_conflict') as error:
            await admit(replace(retry, reply_to_message_id='different target'))
        assert error.value.field == 'request_id'

        fresh = replace(event, message_id='new-reply')
        receipt = await admit(fresh)
        row = admissions.get(admission_id=receipt.admission_id)
        assert restore_native(row.payload, runner).reply_to_context_explicit is explicit
        assert (await admit(fresh)).admission_id == receipt.admission_id
        with pytest.raises(AuthorityRefusal, match='admission_conflict') as error:
            await admit(replace(fresh, reply_to_context_explicit=not explicit))
        assert error.value.field == 'request_id'
        assert admissions.list(session_id=ref.session_id) == [old, row]
    finally:
        runner.session_store.close_all_db_handles()
        close_stores_under(authority.persistence.scope.profile_dir)


@pytest.mark.asyncio
@pytest.mark.parametrize('explicit', [True, False], ids=['explicit', 'anchor'])
@pytest.mark.parametrize('recorded', [True, False], ids=['recorded-flag', 'legacy-flag'])
async def test_pre_provenance_media_retry_uses_committed_bytes(tmp_path, monkeypatch, explicit, recorded):
    from tests.gateway.test_command_bypass_active_session import _StubAdapter

    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    monkeypatch.setenv('TELEGRAM_ALLOWED_USERS', '42')
    (tmp_path / '.env').write_text('TELEGRAM_ALLOWED_USERS=42\n')
    runner = GatewayRunner(GatewayConfig(sessions_dir=tmp_path / 'sessions'))
    adapter = _StubAdapter(PlatformConfig(enabled=True, token='fixture'), Platform.TELEGRAM)
    runner.adapters = {Platform.TELEGRAM: adapter}
    register_transport_home(runner, None, tmp_path)
    authority = await initialize_session_authority(runner, profile_id=str(tmp_path), instance_id='media-retry')
    monkeypatch.setattr(authority, '_schedule', lambda ref: None)
    source = adapter.build_source(chat_id='42', user_id='42')

    original = tmp_path / 'original.txt'
    original.write_bytes(b'original')
    redownload = tmp_path / 'redownload.txt'
    redownload.write_bytes(original.read_bytes())
    changed = tmp_path / 'changed.txt'
    changed.write_bytes(b'modified')
    event = MessageEvent(text='same delivery', source=source, message_id='legacy-media',
                         reply_to_message_id='target', reply_to_context_explicit=explicit,
                         media_urls=[str(original)], media_types=['text/plain'])

    async def admit(message):
        with native_callback(runner, message, tmp_path):
            return await authority.admit_native(message)

    admissions = authority.persistence.admissions
    try:
        ref = authority.register(source)
        legacy = await prepare_native(runner, event)
        envelope = legacy['native_text_v1']
        assert 'provenance' not in envelope
        if not recorded:
            del envelope['event']['reply_to_context_explicit']
        principal = 'messaging:' + json.dumps([source.profile, source.platform.value, source.chat_id,
                                              source.thread_id, source.user_id], separators=(',', ':'))
        old, _ = admissions.admit(epoch=authority.epoch, principal_id=principal, session_id=ref.session_id,
                                   request_id=event.message_id, payload=legacy)
        retained = Path(envelope['media'][0]['path'])

        retry = replace(event, media_urls=[str(redownload)], timestamp=event.timestamp + timedelta(seconds=30))
        assert (await admit(retry)).admission_id == old.admission_id
        assert list(native_inputs_root().glob('*/*.txt')) == [retained]

        with pytest.raises(AuthorityRefusal, match='admission_conflict') as error:
            await admit(replace(retry, media_urls=[str(changed)]))
        assert error.value.field == 'request_id'
        if recorded:
            with pytest.raises(AuthorityRefusal, match='admission_conflict') as error:
                await admit(replace(retry, reply_to_context_explicit=not explicit))
            assert error.value.field == 'request_id'
        assert list(native_inputs_root().glob('*/*.txt')) == [retained]
        assert retained.read_bytes() == original.read_bytes()
        assert admissions.list(session_id=ref.session_id) == [old]
    finally:
        runner.session_store.close_all_db_handles()
        close_stores_under(authority.persistence.scope.profile_dir)
