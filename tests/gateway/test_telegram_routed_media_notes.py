"""Telegram downloads precede profile routing; observations replay without inbound preparation."""

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import hermes_yaml as yaml
import pytest

from gateway.config import GatewayConfig, Platform, PlatformConfig
from gateway.platforms.base import CachedMedia
from gateway.platforms.event import MessageEvent
from gateway.run import GatewayRunner, _build_gateway_agent_history, _profile_runtime_scope
from gateway.run_observed_context import _wrap_current_message_with_observed_context
from gateway.session import SessionSource
from plugins.platforms.telegram.adapter import TelegramAdapter
from tests.gateway import test_inbound_media_profile_scope as media

two_homes = media.two_homes
_adapter_cached = media._adapter_cached


@pytest.mark.asyncio
@pytest.mark.parametrize('observed', [False, True])
@pytest.mark.parametrize('launch,target', [
    ('local', 'session'), ('persistent', 'session'), ('ssh', 'session'),
    ('session', 'local'), ('session', 'persistent'), ('session', 'ssh'),
])
async def test_telegram_routed_notes(two_homes, launch, target, observed, monkeypatch):
    a, b = two_homes
    for home, mode in [(a, launch), (b, target)]:
        backend = mode if mode in ('local', 'ssh') else 'docker'
        (home / 'config.yaml').write_text(yaml.safe_dump({'terminal': {
            'backend': backend, 'container_persistent': mode == 'persistent'}}))
    monkeypatch.setenv('TERMINAL_ENV', launch if launch in ('local', 'ssh') else 'docker')
    monkeypatch.setenv('TERMINAL_CONTAINER_PERSISTENT', str(launch == 'persistent'))
    name = 'doc_0123456789ab_report.pdf'
    path = _adapter_cached(a, 'documents', name)
    adapter = object.__new__(TelegramAdapter)
    monkeypatch.setattr(adapter, '_bot', None, raising=False)
    cached = CachedMedia(path, 'application/pdf', 'document', 'report.pdf')
    monkeypatch.setattr(adapter, '_download_observed_media', AsyncMock(return_value=('ok', cached)))
    source = SessionSource(platform=Platform.TELEGRAM, chat_id='test', chat_type='group' if observed else 'dm',
                           user_id='42', user_name='Tester')
    event = MessageEvent(text='summary', source=source)
    runner = object.__new__(GatewayRunner)
    runner.config = GatewayConfig(platforms={Platform.TELEGRAM: PlatformConfig(enabled=True, token='fake')})
    runner.adapters = {}
    runner._session_model_overrides = {}
    runner.config.multiplex_profiles = True
    monkeypatch.setattr(runner, '_resolve_profile_home_for_source', lambda src: b)
    store = MagicMock()
    if observed:
        await adapter._cache_observed_media(SimpleNamespace(), event)
        monkeypatch.setattr(adapter, '_session_store', store, raising=False)
        monkeypatch.setattr(adapter, '_accept_update', MagicMock())
        adapter._observe_unmentioned_group_message(SimpleNamespace(), event.message_type, event=event)
    else:
        await adapter._cache_replied_media(SimpleNamespace(reply_to_message=object()), event)
    with _profile_runtime_scope(b):
        if observed:
            row = store.append_to_transcript.call_args.args[1]
            _, ctx = _build_gateway_agent_history([row], channel_prompt=adapter._telegram_group_observe_channel_prompt())
            text = _wrap_current_message_with_observed_context('please summarize', ctx, adapter._telegram_group_observe_channel_prompt())
            assert '[Tester|42]' in text
            assert 'saved at:' in row['content']  # rendering never edits the saved observation
            note = row['content'].split('\n')[-1]
            assert row['display_metadata']['observed_media'] == {
                'kind': 'document', 'name': 'report.pdf', 'length': len(note)}
            legacy = {key: value for key, value in row.items() if key != 'display_metadata'}
            _, old_ctx = _build_gateway_agent_history([legacy], channel_prompt=adapter._telegram_group_observe_channel_prompt())
            assert old_ctx == ctx
        else:
            text = await runner._prepare_profile_scoped_inbound_message_text(event=event, source=source, history=[])
            assert text and 'Replied-to' in text
    assert 'report.pdf' in text and 'summary' in text
    if target == 'session':
        assert 'unavailable' in text and 'saved at:' not in text and 'this path' not in text
        assert name not in text
    else:
        assert 'unavailable' not in text
        if observed:
            assert f'/root/.hermes/cache/documents/{name}]' in text and 'your file tools on this path' in text
        else:
            assert text.count(name) == 2 and path not in text


@pytest.mark.asyncio
@pytest.mark.parametrize('routed', [False, True])
async def test_queued_reply_note_in_final_caption(two_homes, routed, monkeypatch):
    from gateway.run_inbound_media import rehome_inbound_media

    a, b = two_homes
    home = b if routed else a
    (home / 'config.yaml').write_text(yaml.safe_dump({'terminal': {'backend': 'docker', 'container_persistent': False}}))
    path = _adapter_cached(a, 'audio', 'voice.ogg')
    event = MessageEvent(text='summary', source=SessionSource(platform=Platform.TELEGRAM, chat_id='test'))
    adapter = object.__new__(TelegramAdapter)
    cached = CachedMedia(path, 'audio/ogg', 'audio', 'voice.ogg')
    monkeypatch.setattr(adapter, '_download_observed_media', AsyncMock(return_value=('ok', cached)))
    await adapter._cache_replied_media(SimpleNamespace(reply_to_message=SimpleNamespace(voice=True)), event)
    runner = object.__new__(GatewayRunner)
    runner.config = GatewayConfig(stt_enabled=True)
    monkeypatch.setattr('speech.transcription.transcriber.transcribe_audio', lambda *args, **kwargs: {
        'success': True, 'transcript': 'two cartons', 'provider': 'local'})
    await runner._transcribe_pending_audio_event_once(event)
    with _profile_runtime_scope(home):
        rehome_inbound_media(event)
    text = event.__dict__['_gateway_pending_stt_text']
    assert 'two cartons' in text and 'Replied-to audio' in text
    assert 'saved at:' not in text and path not in text and 'unavailable' in text


@pytest.mark.asyncio
@pytest.mark.parametrize('flow', ['steer', 'decline', 'queued', 'ssh', 'legacy', 'targetlegacy', 'missing', 'failed',
                                  'retained', 'stt_failure', 'failed_steer', 'local', 'ssh_move', 'persistent'])
async def test_voice_delivery(two_homes, flow, monkeypatch):
    from gateway.platforms.base import get_audio_cache_dir

    a, b = two_homes
    target = a if flow in ('steer', 'failed_steer') else b
    readable = flow in ('local', 'ssh_move', 'persistent')
    for home in (a, b):
        backend = 'ssh' if home == a and flow == 'ssh' else 'docker'
        if home == b and flow in ('local', 'ssh_move'):
            backend = flow.removesuffix('_move')
        (home / 'config.yaml').write_text(yaml.safe_dump({'terminal': {
            'backend': backend, 'container_persistent': home != target or readable}}))
    path = a / ('audio_cache' if flow == 'legacy' else 'cache/audio') / 'audio_12345678.ogg'
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b'OggS')
    if flow == 'targetlegacy':
        (b / 'audio_cache').mkdir()
        (b / 'audio_cache/old.ogg').write_bytes(b'OggS')
    source = SessionSource(platform=Platform.TELEGRAM, chat_id='test', chat_type='dm', user_id='42')
    event = MessageEvent(text='summary', source=source)
    runner = object.__new__(GatewayRunner)
    runner.config = GatewayConfig(stt_enabled=True, multiplex_profiles=True)
    runner.adapters = {}
    runner._session_model_overrides = {}
    adapter = object.__new__(TelegramAdapter)
    cached = CachedMedia(str(path), 'audio/ogg', 'audio', 'voice.ogg')
    monkeypatch.setattr(adapter, '_download_observed_media', AsyncMock(return_value=('ok', cached)))
    monkeypatch.setattr(runner, '_resolve_profile_home_for_source', lambda src: target)
    monkeypatch.setattr(runner, '_delivery_adapter_for', lambda src: adapter)
    monkeypatch.setattr(runner, '_echo_pending_stt_transcripts_once', AsyncMock())
    monkeypatch.setattr(runner, '_fold_into_running_turn', MagicMock())
    stt = MagicMock(return_value={'success': True, 'transcript': 'two cartons', 'provider': 'local'})
    if flow in ('stt_failure', 'failed_steer'):
        stt.return_value = {'success': False}
        monkeypatch.setattr('speech.transcription.transcriber.transcribe_audio_local_fallback', stt)
    monkeypatch.setattr('speech.transcription.transcriber.transcribe_audio', stt)
    with _profile_runtime_scope(a):
        assert path.parent == get_audio_cache_dir()
        await adapter._cache_replied_media(SimpleNamespace(reply_to_message=SimpleNamespace(voice=True)), event)
        if flow == 'retained':
            from gateway.session_envelope import restore_native, snapshot_native

            admission = MagicMock()
            admission.config.multiplex_profiles = False
            admission.session_store._generate_session_key.return_value = 'key'
            with _profile_runtime_scope(target):
                event = restore_native(snapshot_native(admission, event))
                assert 'native-inputs' in event.media_urls[0]
        if flow in ('steer', 'decline', 'failed_steer'):
            agent = MagicMock()
            agent.steer.return_value = flow != 'decline'
            outcome = await runner._resolve_busy_steer_or_redirect(event, 'key', 'steer', agent)
            assert outcome.steered == (flow != 'decline')
            text = agent.steer.call_args.args[0]
            if flow == 'failed_steer':
                assert 'summary' in text and 'unavailable in this sandbox' in text
                assert path.name not in text and 'saved at:' not in text and stt.call_count == 2
                return
            assert path.name not in text and 'two cartons' in text
        if flow == 'queued':
            preview = runner._busy_interrupt_text(event)
            assert preview and path.name not in preview and 'summary' in preview
        if flow in ('queued', 'ssh', 'stt_failure'):
            prepared, _ = await runner._transcribe_pending_audio_event_once(event)
            assert prepared and path.name in prepared
            assert ('~/.hermes/' if flow == 'ssh' else '/root/.hermes/') in prepared
        if flow == 'missing':
            path.unlink()
        if flow == 'failed' or readable:
            monkeypatch.setattr('gateway.run_inbound_media.shutil.move', MagicMock(side_effect=OSError))
        if flow != 'steer':
            text = await runner._prepare_profile_scoped_inbound_message_text(event=event, source=source, history=[])
    assert text and 'summary' in text
    if readable:
        assert path.is_file() and stt.call_count == 1 and 'two cartons' in text
        assert f'[User sent audio: {path}]' in text and f'saved at: {path}]' in text
        assert 'unavailable' not in text
        return
    assert 'unavailable in this sandbox' in text
    assert path.name not in text and 'saved at:' not in text
    if flow == 'stt_failure':
        assert 'could not be transcribed' in text
    elif flow != 'missing':
        assert 'two cartons' in text and stt.call_count == 1
