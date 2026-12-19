"""The authority's busy preempt keeps main's busy handler: voice steers, steer folds, busy ack."""
import asyncio
from dataclasses import replace
from pathlib import Path

import pytest

from gateway.config import GatewayConfig, Platform, PlatformConfig
from gateway.platforms.base import SendResult
from gateway.platforms.event import MessageEvent, MessageType
from gateway.run import GatewayRunner
from gateway.session_authority import SessionAuthority, initialize_session_authority
from gateway.session_envelope import restore_native
from persistence.core.errors import AuthorityRefusal
from tests.waiting import async_wait_until

CHAT = '15551234567@s.whatsapp.net'


class _RunningAgent:
    def __init__(self):
        self.steers, self.interrupts = [], []

    def steer(self, text):
        self.steers.append(text)
        return True

    def interrupt(self, *args):
        self.interrupts.append(args)

    def get_activity_summary(self):
        return {}


async def _setup(tmp_path, monkeypatch, mode):
    from plugins.platforms.whatsapp.adapter import WhatsAppAdapter
    monkeypatch.setenv('WHATSAPP_ALLOWED_USERS', '15551234567')
    monkeypatch.setattr(SessionAuthority, '_schedule', lambda self, ref: None)
    runner = GatewayRunner(GatewayConfig(sessions_dir=tmp_path / 'sessions'))
    adapter = WhatsAppAdapter(PlatformConfig(enabled=True, extra={'session_path': str(tmp_path / 'wa')}))
    adapter.gateway_runner, runner.adapters = runner, {Platform.WHATSAPP: adapter}
    authority = await initialize_session_authority(runner, profile_id='default', instance_id='busy')
    runner._wire_adapter_handlers(adapter)
    sent = []

    async def send(chat_id, content, **_):
        sent.append(content)
        return SendResult(success=True, message_id='s')

    monkeypatch.setattr(adapter, 'send', send)
    monkeypatch.setattr(runner, '_effective_busy_input_mode', lambda source: mode)
    source = adapter.build_source(chat_id=CHAT, user_id=CHAT, chat_type='group')
    key = runner._session_key_for_source(source)
    agent = _RunningAgent()
    turn = runner._session_state(key).turn
    turn.agent = agent
    turn.event = MessageEvent(text='unaddressed chatter', source=source, message_id='t0', reply_expected=False)
    return runner, authority, source, agent, sent, turn


def _admitted(authority):
    return [row for sid in authority.sessions
            for row in authority.persistence.admissions.list(session_id=sid, pending_only=False)]


@pytest.mark.asyncio
async def test_busy_voice_note_steers_with_transcript_folds_and_acks(tmp_path, monkeypatch):
    runner, authority, source, agent, sent, turn = await _setup(tmp_path, monkeypatch, 'steer')

    async def transcribe(event, adapter, source, text, **_):
        return 'TRANSCRIBED voice follow-up', ['TRANSCRIBED voice follow-up']

    monkeypatch.setattr(runner, '_transcribe_and_echo_pending_voice', transcribe)
    monkeypatch.setattr(runner, '_pending_event_audio_paths', lambda event: list(event.media_urls))
    voice = tmp_path / 'note.ogg'
    voice.write_bytes(b'OggS')
    try:
        handled = asyncio.ensure_future(runner._handle_message(MessageEvent(
            text='', message_type=MessageType.VOICE, source=source, message_id='v1', reply_expected=True,
            media_urls=[str(voice)], media_types=['audio/ogg'])))
        done, _ = await asyncio.wait({handled}, timeout=10)
        handled.cancel()
        assert done, 'the voice note was admitted as a turn behind the running one instead of steering'
        assert len(agent.steers) == 1 and agent.steers[0].endswith('TRANSCRIBED voice follow-up'), agent.steers
        assert turn.event.reply_expected is True  # addressed steer folded: a silence marker can't end it
        assert sent, 'no busy ack'
        assert _admitted(authority) == []  # steered text is inside the run, never replayed
    finally:
        runner.session_store.close_all_db_handles()


@pytest.mark.asyncio
@pytest.mark.parametrize('outcome', ['echoed', 'echo-refused', 'failure', 'inaudible', 'raises'])
async def test_voice_steer_fallback_reuses_its_completed_stt_attempt(tmp_path, monkeypatch, outcome):
    runner, authority, source, agent, sent, _turn = await _setup(tmp_path, monkeypatch, 'steer')
    monkeypatch.setattr(agent, 'steer', lambda _text: False)
    monkeypatch.setattr(runner, '_should_echo_stt_transcripts', lambda: True)
    calls = []
    has_transcript = outcome in {'echoed', 'echo-refused'}
    refuse_echo = outcome == 'echo-refused'
    adapter = runner.adapters[Platform.WHATSAPP]
    send = adapter.send

    async def send_with_refusal(chat_id, content, **kwargs):
        if refuse_echo and content.startswith('🎙️'):
            return SendResult(success=False, error='echo refused')
        return await send(chat_id, content, **kwargs)

    monkeypatch.setattr(adapter, 'send', send_with_refusal)

    def transcribe(path, *_args):
        calls.append(path)
        if outcome == 'raises':
            raise RuntimeError('provider crashed')
        return {'success': outcome != 'failure', 'transcript': 'check the logs' if has_transcript else '',
                'error': 'test failure'}

    monkeypatch.setattr('speech.transcription.transcriber.transcribe_audio', transcribe)
    monkeypatch.setattr('speech.transcription.transcriber.transcribe_audio_local_fallback',
                        lambda _path: {'success': False})
    voice = tmp_path / 'note.ogg'
    voice.write_bytes(b'OggS steer fallback')
    handled = asyncio.create_task(runner._handle_message(MessageEvent(
        text='', message_type=MessageType.VOICE, source=source, message_id='steer-voice', reply_expected=True,
        media_urls=[str(voice)], media_types=['audio/ogg'])))
    try:
        await async_wait_until(lambda: _admitted(authority), timeout=10, what='voice steer fallback admitted')
        assert calls == [str(voice)]
        assert [m for m in sent if m.startswith('🎙️')] == (['🎙️ "check the logs"'] if outcome == 'echoed' else [])
        voice.unlink()
        row = _admitted(authority)[0]
        restored = restore_native(row.payload, runner)
        retry = tmp_path / 'retry.ogg'
        retry.write_bytes(b'OggS steer fallback')
        redelivery = replace(restored, media_urls=[str(retry)])
        assert (await authority.admit_native(redelivery)).admission_id == row.admission_id
        retry.write_bytes(b'OggS different bytes')
        with pytest.raises(AuthorityRefusal, match='admission_conflict'):
            await authority.admit_native(redelivery)
        (admitted,) = _admitted(authority)
        restored = restore_native(admitted.payload, runner)
        refuse_echo = False
        text = await runner._prepare_inbound_message_text(event=restored, source=restored.source, history=[])

        assert Path(restored.media_urls[0]).read_bytes() == b'OggS steer fallback'
        assert calls == [str(voice)]
        assert [m for m in sent if m.startswith('🎙️')] == (['🎙️ "check the logs"'] if has_transcript else [])
        if outcome in {'failure', 'raises'}:
            assert runner._untranscribed_audio_note(restored.media_urls[0]) in text
        elif outcome == 'inaudible':
            assert 'empty or inaudible' in text
        else:
            assert '"check the logs"' in text
    finally:
        handled.cancel()
        await asyncio.gather(handled, return_exceptions=True)
        runner.session_store.close_all_db_handles()


@pytest.mark.parametrize('visible', ['/routed/cache/audio/note.ogg', None])
def test_snapshot_admitted_stt_normalizes_untranscribed_note_across_sandboxes(monkeypatch, visible):
    from gateway.run_inbound_media import audio_marker
    from gateway.run_inbound_transcription import GatewayInboundTranscriptionMixin, snapshot_admitted_stt

    path = '/launch/cache/audio/note.ogg'
    event = MessageEvent(text='', message_type=MessageType.VOICE, media_urls=[path], media_types=['audio/ogg'])
    event.__dict__['_gateway_pending_stt_clips'] = {path: (None, audio_marker(None, visible))}
    monkeypatch.setattr(
        GatewayInboundTranscriptionMixin, '_agent_audio_path',
        staticmethod(lambda _p: None if visible else '/launch/cache/audio/note.ogg'),
    )
    assert snapshot_admitted_stt(event, [path]) == [(0, None, None, False)]


@pytest.mark.asyncio
async def test_busy_voice_note_interrupts_at_once_in_interrupt_mode(tmp_path, monkeypatch):
    """The interrupt carries the media placeholder, never a transcript it waited for (#143961); the
    admitted follow-up keeps the audio and transcribes it as its own turn."""
    runner, authority, source, agent, sent, _turn = await _setup(tmp_path, monkeypatch, 'interrupt')
    monkeypatch.setattr(runner, '_pending_event_audio_paths', lambda event: list(event.media_urls))
    monkeypatch.setattr(runner, '_handle_message_with_agent', lambda *a, **k: None)
    voice = tmp_path / 'note.ogg'
    voice.write_bytes(b'OggS')
    try:
        task = asyncio.ensure_future(runner._handle_message(MessageEvent(
            text='', message_type=MessageType.VOICE, source=source, message_id='v2',
            media_urls=[str(voice)], media_types=['audio/ogg'])))
        from tests.waiting import async_wait_until
        await async_wait_until(lambda: _admitted(authority), timeout=10, what='the voice note admitted')
        task.cancel()
        assert agent.interrupts == [(f'[User sent audio: {voice}]',)], agent.interrupts
        assert sent, 'no busy ack'
    finally:
        runner.session_store.close_all_db_handles()
