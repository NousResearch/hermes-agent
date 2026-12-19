"""A voice note that arrives while its chat is busy gets a spoken reply, like the first one.

The runner leaves a voice input's spoken reply to the adapter's auto-TTS
(``_should_send_voice_reply``), which only the adapter's own lifecycle ran. A busy follow-up is
admitted through ``dispatch_shared_busy`` and its observer sends the reply with
``session_ingress.deliver_response``, which skipped auto-TTS: in a Discord voice channel a speaker
who paused mid-sentence (the pause splits the speech into two clips) got the answer as text only.
Both paths now speak through ``base_auto_tts.speak_reply``.
"""
import asyncio
import json

import pytest

from gateway.config import GatewayConfig, Platform
from gateway.platforms.base import SendResult
from gateway.platforms.event import MessageEvent, MessageType
from tests.gateway.test_shared_busy_receive_loop import Adapter, _statuses, _wait_for
from tools import tts_tool


class VoiceAdapter(Adapter):
    """Records each played voice reply by its caption (the reply text it speaks, on Telegram)."""

    def __init__(self):
        super().__init__()
        self.spoken = []

    async def play_tts(self, chat_id, audio_path, **kwargs):
        self.spoken.append(kwargs.get('caption'))
        return SendResult(success=True, message_id=f'voice-{len(self.spoken)}')


def _fake_tts(monkeypatch):
    """A speech provider that writes a small file where the auto-TTS asks for it."""
    def synthesize(text, output_path=None, **_kwargs):
        with open(output_path, 'wb') as audio:
            audio.write(b'OggS fixture audio')
        return json.dumps({'success': True, 'file_path': output_path})
    monkeypatch.setattr(tts_tool, 'check_tts_requirements', lambda: True)
    monkeypatch.setattr(tts_tool, 'text_to_speech_tool', synthesize)


@pytest.mark.asyncio
async def test_busy_voice_follow_up_reply_is_spoken(monkeypatch):
    """Real GatewayRunner, adapter, SessionAuthority and drain over SQLite (as
    test_busy_followup_own_post_delivery); only the agent turn and the speech provider are
    stand-ins. The second voice note is admitted while the first turn runs."""
    from gateway.run import GatewayRunner
    from gateway.session_authority import initialize_session_authority
    from gateway.session_results import execution_result

    monkeypatch.setenv('TELEGRAM_ALLOWED_USERS', 'fixture-user')
    _fake_tts(monkeypatch)
    runner = GatewayRunner(GatewayConfig())
    adapter = VoiceAdapter()
    adapter.gateway_runner = runner
    runner.adapters = {Platform.TELEGRAM: adapter}
    authority = await initialize_session_authority(runner, profile_id='default', instance_id='owner')
    runner._wire_adapter_handlers(adapter)
    source = adapter.build_source(chat_id='voice-chat', chat_type='dm', user_id='fixture-user')
    adapter._auto_tts_enabled_chats.add(source.chat_id)  # /voice on for this chat
    gate = asyncio.Event()

    async def turn(event, source, quick_key, run_generation):
        await runner._mark_durable_active_turn(event, quick_key)
        event._hermes_run_generation = run_generation
        if event.text == 'one':
            await gate.wait()
        execution_result.get()['result'] = {'final_response': 'reply to ' + event.text, 'messages': []}
        return 'reply to ' + event.text
    monkeypatch.setattr(runner, '_handle_message_with_agent', turn)

    await adapter.handle_message(MessageEvent(text='one', source=source, message_id='m1',
                                              message_type=MessageType.VOICE))
    await _wait_for(lambda: _statuses(authority).get('one') == 'started')
    await asyncio.wait_for(adapter.handle_message(MessageEvent(
        text='two', source=source, message_id='m2', message_type=MessageType.VOICE)), 5)
    gate.set()
    await _wait_for(lambda: 'reply to two' in adapter.sent + adapter.spoken and not adapter._background_tasks, 15)
    assert adapter.spoken == ['reply to one', 'reply to two'], 'the busy follow-up reply was not spoken'
    assert 'reply to two' not in adapter.sent  # spoken with its text as the caption, not sent twice
