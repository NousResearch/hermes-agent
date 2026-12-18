"""The authority's busy preempt keeps main's busy handler: voice steers, steer folds, busy ack."""
import asyncio
import threading

import pytest

from gateway.config import GatewayConfig, Platform, PlatformConfig
from gateway.platforms.base import SendResult
from gateway.platforms.event import MessageEvent, MessageType
from gateway.run import GatewayRunner
from gateway.session_authority import SessionAuthority, initialize_session_authority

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
@pytest.mark.parametrize('boundary', ['generation', 'follow_up', 'stop'])
async def test_voice_steer_misses_owner_during_transcription(tmp_path, monkeypatch, boundary):
    from tests.waiting import async_wait_until

    runner, authority, source, agent, sent, turn = await _setup(tmp_path, monkeypatch, 'steer')
    key = runner._session_key_for_source(source)
    runner._begin_session_run_generation(key)

    async def transcribe(path, *_):
        # Keep the same cached agent. Even a recursively drained turn has its own addressee.
        if boundary == 'generation':
            runner._begin_session_run_generation(key)
        elif boundary == 'follow_up':
            turn.follow_up_event = MessageEvent(text='new question', source=source, message_id='t1')
        else:
            await runner._hm_stop_owner_turn(key)
        return 'payroll', 'payroll'

    monkeypatch.setattr(runner, '_transcribe_one_clip', transcribe)
    monkeypatch.setattr(runner, '_should_echo_stt_transcripts', lambda: False)
    voice = tmp_path / 'note.ogg'
    voice.write_bytes(b'OggS')
    event = MessageEvent(text='', message_type=MessageType.VOICE, source=source, message_id='v1',
                         media_urls=[str(voice)], media_types=['audio/ogg'])
    task = asyncio.create_task(runner._handle_message(event))
    try:
        await async_wait_until(lambda: task.done() or _admitted(authority), timeout=10)
        if task.done():
            assert await task is None
        assert not agent.steers and not agent.interrupts
        assert len(_admitted(authority)) == (0 if boundary == 'stop' else 1)
        assert not any('buffered' in line.lower() for line in sent)
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        runner.session_store.close_all_db_handles()


@pytest.mark.asyncio
@pytest.mark.parametrize('command, command_first', [
    ('/stop', False), ('/new', False), ('/stop', True), ('/new', True), (None, False),
])
async def test_voice_admission_across_media_handoff(tmp_path, monkeypatch, command, command_first):
    from gateway import run_inbound_transcription as stt
    from tests.waiting import async_wait_until

    runner, authority, source, agent, _, _ = await _setup(tmp_path, monkeypatch, 'steer')
    monkeypatch.setattr(runner, '_read_user_config', lambda: {'approvals': {'destructive_slash_confirm': False}})
    monkeypatch.setattr(runner, '_should_echo_stt_transcripts', lambda: False)
    agent.steer = lambda text: False  # missed the last checkpoint: pass the clip to the FIFO
    handoff, release = asyncio.Event(), threading.Event()
    loop = asyncio.get_running_loop()
    save = stt.hand_prepared_voice_to_turn

    def hold(event):
        loop.call_soon_threadsafe(handoff.set)
        assert release.wait(10)
        save(event)

    async def transcribe(path, *_):
        return 'payroll', 'payroll'

    monkeypatch.setattr(stt, 'hand_prepared_voice_to_turn', hold)
    monkeypatch.setattr(runner, '_transcribe_one_clip', transcribe)
    voice = tmp_path / 'followup.ogg'
    voice.write_bytes(b'OggS')
    event = MessageEvent(text='', message_type=MessageType.VOICE, source=source, message_id='voice',
                         media_urls=[str(voice)], media_types=['audio/ogg'])
    reset = MessageEvent(text=command or '', source=source, message_id='reset')
    if command and command_first:
        await runner._handle_message(reset)
    task = asyncio.create_task(runner._handle_message(event))
    try:
        if not command_first:
            await asyncio.wait_for(handoff.wait(), 10)
            if command:
                await runner._handle_message(reset)
        release.set()
        await async_wait_until(lambda: task.done() or _admitted(authority), timeout=10)
        if task.done():
            assert await task is None
        assert [row.request_id for row in _admitted(authority)] == ([] if command and not command_first else ['voice'])
    finally:
        release.set()
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        runner.session_store.close_all_db_handles()


@pytest.mark.asyncio
@pytest.mark.parametrize('during', ['lookup', 'consumer', 'no_stop'])
async def test_busy_text_interrupt_fenced_until_durable_admission(tmp_path, monkeypatch, during):
    from tests.waiting import async_wait_until

    runner, authority, source, agent, _, _ = await _setup(tmp_path, monkeypatch, 'interrupt')
    monkeypatch.setattr(runner, '_effective_busy_text_mode', lambda source: 'interrupt')
    key = runner._session_key_for_source(source)

    async def lookup(_key):
        if during == 'lookup':
            await runner._hm_stop_owner_turn(key)
        return False

    async def consumer(*_args):
        if during == 'consumer':
            await runner._hm_stop_owner_turn(key)
        return False, None

    monkeypatch.setattr(runner, '_session_has_compression_in_flight', lookup)
    monkeypatch.setattr(runner, '_hm_post_admission_consume', consumer)
    event = MessageEvent(text='follow-up', source=source, message_id='next')
    task = asyncio.create_task(runner._hm_admit_to_fifo(authority, event, source, key, True))
    try:
        await async_wait_until(lambda: task.done() or _admitted(authority), timeout=10)
        if task.done():
            assert await task == (True, None)
        assert bool(agent.interrupts) == (during != 'lookup')
        assert [row.request_id for row in _admitted(authority)] == (['next'] if during == 'no_stop' else [])
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        runner.session_store.close_all_db_handles()


@pytest.mark.asyncio
async def test_committed_setup_ack_is_cancelled_with_the_waiter(tmp_path, monkeypatch):
    import time
    from gateway.run import _AGENT_PENDING_SENTINEL
    from tests.waiting import async_wait_until

    monkeypatch.setenv('HERMES_SESSION_STALL_TIMEOUT', '60')
    monkeypatch.setenv('HERMES_GATEWAY_BUSY_ACK_ENABLED', 'true')
    runner, authority, source, _, _, turn = await _setup(tmp_path, monkeypatch, 'queue')
    turn.agent = _AGENT_PENDING_SENTINEL
    turn.started_ts = time.time() - 400
    observed = []
    cancelled = asyncio.Event()

    async def slow_send(*args):
        observed.append([row.request_id for row in _admitted(authority)])
        try:
            await asyncio.Event().wait()
        finally:
            cancelled.set()

    monkeypatch.setattr(runner, '_send_busy_ack_reply', slow_send)
    event = MessageEvent(text='follow-up', source=source, message_id='next')
    key = runner._session_key_for_source(source)
    task = asyncio.create_task(runner._hm_admit_to_fifo(authority, event, source, key, True))
    try:
        await async_wait_until(lambda: observed or task.done(), timeout=10)
        assert observed == [['next']] and turn.busy_ack_ts
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        runner.session_store.close_all_db_handles()
    assert cancelled.is_set()


@pytest.mark.asyncio
async def test_protected_interrupt_receipt_waits_for_admission(tmp_path, monkeypatch):
    runner, authority, source, agent, sent, _turn = await _setup(tmp_path, monkeypatch, 'interrupt')
    agent._active_children = [object()]
    event = MessageEvent(text='What about payroll?', source=source, message_id='followup')
    try:
        assert not await runner._hm_busy_preempt(event, source, runner._session_key_for_source(source))
        assert not agent.interrupts and not sent  # no claim of queueing before commit
        from gateway.session_ingress import admit_message
        from tests.waiting import async_wait_until
        admission = asyncio.create_task(admit_message(authority, event))
        try:
            await async_wait_until(lambda: sent or admission.done(), timeout=10)
            assert len(_admitted(authority)) == 1
            assert len(sent) == 1 and 'queued' in sent[0] and '/busy interrupt' not in sent[0]
        finally:
            admission.cancel()
            await asyncio.gather(admission, return_exceptions=True)
    finally:
        runner.session_store.close_all_db_handles()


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
