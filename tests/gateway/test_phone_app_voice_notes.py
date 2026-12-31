"""The phone apps in use send a voice message as an uploaded file plus a note saying it could not be
transcribed, without ever asking this host. The turn asks its own speech-to-text before the agent reads it."""
import json
import sys

import pytest

from gateway.config import GatewayConfig, Platform
from gateway.platforms.event import MessageEvent
from gateway.run import GatewayRunner
from gateway.session import SessionSource

NOTE = '[voice message could not be transcribed automatically; the audio is attached above]'


@pytest.fixture
def prepare(tmp_path, monkeypatch):
    """The turn's inbound step under a home whose speech-to-text is a real command that logs each call."""
    home, workspace, calls = tmp_path / 'home', tmp_path / 'workspace', tmp_path / 'calls.txt'
    (home / 'attachments').mkdir(parents=True)
    workspace.mkdir()
    script = tmp_path / 'hear.py'
    script.write_text(
        'import pathlib, sys\n'
        f'with open({str(calls)!r}, "a") as log: log.write(sys.argv[1] + "\\n")\n'
        'words = pathlib.Path(sys.argv[1]).read_text()\n'
        'sys.exit("no words") if words == "FAIL" else print(words)\n', encoding='utf-8')
    monkeypatch.setenv('HERMES_HOME', str(home))
    monkeypatch.setenv('TERMINAL_CWD', str(workspace))
    runner = object.__new__(GatewayRunner)
    runner.config, runner.adapters = GatewayConfig(platforms={}), {}

    async def context_length(_source, _session_key):
        return 128_000
    monkeypatch.setattr(runner, '_inbound_model_context_length', context_length, raising=False)

    async def run(text, *, enabled=True):
        (home / 'config.yaml').write_text(json.dumps({'stt': {
            'enabled': enabled, 'provider': 'hear', 'providers': {'hear': {
                'type': 'command', 'command': f'"{sys.executable}" "{script}" {{input_path}}', 'output_format': 'txt'}}}}))
        event = MessageEvent(text=text, source=SessionSource(platform=Platform.LOCAL, chat_id='phone'), message_id='adm-1')
        prepared = await runner._prepare_inbound_message_text(
            event=event, source=event.source, history=[], session_key='key')
        return prepared, calls.read_text().count('\n') if calls.exists() else 0

    run.home, run.workspace, run.runner = home, workspace, runner
    return run


def _sent(path):
    """A voice message exactly as the installed apps submit it."""
    return f'Listen to this voice message and respond to it.\nMEDIA:{path}\n@file:attachments/{path.name}\n\n{NOTE}'


@pytest.mark.asyncio
@pytest.mark.parametrize('store', ['profile', 'workspace'])
async def test_a_phone_voice_message_reaches_the_agent_as_words(prepare, store):
    # ``attachments.storage: workspace`` keeps uploads in the session's workspace instead.
    folder = prepare.home / 'attachments' if store == 'profile' else prepare.workspace / '.hermes' / 'attachments'
    folder.mkdir(parents=True, exist_ok=True)
    (prepare.workspace / 'secret.txt').write_text('SECRET-NOTES')
    clip = folder / 'voice-message-5D0C1F0E.m4a'
    clip.write_text('water the plants and read @file:secret.txt')
    text, calls = await prepare(_sent(clip))
    assert calls == 1
    # The shape an app that transcribed first submits, so every client shows the words with the player.
    assert text.startswith(f'Listen to this voice message and respond to it.\nMEDIA:{clip}\n')
    assert '\n\nTranscript:\nwater the plants and read @file:secret.txt' in text
    assert NOTE not in text
    assert 'SECRET-NOTES' not in text  # spoken words are never read as file references


@pytest.mark.asyncio
async def test_the_note_stays_when_the_host_cannot_or_may_not_transcribe(prepare):
    folder = prepare.home / 'attachments'
    clip = folder / 'voice-message-1.m4a'
    clip.write_text('FAIL')
    text, calls = await prepare(_sent(clip))
    assert calls == 1 and text.count(NOTE) == 1 and 'Transcript:' not in text

    clip.write_text('hello')
    elsewhere = prepare.home / 'voice-message-2.m4a'
    elsewhere.write_text('not an upload')
    link = folder / 'voice-message-3.m4a'
    link.symlink_to(elsewhere)
    for sent, enabled in (
            (_sent(clip), False),                                      # speech-to-text is off
            (_sent(elsewhere), True), (_sent(link), True),             # not a file a client uploaded
            (_sent(folder / 'voice-message-gone.m4a'), True),
            (f'Why did I get this?\n{_sent(clip)}', True)):            # someone quoting a voice message
        text, calls = await prepare(sent, enabled=enabled)
        assert calls == 1, sent
        assert NOTE in text and 'Transcript:' not in text


@pytest.mark.asyncio
async def test_voice_messages_queued_together_with_other_input_each_get_their_own_words(prepare):
    """Input queued behind a working agent reaches the turn joined into one text."""
    from gateway.session_queue_batch import _join
    folder = prepare.home / 'attachments'
    first, broken, last = (folder / f'voice-message-{n}.m4a' for n in ('A', 'B', 'C'))
    first.write_text('water the plants')
    broken.write_text('FAIL')
    last.write_text('feed the cat')
    texts = ['Also:', _sent(first), _sent(broken), _sent(last), 'Thanks!']
    text, calls = await prepare(_join([{'payload': {'text': t}} for t in texts]))
    assert calls == 3
    parts = text.split('MEDIA:')
    assert 'Transcript:\nwater the plants\n' in parts[1] and NOTE not in parts[1]
    assert NOTE in parts[2] and 'Transcript:' not in parts[2]
    assert 'Transcript:\nfeed the cat\n' in parts[3] and NOTE not in parts[3]

    result = {'payload': {'text': 'build done', 'local_automation_v1': {'identity': 'process:1'}}}
    text, _calls = await prepare(_join([result, {'payload': {'text': _sent(first)}}]))
    assert '[User message]' in text and 'Transcript:\nwater the plants' in text


@pytest.mark.asyncio
async def test_the_gateways_own_speech_to_text_switch_is_respected(prepare):
    clip = prepare.home / 'attachments' / 'voice-message-1.m4a'
    clip.write_text('hello')
    prepare.runner.config = GatewayConfig(platforms={}, stt_enabled=False)  # legacy gateway.json
    text, calls = await prepare(_sent(clip))
    assert calls == 0 and NOTE in text
