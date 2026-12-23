"""A terminal mount determines path hints, not whether the host can use media."""

import base64
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import hermes_yaml as yaml
import pytest

from agent.image_routing import build_native_content_parts
from gateway.config import Platform
from gateway.platforms.event import MessageEvent, MessageType
from gateway.run import _build_media_placeholder, _profile_runtime_scope
from gateway.run_inbound_native_media import consume_native_media
from gateway.session import SessionSource
from hermes_constants import get_hermes_dir
from plugins.platforms.whatsapp_cloud import adapter as cloud
from tests.gateway import test_inbound_media_profile_scope as media
from tests.gateway.test_native_media_buffer import _make_runner

two_homes = media.two_homes
_MODES = ['session', 'persistent', 'local', 'ssh']
_PNG = base64.b64decode('iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII=')


@pytest.mark.asyncio
@pytest.mark.parametrize('mode', _MODES)
@pytest.mark.parametrize('kind,folder,name,mime', [
    ('photo', 'images', 'image.png', 'image/png'), ('vision', 'images', 'scene.png', 'image/png'),
    ('voice', 'audio', 'clip.ogg', 'audio/ogg'), ('audio', 'audio', 'record.wav', 'audio/wav'),
    ('video', 'videos', 'movie.mp4', 'video/mp4'), ('document', 'documents', 'report.txt', 'text/plain'),
])
async def test_readable_media_after_failed_move(two_homes, monkeypatch, mode, kind, folder, name, mime):
    launch, target = two_homes
    backend = mode if mode in ('local', 'ssh') else 'docker'
    (target / 'config.yaml').write_text(yaml.safe_dump({'terminal': {
        'backend': backend, 'container_persistent': mode == 'persistent'}}))
    path = launch / 'cache' / folder / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(_PNG if folder == 'images' else b'sample content')
    runner = _make_runner(('native', 'native'))
    runner.config.multiplex_profiles = runner.config.stt_enabled = True
    runner._resolve_profile_home_for_source = lambda source: target
    runner._session_model_overrides = {}
    runner._enrich_message_with_vision = AsyncMock(return_value='summary: a lighthouse')
    if kind == 'vision':
        runner._decide_image_input_mode = lambda **kw: 'text'
    stt = MagicMock(return_value={'success': True, 'transcript': 'two cartons', 'provider': 'local'})
    monkeypatch.setattr('speech.transcription.transcriber.transcribe_audio', stt)
    monkeypatch.setattr('gateway.run_inbound_media.shutil.move', MagicMock(side_effect=OSError))
    source = SessionSource(platform=Platform.TELEGRAM, chat_id='test', chat_type='dm', user_id='42')
    event = MessageEvent(text='summary: sample content', source=source, media_urls=[str(path)],
                         message_type=MessageType.PHOTO if kind == 'vision' else MessageType[kind.upper()],
                         media_types=[mime], media_filenames=[name], media_text_inlined=[kind == 'document'])
    with _profile_runtime_scope(launch):
        text = await runner._prepare_profile_scoped_inbound_message_text(
            event=event, source=source, history=[], session_key='key')
    assert text and 'summary' in text
    with _profile_runtime_scope(target):
        if kind == 'photo':
            parts, _ = build_native_content_parts(text, runner._consume_pending_native_image_paths('key'))
            assert any(part['type'] == 'image_url' for part in parts)
        elif kind in ('audio', 'video'):
            assert consume_native_media(runner, 'key')[kind] == [str(path)]
    assert event.media_urls == [str(path)] and path.is_file()
    if kind == 'vision':
        assert 'lighthouse' in text and runner._enrich_message_with_vision.call_args.args[1] == [str(path)]
    if kind == 'voice':
        assert 'two cartons' in text and stt.call_count == 1
    if kind == 'document':
        assert 'sample content' in text and 'included below' in text and name in text
    if kind in ('document', 'voice'):
        assert (str(path) in text) == (mode != 'session')
        assert ('unavailable in this sandbox' in text) == (mode == 'session')


@pytest.mark.asyncio
@pytest.mark.parametrize('mode', _MODES)
@pytest.mark.parametrize('kind,mime', [('document', 'application/pdf'), ('video', 'video/mp4'), ('audio', 'audio/mpeg')])
async def test_cloud_attachment_notes(tmp_path, monkeypatch, mode, kind, mime):
    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    monkeypatch.setenv('TERMINAL_ENV', mode if mode in ('local', 'ssh') else 'docker')
    monkeypatch.setenv('TERMINAL_CONTAINER_PERSISTENT', str(mode == 'persistent'))
    monkeypatch.setattr(cloud, '_INBOUND_MEDIA_CACHE', get_hermes_dir('platforms/whatsapp_cloud/media', 'whatsapp_cloud/media'))
    adapter = object.__new__(cloud.WhatsAppCloudAdapter)
    adapter._http_client = MagicMock()
    adapter._api_version = 'v1'
    adapter._auth_headers = lambda **kw: {}
    adapter._should_process_message = MagicMock(return_value=True)
    adapter._graph_get = AsyncMock(side_effect=[SimpleNamespace(json=lambda: {'url': 'https://example.org', 'mime_type': mime}),
                                                SimpleNamespace(content=b'example')])
    adapter.build_source = MagicMock(side_effect=lambda **kw: SessionSource(platform=Platform.WHATSAPP_CLOUD, **kw))
    event = await adapter._build_message_event_from_cloud({'type': kind, 'from': '42', kind: {
        'id': '1234', 'mime_type': mime, 'filename': 'report.pdf', 'voice': False, 'caption': 'summary'}}, {}, {})
    assert event is not None
    path = event.media_urls[0]
    assert Path(path).read_bytes() == b'example'
    runner = _make_runner(('text', 'text'))
    text = await runner._prepare_profile_scoped_inbound_message_text(
        event=event, source=event.source, history=[], session_key='key')
    assert text
    if mode == 'session':
        assert path not in text and 'unavailable in this sandbox' in text and 'terminal tool' not in text
        assert path not in _build_media_placeholder(event)
    else:
        assert f'saved at: {path}' in text and path in _build_media_placeholder(event)
