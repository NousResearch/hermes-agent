"""Vision retry hints must reflect the actual source resolver, not just file existence."""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import hermes_yaml as yaml
import pytest

from gateway.config import Platform
from gateway.platforms.event import MessageEvent, MessageType
from gateway.run import _profile_runtime_scope
from gateway.session import SessionSource
from plugins.platforms.whatsapp_cloud import adapter as cloud
from tests.gateway import test_docker_host_media as media
from tools import vision_tools

two_homes = media.two_homes


async def _cloud_photo(home, monkeypatch):
    monkeypatch.setattr(cloud, '_INBOUND_MEDIA_CACHE', home / 'platforms/whatsapp_cloud/media')
    adapter = object.__new__(cloud.WhatsAppCloudAdapter)
    adapter._http_client = MagicMock()
    adapter._api_version = 'v1'
    adapter._auth_headers = lambda **kw: {}
    adapter._should_process_message = MagicMock(return_value=True)
    adapter._graph_get = AsyncMock(return_value=SimpleNamespace(
        json=lambda: {'url': 'https://example.org', 'mime_type': 'image/png'}))
    adapter._fetch_media_bytes = AsyncMock(return_value=media._PNG)
    adapter.build_source = MagicMock(side_effect=lambda **kw: SessionSource(platform=Platform.WHATSAPP_CLOUD, **kw))
    event = await adapter._build_message_event_from_cloud({'type': 'image', 'from': '42', 'image': {
        'id': '1234', 'mime_type': 'image/png', 'caption': 'summary'}}, {}, {})
    assert event is not None
    return event


@pytest.mark.asyncio
@pytest.mark.parametrize('mode', media._MODES)
@pytest.mark.parametrize('kind', ['failed_move', 'cloud', 'moved', 'provider_failure'])
async def test_vision_retry(two_homes, monkeypatch, mode, kind):
    launch, target = two_homes
    if kind == 'cloud':
        target = launch
    backend = mode if mode in ('local', 'ssh') else 'docker'
    (target / 'config.yaml').write_text(yaml.safe_dump({'terminal': {
        'backend': backend, 'container_persistent': mode == 'persistent'}}))
    runner = media._make_runner(('text', 'text'))
    runner.config.multiplex_profiles = True
    runner._resolve_profile_home_for_source = lambda source: target
    runner._decide_image_input_mode = lambda **kw: 'text'
    runner._session_model_overrides = {}
    vision_tools._load_auxiliary_client()
    llm = AsyncMock(return_value=SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content='blue lighthouse'))]))
    monkeypatch.setattr(vision_tools, '_load_auxiliary_client', lambda: None)
    monkeypatch.setattr(vision_tools, 'async_call_llm', llm)
    if kind == 'provider_failure':
        llm.side_effect = RuntimeError('provider unavailable')
    if kind == 'failed_move':
        monkeypatch.setattr('gateway.run_inbound_media.shutil.move', MagicMock(side_effect=OSError))
    with _profile_runtime_scope(launch):
        if kind == 'cloud':
            event = await _cloud_photo(launch, monkeypatch)
        else:
            path = launch / 'cache/images/image.png'
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(media._PNG)
            source = SessionSource(platform=Platform.TELEGRAM, chat_id='test', user_id='42')
            event = MessageEvent(text='summary', source=source, message_type=MessageType.PHOTO,
                                 media_urls=[str(path)], media_types=['image/png'])
        text = await runner._prepare_profile_scoped_inbound_message_text(
            event=event, source=event.source, history=[], session_key='key')
    location = event.media_urls[0]
    assert text and 'summary' in text and Path(location).read_bytes() == media._PNG
    resolved = mode == 'local' or kind in ('moved', 'provider_failure')
    assert llm.await_count == int(resolved)
    assert ('blue lighthouse' in text) == (resolved and kind != 'provider_failure')
    if not resolved and mode == 'session':
        assert location not in text and 'vision_analyze' not in text and 'unavailable in this sandbox' in text
    else:
        assert 'vision_analyze' in text and f'image_url: {location}' in text


@pytest.mark.asyncio
async def test_unnamed_relay_attachment(tmp_path, monkeypatch):
    monkeypatch.setenv('TERMINAL_ENV', 'docker')
    monkeypatch.setenv('TERMINAL_CONTAINER_PERSISTENT', 'false')
    path = tmp_path / 'relay_media_1234.pdf'
    path.write_bytes(b'%PDF-1.4')
    source = SessionSource(platform=Platform.TELEGRAM, chat_id='test')
    event = MessageEvent(text='summary', source=source, message_type=MessageType.DOCUMENT,
                         media_urls=[str(path)], media_types=['application/pdf'])
    text = await media._make_runner(('text', 'text'))._prepare_profile_scoped_inbound_message_text(
        event=event, source=source, history=[])
    assert text and 'original filename unknown' in text and 'unavailable in this sandbox' in text
    assert path.name not in text and 'terminal tool' not in text
