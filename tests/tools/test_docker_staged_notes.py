"""Check staged file hints through the adapter, Desktop and capture entry points."""

import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from agent.context_references import preprocess_context_references
from gateway.config import GatewayConfig, Platform, PlatformConfig
from gateway.platforms.base import CachedMedia
from gateway.platforms.event import MessageEvent
from gateway.run import GatewayRunner
from gateway.session import SessionSource
from hermes_constants import reset_hermes_home_override, set_hermes_home_override
from plugins.platforms.telegram.adapter import TelegramAdapter
from tools.computer_use.backend import CaptureResult, UIElement
from tools.computer_use.tool import _capture_response


@pytest.fixture(params=['session', 'persistent', 'local'])
def backend(request, tmp_path, monkeypatch):
    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    monkeypatch.setenv('TERMINAL_ENV', 'local' if request.param == 'local' else 'docker')
    monkeypatch.setenv('TERMINAL_CONTAINER_PERSISTENT', str(request.param == 'persistent'))
    return request.param


@pytest.mark.asyncio
@pytest.mark.parametrize('kind', ['reply', 'document', 'image'])
async def test_telegram_note(tmp_path, backend, kind, monkeypatch):
    image = kind == 'image'
    path = tmp_path / 'cache' / ('images' if image else 'documents') / 'file'
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('reply')
    cached = CachedMedia(str(path), 'image/png' if image else 'text/plain', 'image' if image else 'document', path.name)
    adapter = object.__new__(TelegramAdapter)
    monkeypatch.setattr(adapter, '_download_observed_media', AsyncMock(return_value=('ok', cached)))
    source = SessionSource(platform=Platform.TELEGRAM, chat_id='test', chat_type='dm', user_id='42')
    event = MessageEvent(text='summarize this', source=source)
    if kind == 'reply':
        runner = object.__new__(GatewayRunner)
        runner.config = GatewayConfig(platforms={Platform.TELEGRAM: PlatformConfig(enabled=True, token='fake')})
        runner.adapters = {}
        runner._session_model_overrides = {}
        await adapter._cache_replied_media(SimpleNamespace(reply_to_message=object()), event)
        text = await runner._prepare_inbound_message_text(event=event, source=source, history=[])
        assert text and 'Replied-to' in text
        if backend != 'session':
            assert f"[Replied-to document 'file' saved at: {path}]" in text
    else:
        await adapter._cache_observed_media(SimpleNamespace(), event)
        text = event.text
        assert ('this path' in text) == (backend != 'session')
    assert event.media_urls == [str(path)]
    if backend == 'session':
        assert 'unavailable' in text and 'saved at:' not in text and str(path) not in text
    else:
        assert (str(path) if backend == 'local' else '/root/.hermes/cache/') in text


def test_launch_home_paste(tmp_path, backend):
    path = tmp_path / 'composer-pastes/pasted_content_1234_abcd.txt'
    path.parent.mkdir(exist_ok=True)
    path.write_text('line\n' * 4000)
    routed = tmp_path / 'profiles/second'
    routed.mkdir(parents=True)
    token = set_hermes_home_override(routed)
    try:
        text = preprocess_context_references(f'Check @file:{path}', cwd=routed, context_length=1000).message
    finally:
        reset_hermes_home_override(token)
    if backend == 'session':
        assert 'unavailable' in text and str(path) not in text and 'read_file' not in text
    else:
        assert str(path) in text and 'read_file' in text


def test_exec_stdout(backend):
    from tools.code_execution_tool import MAX_STDOUT_BYTES, _truncate_stdout_text
    _, meta = _truncate_stdout_text('x' * (MAX_STDOUT_BYTES + 1))
    assert ('stdout_spill_path' in meta) == (backend != 'session')
    assert ('read_file' in meta['warning']) == (backend != 'session')


def test_hook_preview(backend, tmp_path):
    from agent.hook_output_spill import spill_if_oversized
    text = spill_if_oversized('start' + 'x' * 20000, config={'enabled': True, 'max_chars': 100, 'preview_head': 20})
    assert 'start' in text and (str(tmp_path) in text) == (backend != 'session')


def test_elements(backend):
    cap = CaptureResult('ax', 640, 480, elements=[UIElement(i, 'button', 'test') for i in [1, 2]])
    result = json.loads(_capture_response(cap, max_elements=1))
    if backend == 'session':
        assert 'elements_file' not in result and 'app=' in result['summary']
        assert 'read_file' not in result['summary'] and 'search_files' not in result['summary']
    else:
        assert result['elements_file'] in result['summary']
