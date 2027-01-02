"""ACP prompt blocks reach canonical admission with the same conversion main's server uses."""
import base64
import json
import logging

import pytest
from acp.schema import (
    Annotations, EmbeddedResourceContentBlock, ImageContentBlock, ResourceContentBlock, TextContentBlock,
    TextResourceContents,
)

from acp_adapter.gateway_server import GatewayACPAgent

_ONE_PX_PNG = bytes.fromhex(
    "89504e470d0a1a0a0000000d49484452000000010000000108060000001f15c4"
    "890000000a49444154789c6300010000000500010d0a2db40000000049454e44ae426082"
)


class _Client:
    def __init__(self, agent):
        self.calls = []
        self.agent = agent

    async def rpc(self, method, **params):
        self.calls.append((method, params))
        self.agent._terminals['adm-1'] = {}
        return {'admission_id': 'adm-1'}


@pytest.mark.asyncio
async def test_image_prompt_is_staged_in_profile_cache_and_submitted_as_attachment(tmp_path, monkeypatch):
    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    from gateway.platforms.base import get_image_cache_dir
    agent = GatewayACPAgent()
    agent._gateway = _Client(agent)
    agent._snapshots['s'] = {}
    response = await agent.prompt([
        TextContentBlock(type='text', text='What is in this image?'),
        ImageContentBlock(type='image', data=base64.b64encode(_ONE_PX_PNG).decode(), mimeType='image/png'),
    ], 's')
    assert response.stop_reason == 'end_turn'
    ((method, params),) = agent._gateway.calls
    assert method == 'prompt.submit'
    assert params['text'] == 'What is in this image?'
    (attachment,) = params['attachments']
    assert attachment['mime'] == 'image/png'
    staged = tmp_path.joinpath(attachment['path'])
    assert staged.parent == get_image_cache_dir().resolve()
    assert staged.read_bytes() == _ONE_PX_PNG


@pytest.mark.asyncio
async def test_text_only_prompt_keeps_plain_submit(tmp_path, monkeypatch):
    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    agent = GatewayACPAgent()
    agent._gateway = _Client(agent)
    agent._snapshots['s'] = {}
    await agent.prompt([TextContentBlock(type='text', text='hello')], 's')
    ((_, params),) = agent._gateway.calls
    assert params['text'] == 'hello' and 'attachments' not in params


def _one_block_of_each_kind(audience):
    """One block per kind the adapter reads, each annotated for ``audience``."""
    note = Annotations(audience=audience)
    return [
        TextContentBlock(type='text', text='NOTE', annotations=note),
        ImageContentBlock(type='image', data=base64.b64encode(_ONE_PX_PNG).decode(), mimeType='image/png',
                          annotations=note),
        ResourceContentBlock(type='resource_link', name='NOTE', uri='https://example.invalid/note', annotations=note),
        EmbeddedResourceContentBlock(type='resource', annotations=note,
                                     resource=TextResourceContents(uri='file:///x/NOTE.txt', text='NOTE')),
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize('audience', [['user'], None, [], ['assistant'], ['user', 'assistant']])
async def test_blocks_annotated_for_the_user_only_are_not_submitted(tmp_path, monkeypatch, audience):
    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    agent = GatewayACPAgent()
    agent._gateway = _Client(agent)
    agent._snapshots['s'] = {}
    await agent.prompt([TextContentBlock(type='text', text='ask'), *_one_block_of_each_kind(audience)], 's')
    ((_, params),) = agent._gateway.calls
    if audience == ['user']:
        assert params['text'] == 'ask' and 'attachments' not in params
    else:
        assert params['text'].startswith('ask\nNOTE\n') and params['text'].count('[Attached file:') == 2
        assert len(params['attachments']) == 1


@pytest.mark.asyncio
async def test_prompt_with_only_user_blocks_ends_without_a_turn(tmp_path, monkeypatch):
    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    agent = GatewayACPAgent()
    agent._gateway = _Client(agent)
    agent._snapshots['s'] = {}
    response = await agent.prompt(_one_block_of_each_kind(['user']), 's')
    assert response.stop_reason == 'end_turn' and agent._gateway.calls == []


@pytest.fixture
def image_host():
    """A real HTTP server on loopback serving one PNG (the editor's remote image URL)."""
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            body = _ONE_PX_PNG if self.path == '/pic' else b'<html>not found</html>'
            self.send_response(200 if self.path == '/pic' else 404)
            self.send_header('Content-Type', 'image/png' if self.path == '/pic' else 'text/html')
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f'http://127.0.0.1:{server.server_port}'
    finally:
        server.shutdown()
        server.server_close()


def _allow_loopback(monkeypatch, allowed):
    from utils import url_safety
    monkeypatch.setenv('HERMES_ALLOW_PRIVATE_URLS', 'true' if allowed else 'false')
    url_safety._reset_allow_private_cache()


@pytest.mark.asyncio
async def test_remote_image_url_reaches_admission_as_an_image_attachment(tmp_path, monkeypatch, image_host):
    """#134889 ACP-16: main's in-process server handed the model a remote image as an image part; the
    gateway path admits only staged bytes, so the adapter fetches it (SSRF-guarded) and stages it."""
    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    _allow_loopback(monkeypatch, True)
    agent = GatewayACPAgent()
    agent._gateway = _Client(agent)
    agent._snapshots['s'] = {}
    await agent.prompt([TextContentBlock(type='text', text='describe'),
                        ImageContentBlock(type='image', data='', uri=f'{image_host}/pic', mimeType='image/png')], 's')
    ((_, params),) = agent._gateway.calls
    assert params['text'] == 'describe'
    (attachment,) = params['attachments']
    assert attachment['mime'] == 'image/png'
    from pathlib import Path
    assert Path(attachment['path']).read_bytes() == _ONE_PX_PNG


@pytest.mark.asyncio
@pytest.mark.parametrize('path, allowed', [('/pic', False), ('/missing', True)], ids=['ssrf-blocked', 'http-404'])
async def test_a_remote_image_that_cannot_be_fetched_stays_a_text_note(tmp_path, monkeypatch, image_host, path, allowed):
    """A private address (SSRF guard) or a failed download never fails the prompt: the model still gets
    the URL as text, as before."""
    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    _allow_loopback(monkeypatch, allowed)
    agent = GatewayACPAgent()
    agent._gateway = _Client(agent)
    agent._snapshots['s'] = {}
    await agent.prompt([TextContentBlock(type='text', text='describe'),
                        ImageContentBlock(type='image', data='', uri=f'{image_host}{path}', mimeType='image/png')], 's')
    ((_, params),) = agent._gateway.calls
    assert 'attachments' not in params
    assert params['text'].startswith('describe\n[Image attached: ') and f'{image_host}{path}' in params['text']


# -- Through the SDK's own dispatcher: one unparseable block never rejects the prompt (#181008)


class _Wire:
    """The agent's stdio writer: records every JSON-RPC frame the SDK dispatcher sends."""

    def __init__(self):
        self.frames = []

    def write(self, data):
        self.frames.append(json.loads(data))

    async def drain(self):
        pass


def _dispatched_agent(tmp_path, monkeypatch):
    """A real ``GatewayACPAgent`` behind the connection + router ``acp.run_agent`` builds."""
    from types import SimpleNamespace

    from acp.agent.router import build_agent_router
    from acp.connection import Connection

    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    agent = GatewayACPAgent()
    agent._gateway = _Client(agent)
    agent._snapshots['s'] = {}
    wire = _Wire()
    connection = Connection(build_agent_router(agent, use_unstable_protocol=True), wire, None, listening=False)
    agent.on_connect(SimpleNamespace(_conn=connection))
    return agent, connection, wire


async def _dispatch(connection, method, params):
    """One request through the SDK's request runner (what its dispatcher calls): ``(error code, result)``."""
    from acp.exceptions import RequestError

    try:
        result = await connection._run_request({'jsonrpc': '2.0', 'id': 1, 'method': method, 'params': params})
    except RequestError as exc:
        return exc.code, None
    return None, result


@pytest.mark.asyncio
@pytest.mark.parametrize('block, note', [
    ({'type': 'resource_link', 'uri': 'C:\\Users\\me\\attachments\\attachment-001.zip'}, 'attachment-001.zip'),
    ({'type': 'video', 'uri': 'https://example.test/clip.mp4'}, '[Unsupported ACP content block omitted: type=video]'),
], ids=['resource-link-without-name', 'unknown-content-type'])
async def test_unparseable_prompt_block_degrades_to_a_text_note_instead_of_rejecting_the_prompt(
        tmp_path, monkeypatch, block, note):
    """#181008: Open Design 0.27.4 omits ``ResourceLink.name``; the strict schema rejected the whole
    ``session/prompt`` with -32602 and the run died non-retryably. The prompt now runs, the block as text."""
    agent, connection, wire = _dispatched_agent(tmp_path, monkeypatch)
    try:
        code, response = await _dispatch(connection, 'session/prompt', {
            'sessionId': 's', 'prompt': [{'type': 'text', 'text': 'see attached'}, block]})
    finally:
        await connection.close()
    assert code is None and response == {'stopReason': 'end_turn'}
    ((_, submitted),) = agent._gateway.calls
    assert submitted['text'].startswith('see attached') and note in submitted['text']
    assert 'attachments' not in submitted
    assert wire.frames[-1].get('error') is None and wire.frames[-1]['result'] == {'stopReason': 'end_turn'}


@pytest.mark.asyncio
async def test_a_block_omitted_from_the_prompt_is_never_dumped_into_the_logs(tmp_path, monkeypatch, caplog):
    """The rejected block can carry base64 media or private paths: the warning keeps metadata only."""
    _, connection, _wire = _dispatched_agent(tmp_path, monkeypatch)
    try:
        with caplog.at_level(logging.WARNING):
            code, _response = await _dispatch(connection, 'session/prompt', {
                'sessionId': 's', 'prompt': [{'type': 'image', 'data': 'SECRET_BASE64_PAYLOAD'}]})
    finally:
        await connection.close()
    assert code is None
    assert 'SECRET_BASE64_PAYLOAD' not in caplog.text
    assert 'type=' in caplog.text and 'keys=' in caplog.text


@pytest.mark.asyncio
@pytest.mark.parametrize('method, params', [
    ('session/prompt', {'prompt': [{'type': 'text', 'text': 'no session'}]}),
    ('session/prompt', {'sessionId': 's', 'prompt': 'not a list'}),
    ('session/new', {}),
], ids=['session-prompt-without-session-id', 'prompt-not-a-list', 'other-rpc-malformed-params'])
async def test_a_request_that_is_itself_malformed_still_raises_invalid_params(tmp_path, monkeypatch, method, params):
    """Leniency is scoped to the prompt's content blocks: a bad envelope still gets -32602."""
    _, connection, wire = _dispatched_agent(tmp_path, monkeypatch)
    try:
        code, _response = await _dispatch(connection, method, params)
    finally:
        await connection.close()
    assert code == -32602
    assert wire.frames[-1]['error']['code'] == -32602
