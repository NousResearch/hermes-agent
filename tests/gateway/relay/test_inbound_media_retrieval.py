"""One-shot inbound retrieval failures stay visible through durable relay admission.

Only connector HTTP/WS and the model boundary are simulated. Localization,
credential-safe retrieval, admission and agent-input preparation are real.
"""
from __future__ import annotations

import asyncio
import json
import logging
import socket
import threading
import urllib.error
from collections import Counter
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest
import websockets

from gateway.config import GatewayConfig, Platform, PlatformConfig
from gateway.relay import media
from gateway.relay.adapter import RelayAdapter
from gateway.relay.adapter_inbound_media import localize_inbound_media
from gateway.relay.descriptor import CapabilityDescriptor
from gateway.relay.media import RelayMediaClient
from gateway.relay.ws_transport import WebSocketRelayTransport, _event_from_wire
from gateway.run import GatewayRunner
from gateway.session_authority import initialize_session_authority
from gateway.session_results import execution_result
from tests.waiting import async_wait_until

PDF = b'%PDF-1.4 synthetic bytes'
MISSING = '[The user sent an attachment (file) that could not be retrieved.]'
PRIVATE_PATH = '/relay/media/private-id?signature=do-not-disclose'


@pytest.fixture
def connector(monkeypatch, tmp_path):
    routes, hits, requests, calls = {}, Counter(), [], []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            pass

        def do_GET(self):
            hits[self.path] += 1
            requests.append((self.path, dict(self.headers)))
            status, body, headers = routes[self.path]
            if status == 0:
                self.connection.shutdown(socket.SHUT_RDWR)
                self.close_connection = True
                return
            if body is None:
                # Echo sensitive request data to prove failure logs do not include it.
                body = (self.path + self.headers.get('Authorization', '')).encode()
            self.send_response(status)
            headers = {'Content-Length': str(len(body)), 'Connection': 'close', **headers}
            for key, value in headers.items():
                if value is not None:
                    self.send_header(key, value)
            self.end_headers()
            self.wfile.write(body)
            self.close_connection = True

    server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f'http://127.0.0.1:{server.server_port}'
    client = RelayMediaClient(base, 'fixture-gateway', 'fixture-secret')
    opener = media.open_credentialed_url

    def recorded_open(req, *, timeout):
        calls.append((req.full_url, req.get_method(), timeout))
        return opener(req, timeout=timeout)

    monkeypatch.setattr(media, 'open_credentialed_url', recorded_open)
    mkstemp = media.tempfile.mkstemp

    def local_temp(**kwargs):
        kwargs.setdefault('dir', tmp_path)
        return mkstemp(**kwargs)

    monkeypatch.setattr(media.tempfile, 'mkstemp', local_temp)
    try:
        yield base, client, routes, hits, requests, calls
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def _wire(base, entries, text='read these'):
    return {
        'text': text, 'message_type': 'document', 'message_id': '1700000000.000100',
        'source': {'platform': 'slack', 'chat_type': 'dm', 'chat_id': 'D-fixture', 'user_id': 'U-fixture'},
        'media_urls': [base + path for path, _mime, _name in entries],
        'media': [{'url': base + path, 'mime': mime, 'filename': name}
                  for path, mime, name in entries],
    }


async def _admit(client, wire, tmp_path, monkeypatch):
    runner = GatewayRunner(GatewayConfig(sessions_dir=tmp_path / 'sessions'))
    authority = await initialize_session_authority(runner, profile_id='default', instance_id='media-retrieval')
    descriptor = CapabilityDescriptor(1, 'slack', 'Fixture', 4096, False, True, True, 'plain', 'chars',
                                      supported_ops=('send', 'edit', 'typing'))
    ready, outgoing, inputs = asyncio.Queue(), [], []

    async def ws_connector(ws):
        await ws.recv()
        await ws.send(json.dumps({'type': 'descriptor', 'descriptor': json.loads(descriptor.to_json())}) + '\n')
        await ready.put(ws)
        async for line in ws:
            frame = json.loads(line)
            outgoing.append(frame)
            if frame['type'] == 'outbound':
                await ws.send(json.dumps({'type': 'outbound_result', 'requestId': frame['requestId'],
                                          'result': {'success': True, 'message_id': 'reply'}}) + '\n')

    async def model_boundary(event, *_args, **_kwargs):
        prepared = await runner._prepare_inbound_message_text(event=event, source=event.source, history=[])
        assert prepared is not None
        inputs.append((event, prepared, [Path(local).read_bytes() for local in event.media_urls
                                        if Path(local).is_file()]))
        execution_result.get()['result'] = {'final_response': 'fixture reply', 'messages': []}
        return 'fixture reply'

    monkeypatch.setattr(runner, '_handle_message_with_agent', model_boundary)
    try:
        async with websockets.serve(ws_connector, '127.0.0.1', 0) as server:
            transport = WebSocketRelayTransport(
                f'ws://127.0.0.1:{server.sockets[0].getsockname()[1]}/relay', 'slack', 'fixture-bot',
                gateway_id='fixture-gateway', upgrade_secret='fixture-secret', reconnect=False)
            adapter = RelayAdapter(PlatformConfig(enabled=True), descriptor, transport)
            adapter._media_client = client
            adapter.gateway_runner = runner
            runner.adapters[Platform.RELAY] = adapter
            runner._wire_adapter_handlers(adapter)
            try:
                assert await adapter.connect()
                ws = await asyncio.wait_for(ready.get(), timeout=5)
                await ws.send(json.dumps({'type': 'inbound', 'event': wire, 'bufferId': 'buf-media'}) + '\n')
                await async_wait_until(lambda: inputs and any(f.get('action', {}).get('content') == 'fixture reply'
                                                             for f in outgoing), timeout=20,
                                       what='the admitted turn and its reply')
                assert len(inputs) == 1
                rows = authority.persistence.admissions.match(request_id=wire['message_id'])
                assert len(rows) == 1
                return inputs[0][0], inputs[0][1], rows[0].payload, inputs[0][2]
            finally:
                await adapter.disconnect()
    finally:
        authority.persistence.close()


@pytest.mark.asyncio
@pytest.mark.parametrize('text', ['', 'read these'])
@pytest.mark.parametrize('failure', ['404', '503', 'timeout', 'wrapped-timeout', 'truncated',
                                   'empty-truncated', 'chunk-truncated', 'connection-closed'])
async def test_one_failed_get_leaves_a_fixed_note_in_admitted_input(
    connector, tmp_path, monkeypatch, caplog, failure, text,
):
    base, client, routes, hits, requests, calls = connector
    routes[PRIVATE_PATH] = {
        '404': (404, None, {}),
        '503': (503, None, {}),
        'timeout': (200, PDF, {}),
        'wrapped-timeout': (200, PDF, {}),
        'truncated': (200, b'%PDF', {'Content-Length': str(len(PDF))}),
        'empty-truncated': (200, b'', {'Content-Length': str(len(PDF))}),
        'chunk-truncated': (200, b'10\r\nshort', {'Content-Length': None, 'Transfer-Encoding': 'chunked'}),
        'connection-closed': (0, b'', {}),
    }[failure]
    if 'timeout' in failure:
        # Fault injection at the opener the product actually calls, not urlopen.
        def timeout_open(req, *, timeout):
            calls.append((req.full_url, req.get_method(), timeout))
            error = TimeoutError(req.full_url + ' must-not-appear-in-logs')
            raise urllib.error.URLError(error) if failure == 'wrapped-timeout' else error

        monkeypatch.setattr(media, 'open_credentialed_url', timeout_open)
    caplog.set_level(logging.WARNING, logger='gateway.relay.media')
    event, prepared, payload, _contents = await _admit(
        client, _wire(base, [(PRIVATE_PATH, 'application/pdf', '/internal/private.pdf')], text),
        tmp_path, monkeypatch)
    assert calls == [(base + PRIVATE_PATH, 'GET', 30.0)], 'exactly one GET with the existing timeout'
    assert hits[PRIVATE_PATH] == (0 if 'timeout' in failure else 1)
    assert event.media_urls == []
    assert event.media_types == event.media_filenames == event.media_text_inlined == []
    expected = text + '\n' + MISSING if text else MISSING
    assert event.text == payload['text'] == expected
    assert MISSING in prepared
    if text:
        assert text in prepared
    assert not list(tmp_path.glob('relay_media_*')), 'failed bytes must not enter the cache'
    warnings = [record for record in caplog.records if record.name == 'gateway.relay.media']
    assert len(warnings) == 1
    assert warnings[0].getMessage() == 'relay media download failed: ' + {
        '404': 'HTTP 404', '503': 'HTTP 503', 'timeout': 'transport error',
        'wrapped-timeout': 'transport error', 'truncated': 'incomplete response',
        'empty-truncated': 'incomplete response', 'chunk-truncated': 'incomplete response',
        'connection-closed': 'incomplete response',
    }[failure]
    exposed = prepared + payload['text'] + caplog.text
    for forbidden in (base, PRIVATE_PATH, 'do-not-disclose', 'fixture-secret',
                      '/internal/private.pdf', 'must-not-appear-in-logs'):
        assert forbidden not in exposed
    assert all(headers['Authorization'].removeprefix('Bearer ') not in exposed for _, headers in requests)


@pytest.mark.asyncio
@pytest.mark.parametrize('mixed', [False, True])
async def test_admission_keeps_successful_file_bytes_and_parallel_metadata(connector, tmp_path, monkeypatch, mixed):
    base, client, routes, hits, requests, calls = connector
    good = '/relay/media/good'
    routes[good] = (200, PDF, {'Content-Disposition': 'attachment; filename="header.pdf"'})
    entries = [(good, 'application/pdf', 'good.pdf')]
    if mixed:
        routes[PRIVATE_PATH] = (404, None, {})
        entries.insert(0, (PRIVATE_PATH, 'image/png', 'missing.png'))
    wire = _wire(base, entries)
    event, prepared, payload, _contents = await _admit(client, wire, tmp_path, monkeypatch)
    assert len(event.media_urls) == 1
    assert _contents == [PDF]  # Captured at model preparation, before turn-input cleanup.
    assert event.media_filenames == ['good.pdf']
    assert event.media_types == ['application/pdf']
    assert event.media_text_inlined == []  # Preserve the legacy unflagged wire representation.
    assert "'good.pdf'" in prepared and 'missing.png' not in prepared
    assert event.text == payload['text'] == 'read these' + ('\n' + MISSING if mixed else '')
    assert (MISSING in prepared) == mixed
    assert [call[1:] for call in calls] == [('GET', 30.0)] * len(entries)
    assert hits == Counter({path: 1 for path, _, _ in entries})
    assert all(headers['Authorization'].startswith('Bearer ') for _, headers in requests)


@pytest.mark.asyncio
async def test_successful_legacy_download_preserves_content_disposition(connector):
    base, client, routes, hits, _requests, _calls = connector
    path = '/relay/media/good'
    routes[path] = (200, PDF, {'Content-Disposition': "attachment; filename*=UTF-8''r%C3%A9sum%C3%A9.pdf"})
    local, name = await client.download_with_name(base + path)
    assert name == 'résumé.pdf' and Path(local).read_bytes() == PDF
    legacy = await client.download(base + path)
    assert Path(legacy).read_bytes() == PDF and legacy != local
    assert hits[path] == 2


@pytest.mark.asyncio
@pytest.mark.parametrize('mode', ['declared-oversize', 'actual-oversize', 'empty', 'invalid-length', 'negative-length'])
async def test_invalid_payload_is_not_cached(connector, monkeypatch, tmp_path, caplog, mode):
    base, client, routes, hits, _requests, calls = connector
    monkeypatch.setattr(media, 'MEDIA_MAX_BYTES', 16)
    body, headers = {
        'declared-oversize': (b'short', {'Content-Length': '17'}),
        'actual-oversize': (b'x' * 17, {'Content-Length': None}),
        'empty': (b'', {}),
        'invalid-length': (b'short', {'Content-Length': 'invalid'}),
        'negative-length': (b'short', {'Content-Length': '-1'}),
    }[mode]
    routes[PRIVATE_PATH] = (200, body, headers)
    assert await client.download(base + PRIVATE_PATH) is None
    assert not list(tmp_path.glob('relay_media_*'))
    assert calls == [(base + PRIVATE_PATH, 'GET', 30.0)] and hits[PRIVATE_PATH] == 1
    assert base not in caplog.text and PRIVATE_PATH not in caplog.text


@pytest.mark.asyncio
async def test_missing_notes_do_not_duplicate_on_relocalization(connector):
    base, client, routes, hits, _requests, _calls = connector
    paths = ['/relay/media/gone-a', '/relay/media/gone-b']
    for path in paths:
        routes[path] = (404, b'not found', {})
    event = _event_from_wire(_wire(base, [(path, 'application/pdf', 'missing.pdf') for path in paths], text=''))
    await localize_inbound_media(event, lambda: client)
    assert event.text == MISSING + '\n' + MISSING
    await localize_inbound_media(event, lambda: client)
    assert event.text == MISSING + '\n' + MISSING
    assert [hits[path] for path in paths] == [1, 1]


@pytest.mark.asyncio
@pytest.mark.parametrize('disabled', [False, True])
async def test_unavailable_client_notes_rehost_but_retains_public_fallback(connector, disabled):
    base, _client, _routes, hits, _requests, calls = connector
    client = RelayMediaClient(base, None, None) if disabled else None
    event = _event_from_wire(_wire(base, [('/relay/media/missing', 'application/pdf', 'missing.pdf'),
                                        ('/public/good.pdf', 'application/pdf', 'public.pdf')]))
    if client:
        # Public GET still runs and fails without credentials. Preserve its URL fallback.
        _routes['/public/good.pdf'] = (404, b'not found', {})
    await localize_inbound_media(event, lambda: client)
    assert event.media_urls == [base + '/public/good.pdf']
    assert event.media_filenames == ['public.pdf']
    assert event.text == 'read these\n' + MISSING
    assert not hits['/relay/media/missing']
    assert len(calls) == int(disabled)


def test_foreign_rehost_warning_contains_only_origin_components(caplog):
    client = RelayMediaClient('https://base-user:base-pass@connector.invalid:9443/private-base?base-secret',
                              'fixture-gateway', 'fixture-secret')
    client._warn_foreign_rehost('https://foreign-user:foreign-pass@other.invalid:8443/relay/media/id?signature=secret')
    assert 'https://other.invalid:8443' in caplog.text
    assert 'https://connector.invalid:9443' in caplog.text
    for forbidden in ('foreign-user', 'foreign-pass', 'base-user', 'base-pass', 'private-base',
                      'base-secret', 'signature=secret'):
        assert forbidden not in caplog.text
