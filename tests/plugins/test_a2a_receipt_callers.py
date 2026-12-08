"""Native loopback callers: deferred receipts belong to the direct-call contract only."""
import json
import secrets
import socket
from contextlib import ExitStack
from types import SimpleNamespace

import pytest

from plugins.platforms.a2a import protocol, receipts, tools
from tests.plugins.test_a2a_late_receipt import _receiver


@pytest.fixture
def peers(tmp_path, monkeypatch):
    sender = tmp_path / 'sender'
    sender.mkdir()
    monkeypatch.setenv('HERMES_HOME', str(sender))
    configured = {}
    with ExitStack() as stack:
        def start(name, *, plain_reply=None):
            home = tmp_path / name
            home.mkdir()
            with socket.socket() as sock:
                sock.bind(('127.0.0.1', 0))
                port = sock.getsockname()[1]
            token = secrets.token_hex(18)
            url = f'http://127.0.0.1:{port}'
            returned, release, finished = stack.enter_context(
                _receiver(home, port, token, secrets.token_hex(18), plain_reply=plain_reply))
            configured[name] = {'url': url, 'auth': {'type': 'bearer', 'token': token},
                                'timeout': 10, 'capabilities': ['public-lookup']}
            (sender / 'config.yaml').write_text(json.dumps({'a2a_agents': configured}))
            card = tools._fetch_card(url, {'Authorization': 'Bearer ' + token}, 4)
            assert receipts.EXT in {item['uri'] for item in card['capabilities']['extensions']}
            return SimpleNamespace(url=url, home=home, returned=returned, release=release, finished=finished)
        yield start


@pytest.fixture
def wire(monkeypatch):
    # Observe both native HTTP helpers AFTER the real exchange. Never substitute a response.
    events = []
    def observe(original, bound):
        def call(url, body, headers, timeout):
            packet = original(url, body, headers, timeout)
            result = protocol.unwrap_send_message_response(packet if bound else packet['result'])
            events.append((url.rstrip('/'), body['method'], body['id'],
                           receipts.EXT in body['params'].get('metadata', {}), result['status']['state']))
            return packet
        return call
    for name in ('_http_post_json', '_bound_post'):
        monkeypatch.setattr(tools, name, observe(getattr(tools, name), name == '_bound_post'))
    return events


def test_direct_working_is_a_receipt_not_failure_or_resubmission(peers, wire, record_property):
    deferred = peers('deferred', plain_reply='Error: deferred lookup requires a receipt')
    ctx = protocol.new_context_id()
    reply = tools.a2a_call({'agent': 'deferred', 'message': 'public lookup', 'context_id': ctx})
    assert len(wire) == 1
    _, method, request, negotiated, state = wire[0]
    assert (method, negotiated, state) == ('SendMessage', True, protocol.STATE_WORKING)
    assert ' · working]' in reply and 'a2a_history(' in reply and request in reply and ctx in reply
    assert not deferred.finished.is_set()
    arg = {'context_id': ctx, 'request_id': request}
    assert protocol.STATE_WORKING in tools.a2a_history(arg)
    deferred.release.set()
    assert deferred.finished.wait(10)
    effect, = (deferred.home / 'effects').read_text().splitlines()
    final = tools.a2a_history(arg)
    assert 'public-result:' + effect in final and protocol.STATE_COMPLETED in final
    assert tools.a2a_history(arg) == final
    assert [e[1] for e in wire] == ['SendMessage', 'GetTask', 'GetTask']
    assert (deferred.home / 'effects').read_text().splitlines() == [effect]
    record_property('direct_wire_states', ','.join(e[4] for e in wire))
    record_property('handler_effects', 1)


@pytest.mark.parametrize('mode', ['first', 'best', 'all'])
def test_fanout_uses_ordinary_calls_even_when_both_peers_offer_receipts(mode, peers, wire, monkeypatch, record_property):
    # Under a negotiated send the first peer stays busy past its real reply window. Under a
    # plain send its application explicitly declines the deferred-only operation. The second
    # service can answer synchronously. One native pool slot fixes reply order without sleeps.
    early = peers('deferred', plain_reply='Error: deferred lookup requires a receipt')
    ready = peers('ready')
    ready.release.set()
    monkeypatch.setattr(tools, '_ORCHESTRATE_MAX_WORKERS', 1)
    ctx = protocol.new_context_id()
    reply = tools.a2a_orchestrate({'capability': 'public-lookup', 'message': 'public lookup',
                                   'mode': mode, 'context_id': ctx})
    record_property('returned_states_in_order', ','.join(e[4] for e in wire))
    record_property('negotiated_in_order', ','.join(str(e[3]) for e in wire))
    assert wire and wire[0][0] == early.url
    assert 'a2a_history(' not in reply, 'fan-out ranked or emitted a negotiated pending receipt: ' + reply
    if mode in ('first', 'best'):
        assert reply.startswith(f'[{mode}: ready]\npublic-result:')
    else:
        assert '--- deferred ---\nError: deferred lookup requires a receipt' in reply
        assert '--- ready ---\npublic-result:' in reply
    assert [(u, method, ext) for u, method, _, ext, _ in wire] == [
        (early.url, 'SendMessage', False), (ready.url, 'SendMessage', False)]
    for peer, (_, _, request, _, _) in zip((early, ready), wire, strict=True):
        effect, = (peer.home / 'effects').read_text().splitlines()
        envelope = json.loads((peer.home / 'last-wire.json').read_text())
        assert envelope['id'] == request and receipts.EXT not in envelope['params'].get('metadata', {})
        assert receipts.lookup('out', request, ctx) is None
        if peer is ready:
            assert 'public-result:' + effect in reply
    record_property('handler_effects', 'deferred=1,ready=1')
