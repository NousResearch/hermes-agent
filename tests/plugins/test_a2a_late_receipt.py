"""A real HTTP deadline, isolated peer homes, and one deterministic handler (no model)."""
import asyncio
import json
import multiprocessing
import os
import secrets
import socket
import urllib.error

import pytest
from contextlib import contextmanager
from pathlib import Path

from plugins.platforms.a2a import protocol, tools


def _serve(home, port, credential, stranger, ready, returned, release, finished, stop, plain_reply=None, short_response: str | None = None):
    os.environ.update(HERMES_HOME=str(home), A2A_HOST="127.0.0.1", A2A_PORT=str(port),
                      A2A_PEER_TOKENS=f"author:{credential},neighbor:{stranger}",
                      A2A_TRUSTED_PEERS="author,neighbor", A2A_REPLY_TIMEOUT="2")
    from gateway.config import PlatformConfig
    from plugins.platforms.a2a.adapter import A2AAdapter

    if short_response:
        # Cut only the SendMessage response of this spawned loopback fixture. The caller
        # and GetTask reader both use the unmodified HTTP implementation.
        from plugins.platforms.a2a import adapter as transport
        class ShortSubmitResponse(transport.A2ARequestHandler):
            def _json(self, code, payload):
                if self.command != 'POST' or 'task' not in (payload.get('result') or {}):
                    return super()._json(code, payload)
                body = json.dumps(payload).encode()
                self.send_response(code)
                self.send_header('Content-Type', 'application/json')
                if short_response == 'short-read':
                    self.send_header('Transfer-Encoding', 'chunked')
                    self.end_headers()
                    self.wfile.write(f'{len(body):x}\r\n'.encode() + body[:len(body)//2])
                else:
                    # Valid JSON bytes alone do not prove the declared response was complete.
                    self.send_header('Content-Length', str(len(body) + 2))
                    self.end_headers()
                    self.wfile.write(body)
                self.close_connection = True
        transport.A2ARequestHandler = ShortSubmitResponse

    class ObservedAdapter(A2AAdapter):
        # Observe return boundaries; neither the waiter nor its store is a test double.
        def _rpc_message_send(self, req_id, params, peer, agent=None, v1_response=False):
            (home / 'last-wire.json').write_text(json.dumps({'id': req_id, 'params': params}))
            try:
                return super()._rpc_message_send(req_id, params, peer, agent=agent, v1_response=v1_response)
            finally:
                returned.set()

        def _receipt_get(self, req_id, params, peer, agent):
            packet = super()._receipt_get(req_id, params, peer, agent)
            # Fault injection is solely at the outgoing wire boundary. The real
            # receiver/read store ran; the client must reject each bad packet.
            fault = home / 'fault'
            if fault.exists() and 'result' in packet:
                mode = fault.read_text()
                result = packet['result']
                if mode == 'rpc': packet['id'] = 'wrong-rpc'
                if mode == 'task': result['id'] = 'wrong-task'
                if mode == 'context': result['contextId'] = 'wrong-context'
                if mode == 'binding': result['metadata'] = {}
                if mode == 'state': result['status']['state'] = 'not-a-state'
                if mode == 'artifact': result['artifacts'][0]['parts'][0]['text'] = 'not the final'
                if mode == 'empty': result['status'].pop('message', None)
            return packet

        async def on_processing_complete(self, event, outcome):
            await super().on_processing_complete(event, outcome)
            finished.set()

    async def run():
        adapter = ObservedAdapter(PlatformConfig(enabled=True, extra={'port': port}))
        async def public_job(event):
            with (home / 'effects').open('a') as f:
                f.write(event.message_id + '\n')
            # A deferred-only fixture operation may decline the ordinary synchronous call.
            if plain_reply is not None and not getattr(event, '_a2a_result', None):
                return plain_reply
            assert await asyncio.to_thread(release.wait, 30), 'fixture release missing'
            return 'public-result:' + event.message_id
        adapter.set_message_handler(public_job)
        assert await adapter.connect()
        ready.set()
        try:
            await asyncio.to_thread(stop.wait, 60)
        finally:
            await adapter.disconnect()
    asyncio.run(run())


@contextmanager
def _receiver(home, port, credential, stranger, *, plain_reply=None, short_response: str | None = None):
    ctx = multiprocessing.get_context('spawn')
    ready, returned, release, finished, stop = (ctx.Event() for _ in range(5))
    proc = ctx.Process(target=_serve, args=(home, port, credential, stranger, ready, returned, release, finished, stop, plain_reply, short_response))
    proc.start()
    try:
        assert ready.wait(20), 'native receiver did not bind'
        yield returned, release, finished
    finally:
        release.set()
        stop.set()
        proc.join(20)
        assert proc.exitcode == 0


def _cold_reader(home, context, request, conn):
    os.environ['HERMES_HOME'] = str(home)
    conn.send(tools.a2a_history({'context_id':context, 'request_id':request}))
    conn.close()


def test_sender_history_recovers_late_terminal_without_a_second_dispatch(tmp_path, monkeypatch, record_property):
    sender, receiver = tmp_path/'sender', tmp_path/'receiver'
    sender.mkdir(); receiver.mkdir()
    monkeypatch.setenv('HERMES_HOME', str(sender))
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        port = sock.getsockname()[1]
    url = f'http://127.0.0.1:{port}'
    credential, stranger = secrets.token_hex(18), secrets.token_hex(18)
    (sender/'config.yaml').write_text(json.dumps({'a2a_agents': {'fixture': {
        'url': url, 'timeout': 1, 'auth': {'type': 'bearer', 'token': credential}}}}))
    context = protocol.new_context_id()
    with _receiver(receiver, port, credential, stranger) as (returned, release, finished):
        report = tools.a2a_call({'agent': 'fixture', 'message': 'public calculation', 'context_id': context})
        assert 'timed out' in report.lower(), report
        assert returned.wait(10), 'receiver reply window did not close'
        request = protocol.load_conversation(context)[0]['task_id']
        wire = json.loads((receiver/'last-wire.json').read_text())
        assert wire['id'] == request and wire['params']['message']['contextId'] == context
        task, = (receiver/'effects').read_text().splitlines()
        final = 'public-result:' + task
        assert request in report and context in report
        args = {'context_id': context, 'request_id': request}
        ref = wire['params']['metadata']['urn:hermes:a2a:result-receipt:v1']
        assert (ref['contextId'], ref['requestId'], ref['taskId'], ref['messageId']) == (
            context, request, task, wire['params']['message']['messageId'])
        for name in ('contextId', 'requestId', 'taskId', 'messageId'):
            record_property(name, ref[name])
        headers = {'Authorization': 'Bearer ' + credential}
        send = {'jsonrpc':'2.0', 'method':'SendMessage', **wire}
        get = {'jsonrpc':'2.0', 'id':'public-read', 'method':'GetTask',
               'params':{'taskId': task, 'metadata':wire['params']['metadata']}}
        assert protocol.STATE_WORKING in tools.a2a_history(args)
        ordinary = tools.a2a_history({'context_id': context})
        assert final not in ordinary and request in ordinary
        repeated = tools._http_post_json(url, send, headers, 3)
        assert protocol.unwrap_send_message_response(repeated['result'])['status']['state'] == protocol.STATE_WORKING
        assert (receiver/'effects').read_text().splitlines() == [task]
        release.set()
        assert finished.wait(12), 'native processing did not finish'
        assert (receiver/'effects').read_text().splitlines() == [task]
    # No successful terminal recovery until AFTER receiver restart; no old in-memory TaskStore.
    with _receiver(receiver, port, credential, stranger):
        with pytest.raises(urllib.error.HTTPError) as refusal:
            tools._http_post_json(url, get, {}, 3)
        assert refusal.value.code == 401
        peer_refusal = tools._http_post_json(url, get, {'Authorization':'Bearer ' + stranger}, 3)
        assert peer_refusal['error']['code'] == protocol.ERR_TASK_NOT_FOUND and 'result' not in peer_refusal
        for key in ('requestId', 'contextId', 'messageId', 'taskId'):
            bad = json.loads(json.dumps(get))
            bad['params']['metadata']['urn:hermes:a2a:result-receipt:v1'][key] = 'mismatch'
            assert tools._http_post_json(url, bad, headers, 3)['error']['code'] == protocol.ERR_TASK_NOT_FOUND
        assert 'Error:' in tools.a2a_history({**args, 'context_id':'different'})
        wrong_route = {**get, 'params': {**get['params'], 'tenant':'different-tenant'}}
        assert 'error' in tools._http_post_json(url, wrong_route, headers, 3)
        from plugins.platforms.a2a import receipts
        rerpc = json.loads(json.dumps(send)); rerpc['id'] = 'second-rpc-id'
        rerpc['params']['metadata'][receipts.EXT] = receipts.reference(rerpc['id'], context, ref['messageId'])
        assert 'error' in tools._http_post_json(url, rerpc, headers, 3)
        no_extension = json.loads(json.dumps(send)); no_extension['params'].pop('metadata')
        assert 'error' in tools._http_post_json(url, no_extension, headers, 3)
        changed = json.loads(json.dumps(send))
        changed['params']['message']['parts'][0]['text'] = 'different public job'
        assert 'error' in tools._http_post_json(url, changed, headers, 3)
        for mode in ('rpc', 'task', 'context', 'binding', 'state', 'artifact', 'empty'):
            (receiver/'fault').write_text(mode)
            assert tools.a2a_history(args).startswith('Error:'), mode
            assert final not in tools.a2a_history({'context_id': context}), mode
        (receiver/'fault').write_text('valid')
        history = tools.a2a_history(args)
        assert final in history, f'sender recovery after both deadlines: {history}'
        assert request in history and context in history and task in history
        assert tools.a2a_history(args) == history
        replay = tools._http_post_json(url, {'jsonrpc':'2.0', 'method':'SendMessage', **wire},
                                       {'Authorization': 'Bearer ' + credential}, 3)
        recovered = protocol.unwrap_send_message_response(replay['result'])
        assert recovered['id'] == task and recovered['status']['state'] == protocol.STATE_COMPLETED
        assert tools._reply_text_from_result(recovered) == final
        assert (receiver/'effects').read_text().splitlines() == [task]
    # No receiver is running. Both exact and ordinary sender history still have a single final.
    assert tools.a2a_history({'context_id':context, 'request_id':request}) == history
    assert tools.a2a_history({'context_id':context}).count(final) == 1
    child = multiprocessing.get_context('spawn')
    read, write = child.Pipe(duplex=False)
    proc = child.Process(target=_cold_reader, args=(sender, context, request, write))
    proc.start(); write.close()
    try:
        assert read.poll(10) and read.recv() == history
    finally:
        read.close(); proc.join(15)
    assert proc.exitcode == 0
    record_property('handler_effects', len((receiver/'effects').read_text().splitlines()))
    record_property('cold_reader_after_peer_exit', True)


def test_capability_advertised_only_to_an_eligible_reader(tmp_path):
    home = tmp_path/'receiver'; home.mkdir()
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0)); port = sock.getsockname()[1]
    key, other = secrets.token_hex(18), secrets.token_hex(18)
    uri = 'urn:hermes:a2a:result-receipt:v1'
    with _receiver(home, port, key, other):
        url = f'http://127.0.0.1:{port}'
        def offered(headers):
            caps = tools._fetch_card(url, headers, 2)['capabilities']
            return uri in [entry['uri'] for entry in caps.get('extensions', [])]
        assert offered({'Authorization': 'Bearer ' + key})
        assert not offered({})  # public discovery is not proof the caller can use this extension


def test_recovery_never_interprets_a_claim_as_permission_to_retry(tmp_path, monkeypatch):
    from plugins.platforms.a2a import receipts
    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    ref = receipts.reference('public-request', 'public-context', 'public-message')
    route = ['public-reader', '', '']
    assert receipts.reserve('in', ref, route, 'public-payload-fingerprint')[0]
    # Each operation reopens the store. An interrupted reservation has no terminal to invent.
    fresh, row = receipts.reserve('in', ref, route, 'public-payload-fingerprint')
    assert not fresh and row['state'] == protocol.STATE_WORKING and row['text'] == ''
    with pytest.raises(ValueError):
        receipts.reserve('in', ref, route, 'different-public-input')
    with pytest.raises(ValueError):
        receipts.finish('in', ref, protocol.STATE_COMPLETED, '')
    assert receipts.finish('in', ref, protocol.STATE_COMPLETED, 'first terminal')
    assert not receipts.finish('in', ref, protocol.STATE_COMPLETED, 'first terminal')
    with pytest.raises(ValueError):
        receipts.finish('in', ref, protocol.STATE_COMPLETED, 'contradictory terminal')
    saved = receipts.lookup('in', 'public-request', 'public-context')
    assert saved is not None and saved['text'] == 'first terminal'
