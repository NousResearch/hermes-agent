"""Cross-gateway handoffs from delegation reports in an already settled ordinary room."""
import asyncio
from contextlib import ExitStack
from http.server import BaseHTTPRequestHandler
import json
import threading
import uuid

import pytest

from tests.gateway.fixtures.local_recovery_probe import daemon, rpc, websocket
from tests.gateway.test_session_group_peer_daemons import (
    _create, _invite, _register, _room_link, _send, _wait_rpc, gateways as _gateways,
)

gateways = _gateways

pytestmark = pytest.mark.live_system_guard_bypass


class DelegatingModel(BaseHTTPRequestHandler):
    """Only the child request learns the result. Both children wait until the room releases its slot."""

    def log_message(self, *args):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        messages = body.get('messages', [])
        latest = str(next((m['content'] for m in reversed(messages) if m['role'] == 'user'), ''))
        server = self.server
        message = {'role': 'assistant', 'content': '(pass)'}
        reason = 'stop'
        if server.return_marker in latest and server.is_host:
            # The reviewer explicitly addressed this reply to the original reporter. A PASS
            # terminates the exchange and must not redispatch an older mention.
            server.returned.set()
        elif not server.is_host and server.question in latest:
            server.answered += 1
            message['content'] = '@host ' + server.return_marker
        elif server.secret in latest:
            message['content'] = 'Verified ' + server.secret + (' @reviewer ' + server.question if server.is_host else '')
        elif 'CHECK_THE_CHILD' in latest:
            server.child_started.set()
            if server.release.wait(150):
                message['content'] = server.secret
        elif messages and messages[-1]['role'] == 'tool':
            message['content'] = 'I delegated the check.'
        elif 'CHECK_BOTH' in latest and not server.spawned:
            calls = [tool.get('function', {}).get('name') for tool in body.get('tools', [])]
            if 'delegate_task' in calls:
                server.spawned = True
                message = {'role': 'assistant', 'content': None, 'tool_calls': [{
                    'id': 'call_' + uuid.uuid4().hex, 'type': 'function',
                    'function': {'name': 'delegate_task', 'arguments': json.dumps({
                        'tasks': [{'goal': 'CHECK_THE_CHILD', 'context': 'Return the check result.'}]})}}]}
                reason = 'tool_calls'
        payload = {'id': 'fixture', 'object': 'chat.completion', 'model': 'room-model',
                   'choices': [{'index': 0, 'message': message, 'finish_reason': reason}],
                   'usage': {'prompt_tokens': 30, 'completion_tokens': 10, 'total_tokens': 40}}
        if body.get('stream'):
            delta = dict(message)
            if delta.get('tool_calls'):
                delta['tool_calls'] = [dict(delta['tool_calls'][0], index=0)]
            chunks = [{'index': 0, 'delta': delta, 'finish_reason': None},
                      {'index': 0, 'delta': {}, 'finish_reason': reason}]
            data = ''.join('data: ' + json.dumps({'id': 'fixture', 'object': 'chat.completion.chunk',
                'model': 'room-model', 'choices': [choice]}) + '\n\n' for choice in chunks)
            content, mime = (data + 'data: [DONE]\n\n').encode(), 'text/event-stream'
        else:
            content, mime = json.dumps(payload).encode(), 'application/json'
        self.send_response(200)
        self.send_header('Content-Type', mime)
        self.send_header('Content-Length', str(len(content)))
        self.end_headers()
        self.wfile.write(content)


def test_settled_room_handoff_to_member_with_its_own_child_outstanding(gateways):
    g = gateways(handler=DelegatingModel)
    nodes = [(g.home, g.home_model), (g.target, g.target_model)]
    question, return_marker = 'question-' + uuid.uuid4().hex, 'reply-' + uuid.uuid4().hex
    for home, model in nodes:
        model.RequestHandlerClass = DelegatingModel
        model.spawned = False
        model.is_host, model.question, model.return_marker = model is g.home_model, question, return_marker
        model.returned, model.answered = threading.Event(), 0
        model.secret = 'proof-' + uuid.uuid4().hex
        model.release, model.child_started = threading.Event(), threading.Event()
        p = home / 'config.yaml'
        cfg = json.loads(p.read_text())
        cfg['platform_toolsets'] = {surface: ['delegation'] for surface in ('gui', 'bot_room', 'api_server')}
        cfg['delegation'] = {'gateway_mode': 'background', 'model': 'room-model', 'provider': 'custom',
                             'base_url': cfg['model']['base_url']}
        p.write_text(json.dumps(cfg))

    async def exercise(home_desc, peer_desc):
        async with websocket(g.home, home_desc) as home_ws, websocket(g.target, peer_desc) as peer_ws:
            catalog = (await _room_link(peer_ws))['catalog']
            room = await _create(home_ws, catalog)
            invite = await _invite(peer_ws, room)
            assert 'result' in await _register(home_ws, catalog, invite['grant'])
            await _send(home_ws, 'delegate-on-both', '@everyone CHECK_BOTH')
            for _, model in nodes:
                assert await asyncio.to_thread(model.child_started.wait, 40), 'child did not start'
            await _wait_rpc(home_ws, 'groups.log', lambda log: any(
                e['kind'] == 'room.activity' and e['payload'].get('status') == 'settled'
                for e in log['events']), timeout=45, room_id='linked')
            g.home_model.release.set()
            def public(log):
                return [(e['payload']['member_id'], e['payload']['text']) for e in log['events']
                        if e['kind'] == 'message.member' and e['payload']['thread_id'] == 'thread']
            host_report = ('host', 'Verified ' + g.home_model.secret + ' @reviewer ' + question)
            peer_reply = ('reviewer', '@host ' + return_marker)
            await _wait_rpc(home_ws, 'groups.log', lambda log: host_report in public(log), timeout=45, room_id='linked')
            # Both members finished their original turns before the question existed. The
            # reviewer has a detached child; it must still receive this new public question.
            try:
                await _wait_rpc(home_ws, 'groups.log', lambda log: peer_reply in public(log), timeout=45, room_id='linked')
            except AssertionError as exc:
                log = (await rpc(home_ws, 'groups.log', room_id='linked'))['result']
                state = (await rpc(home_ws, 'groups.state', room_id='linked'))['result']['driver_status']
                trace = [(ev['seq'], ev['kind'], ev['payload'].get('member_id'), ev['payload'].get('member_ids'),
                          ev['payload'].get('passed'), ev['payload'].get('error')) for ev in log['events']]
                raise AssertionError((trace, state['counts'], state.get('last_error'), g.target_model.answered)) from exc
            assert await asyncio.to_thread(g.home_model.returned.wait, 45), 'reporter never saw the reviewer reply'
            assert g.target_model.answered == 1
            g.target_model.release.set()
            peer_report = ('reviewer', 'Verified ' + g.target_model.secret)
            def finished(log):
                messages = public(log)
                passed = any(e['kind'] == 'turn.settled' and e['payload'].get('passed') is True
                             and e['payload']['member_id'] == 'host' for e in log['events'])
                if peer_report not in messages or not passed:
                    return False
                assert messages[messages.index(host_report):] == [host_report, peer_reply, peer_report]
                return True
            await _wait_rpc(home_ws, 'groups.log', finished, timeout=50, room_id='linked')
            await _wait_rpc(home_ws, 'groups.state', lambda s: s['driver_status']['working'] is False,
                            timeout=35, room_id='linked')
            # A handoff is a member reply in the original discussion, never an invented human
            # input. No duplicate wake on the PASS or on the unrelated child's later settlement.
            events = (await rpc(home_ws, 'groups.log', room_id='linked'))['result']['events']
            user_event, = [e for e in events if e['kind'] == 'message.user']
            assert all(e['payload']['discussion_event_id'] == user_event['event_id'] for e in events
                       if e['kind'] == 'message.member')
            assert g.target_model.answered == 1


    with ExitStack() as stack:
        _, peer = stack.enter_context(daemon(g.root, g.target, g.target_env, barrier=False))
        _, home = stack.enter_context(daemon(g.root, g.home, g.home_env, barrier=False))
        try:
            asyncio.run(exercise(home, peer))
        finally:
            for _, model in nodes:
                model.release.set()
