"""A hosted member and a remote member report their finished children in the same settled thread."""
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
    """Two real room gateways. The provider blocks both foreground turns together, then gates each child."""
    def log_message(self, *_args):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        messages = body.get('messages', [])
        latest = str(next((m['content'] for m in reversed(messages) if m['role'] == 'user'), ''))
        server = self.server
        reason, message = 'stop', {'role': 'assistant', 'content': '(pass)'}

        def delegate(goal):
            return {'role': 'assistant', 'content': None, 'tool_calls': [{
                'id': 'call_' + uuid.uuid4().hex, 'type': 'function', 'function': {
                    'name': 'delegate_task', 'arguments': json.dumps({'tasks': [{'goal': goal}]})}}]}

        if messages and messages[-1]['role'] == 'tool':
            message['content'] = 'I started a child.'
        elif 'LAST_CHILD_INDEPENDENT' in latest:
            server.last.set()
            if server.release_last.wait(90):
                message['content'] = server.secret + '-final'
        elif 'FIRST_CHILD_INDEPENDENT' in latest:
            server.first.set()
            if server.release_first.wait(90):
                message['content'] = server.secret + '-audit'
        elif server.secret + '-final' in latest:
            message['content'] = 'Verified ' + server.secret + ' @reviewer'
        elif server.secret + '-audit' in latest:
            message, reason = delegate('LAST_CHILD_INDEPENDENT'), 'tool_calls'
        elif 'CHECK_EACH_BOX' in latest:
            try:
                server.batch.wait(30)
            except threading.BrokenBarrierError:
                message['content'] = 'Timed out waiting for the other member to start'
            else:
                message, reason = delegate('FIRST_CHILD_INDEPENDENT'), 'tool_calls'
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


def test_independent_room_waits_for_both_members_and_their_report_delegations(gateways):
    barrier = threading.Barrier(2)
    g = gateways(handler=DelegatingModel)
    nodes = [(g.home, g.home_model), (g.target, g.target_model)]
    for home, model in nodes:
        model.RequestHandlerClass = DelegatingModel
        model.batch = barrier
        model.secret = 'proof-' + uuid.uuid4().hex
        model.first, model.last = (threading.Event(), threading.Event())
        model.release_first, model.release_last = (threading.Event(), threading.Event())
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
            await _send(home_ws, 'independent', '/parallel @everyone CHECK_EACH_BOX')
            for _, model in nodes:
                assert await asyncio.to_thread(model.first.wait, 45), 'member did not start concurrently'
            # No member has returned a final answer. Verify delegated work is visible for both boxes.
            def both_visible(state):
                activity = state['driver_status'].get('delegation_activity') or []
                return {r['member_id'] for r in activity
                        if any(c['status']=='running' for c in r['children'])} == {'host','reviewer'}
            await _wait_rpc(home_ws, 'groups.state', both_visible, timeout=45, room_id='linked')
            for _, model in nodes:
                model.release_first.set()
            for _, model in nodes:
                assert await asyncio.to_thread(model.last.wait, 60), 'child launched by reporting turn did not run'
            # Release the later roster seat first. The shared transcript may not contain its early answer.
            g.target_model.release_last.set()
            def second_seat_finished(state):
                children = [child for row in state['driver_status']['delegation_activity']
                            if row['member_id']=='reviewer' for child in row['children']]
                return sum(c['status']=='completed' for c in children) >= 2
            await _wait_rpc(home_ws, 'groups.state', second_seat_finished, timeout=45, room_id='linked')
            assert not [e for e in (await rpc(home_ws,'groups.log',room_id='linked'))['result']['events']
                        if e['kind']=='message.member']
            g.home_model.release_last.set()
            expected = [('host', 'Verified '+g.home_model.secret+' @reviewer'),
                        ('reviewer', 'Verified '+g.target_model.secret+' @reviewer')]
            def finished(log):
                if not any(e['kind']=='room.activity' and e['payload'].get('status')=='settled' for e in log['events']):
                    return False
                reports = [(e['payload']['member_id'], e['payload']['text']) for e in log['events'] if e['kind']=='message.member']
                assert reports == expected
                return True
            await _wait_rpc(home_ws, 'groups.log', finished, timeout=80, room_id='linked')

    with ExitStack() as stack:
        _, peer = stack.enter_context(daemon(g.root, g.target, g.target_env, barrier=False))
        _, home = stack.enter_context(daemon(g.root, g.home, g.home_env, barrier=False))
        try:
            asyncio.run(exercise(home, peer))
        finally:
            barrier.abort()
            for _, model in nodes:
                model.release_first.set()
                model.release_last.set()
