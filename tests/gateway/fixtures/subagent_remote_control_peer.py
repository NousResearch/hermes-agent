"""Cold remote control of children that started before the controlling client attached.

A loopback model drives a real owner: the parent delegates two children (``ALPHA``, ``BRAVO``) whose
terminal commands wait on release files. Only after both run does a second, freshly authenticated
client connect: no live ``subagent.*`` frames reached it. It finds the children through
``subagent.list``, steers ``ALPHA`` and stops ``BRAVO``. A second turn then delegates a successor
(``CHARLIE``); the cold client's old handles must not reach it. The first client's frames and every
reply land in ``receipt.json``.
"""
import asyncio
from http.server import ThreadingHTTPServer
import json
import os
from pathlib import Path
import shlex
import threading
import time
import traceback
from typing import Any

from tests.gateway.fixtures.subagent_live_peer import Peer as _Peer, Viewer
from tests.waiting import async_wait_until

SUBAGENT = 'You are a focused subagent'
GOALS = ('ALPHA', 'BRAVO', 'CHARLIE')


class Peer(_Peer):
    server: Any
    def do_POST(self):
        request = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        messages = request.get('messages', [])
        text = json.dumps(messages)
        last = messages[-1] if messages else {}
        if SUBAGENT in json.dumps(messages[:1]):
            goal = next(g for g in GOALS if g + '_GOAL' in text)
            if last.get('role') == 'tool':
                steered = 'STEER_MARK' in text
                reply = (f'{goal}_FINAL steered={steered}', None)
            else:
                reply = (None, ('terminal', {'command': self.server.commands[goal]}))
        else:
            user = next((m for m in reversed(messages) if m.get('role') == 'user'), None)
            if user is None or last.get('role') == 'tool':
                reply = ('PARENT_DONE', None)
            elif 'second' in json.dumps(user):
                reply = (None, ('delegate_task', {'tasks': [{'goal': 'CHARLIE_GOAL'}]}))
            else:
                reply = (None, ('delegate_task', {'tasks': [{'goal': 'ALPHA_GOAL'}, {'goal': 'BRAVO_GOAL'}]}))
        content, call = reply
        message = {'role': 'assistant', 'content': content}
        if call:
            message['tool_calls'] = [{'index': 0, 'id': f'call-{call[0]}-{time.monotonic_ns()}', 'type': 'function',
                                      'function': {'name': call[0], 'arguments': json.dumps(call[1])}}]
        finish = 'tool_calls' if call else 'stop'
        self.send_response(200)
        if not request.get('stream'):
            self.send_header('Content-Type', 'application/json')
            self.end_headers()
            self.wfile.write(json.dumps({'id': 'x', 'object': 'chat.completion', 'created': 1, 'model': 'm',
                'choices': [{'index': 0, 'message': message, 'finish_reason': finish}],
                'usage': {'prompt_tokens': 1, 'completion_tokens': 1, 'total_tokens': 2}}).encode())
            return
        self.send_header('Content-Type', 'text/event-stream')
        self.end_headers()
        for delta, fin in [(message, None), ({}, finish)]:
            frame = {'id': 'x', 'object': 'chat.completion.chunk', 'created': 1, 'model': 'm',
                     'choices': [{'index': 0, 'delta': delta, 'finish_reason': fin}]}
            self.wfile.write(('data: ' + json.dumps(frame) + '\n\n').encode())
        self.wfile.write(b'data: [DONE]\n\n')
        self.wfile.flush()


def _terminal(viewer, sub):
    return [f['type'] + ':' + str(f.get('status')) for f in viewer.subagent_frames()
            if f['subagent_id'] == sub and f['type'] == 'subagent.complete']


async def probe(home):
    import websockets
    from gateway.run import GatewayRunner
    from gateway.run_api import start_gateway_api, stop_gateway_api
    from gateway.session_authority import initialize_session_authority
    from hermes_cli import web_server
    from hermes_cli.dashboard_auth.ws_tickets import mint_ticket

    runner = GatewayRunner()
    await initialize_session_authority(runner, profile_id='fixture', instance_id='remote-control')
    api = await start_gateway_api(runner)
    web_server.app.state.auth_required = True
    origin = api.api_origin.replace('http:', 'ws:')

    async def viewer(actor):
        ticket = mint_ticket(user_id=actor, provider='fixture')
        return Viewer(await websockets.connect(f'{origin}/api/ws?ticket={ticket}', max_size=8 * 1024 * 1024))

    receipt, viewers = {}, []
    started = {g: home / f'{g}-started' for g in GOALS}
    release = {g: home / f'{g}-release' for g in GOALS}
    try:
        first = await viewer('owner')
        viewers.append(first)
        sid = (await first.rpc('session.create', request_id='rc-parent', source='gui',
                               toolsets=['terminal', 'delegation']))['session_id']
        await first.rpc('session.resume', session_id=sid)
        await first.rpc('prompt.submit', session_id=sid, input_id='batch', text='delegate both')
        for g in ('ALPHA', 'BRAVO'):
            await async_wait_until(started[g].exists, timeout=40, what=f'{g} terminal command to start')

        # Cold attach: a new socket and ticket after both children are already running.
        cold = await viewer('owner')
        viewers.append(cold)
        receipt['cold_frames_before'] = cold.subagent_frames()
        await cold.rpc('session.resume', session_id=sid)
        rows = (await cold.rpc('subagent.list', session_id=sid)).get('subagents') or []
        receipt['cold_list'] = [{k: r.get(k) for k in ('goal', 'status', 'accepting_steer', 'depth')} for r in rows]
        handle = {g: next(r['subagent_id'] for r in rows if g + '_GOAL' in (r.get('goal') or '')) for g in ('ALPHA', 'BRAVO')}
        receipt['steer_alpha'] = await cold.rpc('subagent.steer', session_id=sid, subagent_id=handle['ALPHA'],
                                                text='STEER_MARK from cold client')
        receipt['stop_bravo'] = await cold.rpc('subagent.interrupt', session_id=sid, subagent_id=handle['BRAVO'])
        release['ALPHA'].write_text('go')
        await async_wait_until(lambda: all(_terminal(viewer, handle[g]) for viewer in (first, cold)
                                         for g in ('ALPHA', 'BRAVO')),
                               timeout=40, what='both clients to observe both children finish')
        await async_wait_until(lambda: any(e['type'] == 'message.complete' for e in first.events),
                               timeout=40, what='the first turn to finish')
        receipt['first_terminal'] = {g: _terminal(first, handle[g]) for g in ('ALPHA', 'BRAVO')}
        receipt['cold_terminal'] = {g: _terminal(cold, handle[g]) for g in ('ALPHA', 'BRAVO')}
        receipt['first_summaries'] = {g: [f for f in first.events if f['type'] == 'subagent.complete'
                                          and f['payload'].get('subagent_id') == handle[g]][-1]['payload'].get('summary')
                                      for g in ('ALPHA', 'BRAVO')}

        # Successor: a new child under the same session. The cold client's old handles reach nothing.
        complete_count = sum(e['type'] == 'message.complete' for e in first.events)
        await first.rpc('prompt.submit', session_id=sid, input_id='second', text='second batch')
        await async_wait_until(started['CHARLIE'].exists, timeout=40, what='CHARLIE to start')
        rows = (await cold.rpc('subagent.list', session_id=sid)).get('subagents') or []
        charlie = next(r['subagent_id'] for r in rows if 'CHARLIE_GOAL' in (r.get('goal') or ''))
        receipt['handles_distinct'] = charlie not in handle.values()
        receipt['stale_steer'] = await cold.rpc('subagent.steer', session_id=sid, subagent_id=handle['ALPHA'],
                                                text='STEER_MARK stale')
        receipt['stale_stop'] = await cold.rpc('subagent.interrupt', session_id=sid, subagent_id=handle['BRAVO'])
        release['CHARLIE'].write_text('go')
        await async_wait_until(lambda: _terminal(first, charlie), timeout=40, what='CHARLIE to finish')
        await async_wait_until(lambda: sum(e['type'] == 'message.complete' for e in first.events) > complete_count,
                               timeout=40, what='the second turn to finish')
        receipt['charlie_terminal'] = _terminal(first, charlie)
        receipt['charlie_summary'] = [f for f in first.events if f['type'] == 'subagent.complete'
                                      and f['payload'].get('subagent_id') == charlie][-1]['payload'].get('summary')
    finally:
        for r in release.values():
            r.write_text('go')
        for v in viewers:
            await v.ws.close()
        await stop_gateway_api(api)
    (home / 'receipt.json').write_text(json.dumps(receipt, indent=1))


def main():
    home = Path(os.environ['HERMES_HOME'])
    peer: Any = ThreadingHTTPServer(("127.0.0.1", 0), Peer)
    peer.commands = {g: (f'touch {shlex.quote(str(home / (g + "-started")))}; '
                         f'for i in $(seq 1 600); do [ -f {shlex.quote(str(home / (g + "-release")))} ] && break; '
                         f'sleep 0.05; done; echo {g}_TOOL_DONE') for g in GOALS}
    threading.Thread(target=peer.serve_forever, daemon=True).start()
    url = f'http://127.0.0.1:{peer.server_port}/v1'
    os.environ.update(OPENAI_API_KEY='loopback-only', OPENAI_BASE_URL=url, TERMINAL_ENV='local')
    (home / 'config.yaml').write_text(
        f'model:\n  default: local-live\n  provider: custom\n  base_url: {url}\n'
        'streaming:\n  enabled: false\ndelegation:\n  max_spawn_depth: 1\n'
        'auxiliary:\n  title_generation:\n    enabled: false\n')
    try:
        asyncio.run(probe(home))
    finally:
        peer.shutdown()


if __name__ == '__main__':
    status = 0
    try:
        main()
    except BaseException:
        traceback.print_exc()
        status = 1
    os._exit(status)
