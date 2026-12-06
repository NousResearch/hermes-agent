"""Public owner controls never become a second admission or change the cached prefix."""
import asyncio
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import sqlite3
import threading
from typing import cast

import pytest
from websockets.asyncio.client import connect
from websockets.typing import Subprotocol

from tests.gateway.fixtures.local_recovery_probe import child_env, daemon, rpc, websocket
from tests.gateway.test_normal_runtime_boot import control
from tests.waiting import async_wait_until


_GUIDANCE = ('GUIDANCE_ONE', 'GUIDANCE_TWO', 'GUIDANCE_THREE')


class CorrectionModel(BaseHTTPRequestHandler):
    @property
    def peer(self):
        return cast('CorrectionPeer', self.server)

    def log_message(self, *args):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        messages = body.get('messages', [])
        if messages:
            self.peer.requests.append(body)
        text = next((m['content'] for m in reversed(messages) if m['role'] == 'user'), '')
        if body.get('stream'):
            if text == 'STREAM_ORIGINAL':
                return self.stream_reply('ORIGINAL_START ', pending=True)
            guidance = [note for note in _GUIDANCE if note in text]
            if guidance:
                return self.stream_reply(' '.join(f'ACK_{note}' for note in guidance))
        message = {'role': 'assistant', 'content': 'CONTROL_ACK'}
        finish = 'stop'
        if text in {'BLOCK_STEER', 'BLOCK_REDIRECT'}:
            self.peer.blocked.set()
            self.peer.release.wait(30)
            if text == 'BLOCK_STEER':
                message = {'role': 'assistant', 'content': None, 'tool_calls': [{
                    'id': 'owned-tool', 'type': 'function', 'function': {
                        'name': 'terminal', 'arguments': json.dumps({'command': 'printf controls', 'timeout': 5})}}]}
                finish = 'tool_calls'
        payload = json.dumps({'id': 'controls', 'choices': [{'index': 0, 'message': message, 'finish_reason': finish}],
                              'usage': {'prompt_tokens': 10, 'completion_tokens': 5, 'total_tokens': 15}}).encode()
        kind = 'application/json'
        if body.get('stream'):
            delta = dict(message)
            if 'tool_calls' in delta:
                delta['tool_calls'] = [dict(delta['tool_calls'][0], index=0)]
            payload = ('data: ' + json.dumps({'id': 'controls', 'choices': [{'index': 0, 'delta': delta,
                'finish_reason': finish}]}) + '\n\ndata: [DONE]\n\n').encode()
            kind = 'text/event-stream'
        try:
            self.send_response(200)
            self.send_header('Content-Type', kind)
            self.send_header('Content-Length', str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def stream_reply(self, text, *, pending=False):
        self.send_response(200)
        self.send_header('Content-Type', 'text/event-stream')
        self.end_headers()
        try:
            self.send_delta(text, None if pending else 'stop')
            if pending:
                self.peer.blocked.set()
                if self.peer.release.wait(30):
                    self.send_delta('ORIGINAL_END', 'stop')
        except (BrokenPipeError, ConnectionResetError):
            pass

    def send_delta(self, text, finish_reason=None):
        delta = {'role': 'assistant', 'content': text}
        frame = {'id': 'controls', 'choices': [{'index': 0, 'delta': delta, 'finish_reason': finish_reason}]}
        self.wfile.write(('data: ' + json.dumps(frame) + '\n\n').encode())
        if finish_reason:
            self.wfile.write(b'data: [DONE]\n\n')
        self.wfile.flush()


class CorrectionPeer(ThreadingHTTPServer):
    def __init__(self):
        super().__init__(('127.0.0.1', 0), CorrectionModel)
        self.requests = []
        self.blocked = threading.Event()
        self.release = threading.Event()


@contextmanager
def owner(tmp_path, config=None, env_extra=None, *, secondary_busy=None):
    root = Path(__file__).resolve().parents[2]
    home, user = tmp_path / 'state', tmp_path / 'user'
    home.mkdir(mode=0o700)
    user.mkdir()
    peer = CorrectionPeer()
    thread = threading.Thread(target=peer.serve_forever, daemon=True)
    thread.start()
    url = f'http://127.0.0.1:{peer.server_port}/v1'
    settings = {
        'gateway': {'multiplex_profiles': False}, 'display': {'busy_input_mode': 'steer'},
        'model': {'provider': 'custom', 'default': 'controls-fixture', 'base_url': url},
        'auxiliary': {'title_generation': {'enabled': False}},
        # The daemon builds the model picker on its RPC thread (model.options, session.create): keep it
        # off the internet. A cold models.dev fetch blocks for up to 15 s and the catalog for ~8 s per
        # URL, so a degraded runner network pushed model.options past the 20 s RPC bound.
        'model_catalog': {'enabled': False},
        'models_dev': {'url': url.removesuffix('/v1') + '/models-dev-offline'},
        **(config or {}),
    }
    if secondary_busy is not None:
        settings['gateway'] = {'multiplex_profiles': True}
        secondary = home / 'profiles' / 'secondary'
        secondary.mkdir(parents=True)
        (secondary / 'config.yaml').write_text(json.dumps({
            **settings, 'display': {'busy_input_mode': secondary_busy},
        }))
    (home / 'config.yaml').write_text(json.dumps(settings))
    env = child_env()
    env.update(HOME=str(user), USERPROFILE=str(user), HERMES_HOME=str(home), PYTHONPATH=str(root),
        OPENAI_API_KEY='loopback-only', OPENAI_BASE_URL=url, PYTHONUNBUFFERED='1',
        HERMES_DASHBOARD_SESSION_TOKEN='other-controls-actor', **(env_extra or {}))
    try:
        with daemon(root, home, env, barrier=False) as (_, desc):
            yield home, peer, desc
    finally:
        peer.release.set()
        peer.shutdown()
        peer.server_close()
        thread.join(timeout=5)


def admissions(home):
    with sqlite3.connect(f'file:{home / "state.db"}?mode=ro', uri=True) as db:
        return list(db.execute('SELECT request_id,status,seq FROM session_admissions ORDER BY seq'))


async def settled(home):
    await async_wait_until(lambda: (rows := admissions(home)) and all(r[1] == 'terminal' for r in rows),
                           timeout=40, interval=.05, what='every admission to settle')


def test_profile_following_desktop_busy_preference_preserves_stream_and_guidance(tmp_path):
    # Existing Desktop sessions can carry an older busy preference in their launch receipt.
    with owner(tmp_path, config={'display': {'busy_input_mode': 'interrupt'}}) as (home, peer, desc):
        async def probe():
            async with websocket(home, desc) as ws:
                created = await rpc(ws, 'session.create', request_id='desktop', source='gui',
                                    follow_profile_config=True, toolsets=[])
                sid = created['result']['session_id']
                frozen = (await rpc(ws, 'session.create', request_id='frozen-desktop', source='gui',
                                    toolsets=[]))['result']['session_id']
                assert (await rpc(ws, 'config.get', session_id=sid, key='busy'))['result']['value'] == 'interrupt'
                config_file = home / 'config.yaml'
                config = json.loads(config_file.read_text())
                config['display']['busy_input_mode'] = 'steer'
                config_file.write_text(json.dumps(config))

                mode = (await rpc(ws, 'config.get', session_id=sid, key='busy'))['result']['value']
                assert (await rpc(ws, 'config.get', session_id=frozen, key='busy'))['result']['value'] == 'interrupt'
                await rpc(ws, 'prompt.submit', session_id=sid, input_id='original', text='STREAM_ORIGINAL')
                assert await asyncio.to_thread(peer.blocked.wait, 25)
                snapshot = (await rpc(ws, 'session.resume', session_id=sid))['result']
                generation = snapshot['execution_generation']
                # The Desktop maps its negotiated mode to the corresponding live control.
                method = {'steer': 'session.steer', 'interrupt': 'session.redirect'}[mode]
                for note in _GUIDANCE:
                    response = await rpc(ws, method, session_id=sid, execution_generation=generation, text=note)
                    assert response['result']['status'] == 'queued', (mode, response['result']['status'])
                assert len(peer.requests) == 1
                peer.release.set()
                await settled(home)
                snapshot = (await rpc(ws, 'session.resume', session_id=sid))['result']
                replies = [m['content'] for m in snapshot['messages'] if m['role'] == 'assistant' and m['content']]
                assert replies == ['ORIGINAL_START ORIGINAL_END', ' '.join(f'ACK_{note}' for note in _GUIDANCE)]
                assert len(peer.requests) == 2
                assert admissions(home)[0][:2] == ('original', 'terminal')

                # A real session override still wins over the profile preference.
                await rpc(ws, 'config.set', session_id=sid, key='busy', value='queue')
                assert (await rpc(ws, 'config.get', session_id=sid, key='busy'))['result']['value'] == 'queue'
                assert json.loads(config_file.read_text())['display']['busy_input_mode'] == 'steer'
        asyncio.run(probe())


def test_busy_status_and_config_get_follow_the_desktop_session_owner(tmp_path):
    with owner(tmp_path, config={'display': {'busy_input_mode': 'queue'}},
               secondary_busy='interrupt') as (home, peer, desc):
        secondary = home / 'profiles' / 'secondary'
        assert {p['home'] for p in desc['served_profiles']} == {str(home.resolve()), str(secondary.resolve())}

        async def read_mode(ws, sid, expected):
            setting = await rpc(ws, 'config.get', session_id=sid, key='busy')
            status = await rpc(ws, 'slash.exec', session_id=sid, command='busy status')
            assert setting['result']['value'] == expected, (setting, status)
            assert f'`{expected}`' in status['result']['output'], status

        async def probe():
            grant = control(home, 'session-ticket', {'profile_id': str(secondary.resolve()),
                'instance_id': desc['instance_id'], 'purpose': 'interactive'})
            origin = desc['api_origin'].replace('http:', 'ws:')
            protocols = [Subprotocol('hermes-gateway-v1'), Subprotocol('hermes-gateway-ticket.' + grant['ticket'])]
            async with websocket(home, desc) as launch, connect(origin + '/api/ws', subprotocols=protocols) as hosted:
                params = {'request_id': 'desktop', 'source': 'gui', 'follow_profile_config': True, 'toolsets': []}
                launch_sid = (await rpc(launch, 'session.create', **params))['result']['session_id']
                hosted_sid = (await rpc(hosted, 'session.create', **params))['result']['session_id']
                await read_mode(hosted, hosted_sid, 'interrupt')

                config_path = secondary / 'config.yaml'
                config = json.loads(config_path.read_text())
                config['display']['busy_input_mode'] = 'steer'
                config_path.write_text(json.dumps(config))

                await read_mode(hosted, hosted_sid, 'steer')
                await read_mode(launch, launch_sid, 'queue')
                assert not peer.requests

        asyncio.run(probe())


@pytest.mark.platforms("linux")
def test_busy_policy_is_authorized_session_scoped_and_not_inference(tmp_path):
    with owner(tmp_path) as (home, peer, desc):
        async def probe():
            async with websocket(home, desc) as ws:
                ids = []
                for name in ('a', 'b'):
                    result = await rpc(ws, 'session.create', request_id=name, source='tui', toolsets=[])
                    ids.append(result['result']['session_id'])
                config_before = (home / 'config.yaml').read_bytes()
                result = await rpc(ws, 'config.get', session_id=ids[0], key='busy')
                assert result.get('result', {}).get('value') == 'steer', result
                result = await rpc(ws, 'config.set', session_id=ids[0], key='busy', value='queue')
                assert result.get('result', {}).get('scope') == 'session', result
                async with websocket(home, desc) as viewer:
                    assert (await rpc(viewer, 'config.get', session_id=ids[0], key='busy'))['result']['value'] == 'queue'
                assert (await rpc(ws, 'config.get', session_id=ids[1], key='busy'))['result']['value'] == 'steer'
                for method, params, reason in [
                    ('config.get', {'session_id': ids[0], 'key': 'busy', 'profile': 'foreign'}, 'profile_mismatch'),
                    ('config.set', {'key': 'busy', 'value': 'queue'}, 'invalid_params'),
                    ('config.set', {'session_id': ids[0], 'key': 'model', 'value': 'other'}, 'use_session_mutation_model'),
                    # The Desktop picker's legacy shape: refused with the same actionable code.
                    ('config.set', {'session_id': ids[0], 'key': 'model', 'value': 'other --provider custom --session',
                                    'confirm_expensive_model': True}, 'use_session_mutation_model'),
                ]:
                    result = await rpc(ws, method, **params)
                    assert result.get('error', {}).get('message') == reason, result
                other_url = desc['api_origin'].replace('http:', 'ws:') + '/api/ws?token=other-controls-actor'
                async with connect(other_url) as other:
                    for method in ('config.get', 'config.set'):
                        params = {'value': 'queue'} if method == 'config.set' else {}
                        result = await rpc(other, method, session_id=ids[0], key='busy', **params)
                        # This configured dashboard token is another verified operator.
                        assert result.get('result') == {
                            'key': 'busy', 'value': 'queue', 'scope': 'session'}, result
                assert (await rpc(ws, 'config.get', session_id=ids[0], key='busy'))['result']['value'] == 'queue'
                assert (await rpc(ws, 'config.get', session_id=ids[1], key='busy'))['result']['value'] == 'steer'
                # /verbose is the same kind of session-scoped display negotiation.
                result = await rpc(ws, 'config.set', session_id=ids[0], key='verbose', value='cycle')
                assert result.get('result') == {'key': 'verbose', 'value': 'verbose', 'scope': 'session'}, result
                assert (await rpc(ws, 'config.get', session_id=ids[1], key='verbose'))['result']['value'] == 'all'
                assert (await rpc(ws, 'config.set', session_id=ids[0], key='verbose', value='loud')
                        )['error']['message'] == 'invalid_params'
                assert (home / 'config.yaml').read_bytes() == config_before
                assert not admissions(home) and not peer.requests
        asyncio.run(probe())


@pytest.mark.platforms("linux")
def test_corrections_are_generation_fenced_and_consumed_by_same_provider_loop(tmp_path):
    with owner(tmp_path) as (home, peer, desc):
        async def probe():
            async with websocket(home, desc) as ws:
                created = await rpc(ws, 'session.create', request_id='controls', source='tui', toolsets=['terminal'])
                sid = created['result']['session_id']
                await rpc(ws, 'prompt.submit', session_id=sid, input_id='warm', text='WARM')
                await settled(home)
                for verb, status in [('steer', 'queued'), ('redirect', 'redirected')]:
                    peer.blocked.clear()
                    peer.release.clear()
                    await rpc(ws, 'prompt.submit', session_id=sid, input_id=verb, text='BLOCK_' + verb.upper())
                    assert await asyncio.to_thread(peer.blocked.wait, 25)
                    snapshot = (await rpc(ws, 'session.resume', session_id=sid))['result']
                    generation = snapshot['execution_generation']
                    for extra, reason in [({'execution_generation': generation - 1}, 'stale_generation'),
                                          ({'profile': 'foreign'}, 'profile_mismatch')]:
                        params = {'session_id': sid, 'text': 'DENIED_MARKER', 'execution_generation': generation, **extra}
                        denied = await rpc(ws, 'session.' + verb, **params)
                        assert denied.get('error', {}).get('message') == reason, denied
                    other_url = desc['api_origin'].replace('http:', 'ws:') + '/api/ws?token=other-controls-actor'
                    async with connect(other_url) as other:
                        # Operator sharing does not bypass the execution-generation fence.
                        denied = await rpc(other, 'session.' + verb, session_id=sid,
                                           execution_generation=generation - 1, text='DENIED_MARKER')
                        assert denied.get('error', {}).get('message') == 'stale_generation', denied
                        result = await rpc(other, 'session.' + verb, session_id=sid,
                                           execution_generation=generation, text='CORRECT_' + verb.upper())
                    assert result.get('result', {}).get('status') == status, result
                    assert result['result']['execution_generation'] == generation
                    queue = await rpc(ws, 'prompt.submit', session_id=sid, input_id=verb + '-queue', text='FIFO_' + verb.upper())
                    assert queue['result']['status'] == 'queued'
                    peer.release.set()
                    await settled(home)
                    corrected = [r for r in peer.requests if 'CORRECT_' + verb.upper() in json.dumps(r['messages'])]
                    assert corrected, peer.requests
                    assert not any('DENIED_MARKER' in json.dumps(r) for r in peer.requests)
                    stale = await rpc(ws, 'session.' + verb, session_id=sid,
                                      execution_generation=generation, text='TOO_LATE')
                    assert stale.get('error', {}).get('message') == 'stale_generation', stale
                assert [r[0] for r in admissions(home)] == ['warm', 'steer', 'steer-queue', 'redirect', 'redirect-queue']
                prefixes = [[m for m in r['messages'] if m['role'] in {'system', 'developer'}] for r in peer.requests]
                assert prefixes and all(p == prefixes[0] for p in prefixes)
                tools = [r.get('tools') for r in peer.requests]
                assert all(t == tools[0] for t in tools)
                print(json.dumps({'ledger': admissions(home), 'model_requests': len(peer.requests),
                                  'same_prefix': True, 'corrections_consumed': True}))
        asyncio.run(probe())


@pytest.mark.platforms("linux")
def test_session_yolo_toggle_is_session_scoped_and_revokes_launch_yolo(tmp_path):
    """TUI `/yolo` / Shift+Tab and the Desktop toggle send `config.set key=yolo`; the canonical owner
    answered invalid_params, so `/yolo` could never revoke a `--yolo` launch. It is this session's
    bypass only (never config.yaml / HERMES_YOLO_MODE) and a launch YOLO reads as on until revoked."""
    with owner(tmp_path) as (home, peer, desc):
        async def probe():
            async with websocket(home, desc) as ws:
                launch = (await rpc(ws, 'session.create', request_id='y', source='tui', toolsets=[], yolo=True))['result']['session_id']
                plain = (await rpc(ws, 'session.create', request_id='n', source='tui', toolsets=[]))['result']['session_id']
                config_before = (home / 'config.yaml').read_bytes()
                assert (await rpc(ws, 'config.get', session_id=launch, key='yolo')).get('result') == {
                    'key': 'yolo', 'value': '1', 'scope': 'session'}
                assert (await rpc(ws, 'config.set', session_id=launch, key='yolo', value='0'))['result']['value'] == '0'
                assert (await rpc(ws, 'config.get', session_id=launch, key='yolo'))['result']['value'] == '0'
                assert (await rpc(ws, 'config.get', session_id=plain, key='yolo'))['result']['value'] == '0'
                assert (await rpc(ws, 'config.set', session_id=plain, key='yolo'))['result']['value'] == '1'
                assert (await rpc(ws, 'config.get', session_id=launch, key='yolo'))['result']['value'] == '0'
                assert (await rpc(ws, 'config.set', session_id=plain, key='yolo', value='maybe')
                        )['error']['message'] == 'invalid_params'
                assert (home / 'config.yaml').read_bytes() == config_before
                assert not admissions(home) and not peer.requests
        asyncio.run(probe())
