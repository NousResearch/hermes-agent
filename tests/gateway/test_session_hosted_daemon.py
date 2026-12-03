"""Real native socket and canonical room member inference in a disposable daemon."""
import asyncio
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import sqlite3
import threading
import time

from tests.gateway.fixtures.local_recovery_probe import child_env, daemon, rpc, websocket


class RoomModel(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        if body.get('messages'):
            self.server.requests.append(body)
        text = next((m.get('content', '') for m in reversed(body.get('messages', [])) if m['role'] == 'user'), '')
        if 'BLOCK_HOSTED' in str(text):
            self.server.blocked.set()
            self.server.release.wait(60)
        message = {'role': 'assistant', 'content': 'PASS'}
        data = {'id': 'fixture', 'choices': [{'index': 0, 'message': message, 'finish_reason': 'stop'}],
                'usage': {'prompt_tokens': 10, 'completion_tokens': 1, 'total_tokens': 11}}
        payload, kind = json.dumps(data).encode(), 'application/json'
        if body.get('stream'):
            payload = ('data: ' + json.dumps({'id': 'fixture', 'choices': [{'index': 0, 'delta': message, 'finish_reason': 'stop'}]}) + '\n\ndata: [DONE]\n\n').encode()
            kind = 'text/event-stream'
        self.send_response(200)
        self.send_header('Content-Type', kind)
        self.send_header('Content-Length', str(len(payload)))
        self.end_headers()
        try:
            self.wfile.write(payload)
        except (BrokenPipeError, ConnectionResetError):
            pass


def test_native_room_service_local_member_and_restart(tmp_path):
    root = Path(__file__).resolve().parents[2]
    home, user = tmp_path / 'state', tmp_path / 'user'
    home.mkdir(mode=0o700); user.mkdir()
    target = home / 'profiles' / 'two'
    target.mkdir(parents=True)
    model = ThreadingHTTPServer(('127.0.0.1', 0), RoomModel)
    model.requests = []
    threading.Thread(target=model.serve_forever, daemon=True).start()
    base = f'http://127.0.0.1:{model.server_port}/v1'
    (home / 'config.yaml').write_text(json.dumps({
        'gateway': {'multiplex_profiles': False}, 'hosted_rooms': {'profiles': {'two': str(target)}},
        'model': {'provider': 'custom', 'default': 'gpt-4o', 'base_url': base, 'supports_vision': True},
        'agent': {'image_input_mode': 'native'},
        'platform_toolsets': {'gui': [], 'bot_room': []},
        'auxiliary': {'title_generation': {'enabled': False}},
        'terminal': {'cwd': str(home)},
    }))
    # The named profile runs its own gateway beside the host: `gateway.standalone: true` is the
    # opt-out (`multiplex_profiles: false` is retired and rewritten to true at boot).
    (target / 'config.yaml').write_text(json.dumps(json.loads((home / 'config.yaml').read_text())
                                                   | {'gateway': {'standalone': True}}))
    env = child_env() | dict(HOME=str(user), USERPROFILE=str(user), HERMES_HOME=str(home),
        PYTHONPATH=str(root), OPENAI_API_KEY='loopback-only', OPENAI_BASE_URL=base, PYTHONUNBUFFERED='1')
    members = [{'member_id': 'one', 'profile': 'default', 'handle': 'one'},
               {'member_id': 'two', 'profile': 'two', 'handle': 'two'}]
    import base64
    image = base64.b64decode('iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+aP1sAAAAASUVORK5CYII=')
    saved = {}
    async def probe(desc, restart):
        async with websocket(home, desc) as ws:
            capabilities = await rpc(ws, 'groups.capabilities')
            assert capabilities['result']['driver'], capabilities
            if not restart:
                # Directory existence must not become cross-profile execution permission.
                invalid = [members[0], {'member_id': 'other', 'profile': 'other', 'handle': 'other'}]
                rejected = await rpc(ws, 'groups.create', room_id='invalid', name='Invalid', members=invalid)
                assert 'error' in rejected, rejected
                created = await rpc(ws, 'groups.create', room_id='owned', name='Owned', members=members)
                assert 'result' in created, created
            if not restart:
                uploaded = await rpc(ws, 'groups.attachment.upload', room_id='owned', upload_id='image',
                    kind='image', name='pixel.png', mime='image/png', data_base64=base64.b64encode(image).decode())
                assert 'result' in uploaded, uploaded
                saved['manifest'] = [{k: uploaded['result'][k] for k in ('attachment_id', 'kind', 'name', 'size', 'mime')}]
            sent = await rpc(ws, 'groups.send', room_id='owned', event_id='input-one',
                             payload={'text': 'LOCAL_HOSTED_PROOF', 'thread_id': 'thread', 'attachments': saved['manifest']})
            assert sent['result']['accepted'], sent
            deadline = time.monotonic() + 45
            while True:
                log = await rpc(ws, 'groups.log', room_id='owned')
                if sum(e['kind'] == 'turn.settled' for e in log['result']['events']) >= 2:
                    break
                assert time.monotonic() < deadline, f'two turns never settled: {log}'
                await asyncio.sleep(.1)
            state = await rpc(ws, 'groups.state', room_id='owned')
            assert state['result']['driver_status']['counts'].get('settled') == 2, state
            assert len(model.requests) == 2, model.requests
            downloaded = await rpc(ws, 'groups.attachment.download', room_id='owned',
                event_id=sent['result']['event']['event_id'], attachment_id=saved['manifest'][0]['attachment_id'])
            assert base64.b64decode(downloaded['result']['data_base64']) == image
            (tmp_path / 'wire.json').write_text(json.dumps(model.requests), encoding='utf-8')
            for request in model.requests:
                images = [b for m in request['messages'] if isinstance(m.get('content'), list)
                          for b in m['content'] if b.get('type') == 'image_url']
                assert images, request
                assert base64.b64decode(images[0]['image_url']['url'].split(',')[1]) == image
    try:
        for restart in (False, True):
            with daemon(root, target, env | {'HERMES_HOME': str(target)}, barrier=False), daemon(root, home, env, barrier=False) as (_, desc):
                asyncio.run(probe(desc, restart))
    finally:
        model.shutdown(); model.server_close()


def test_existing_room_member_switches_off_exhausted_provider(tmp_path):
    from tests.fakes.fake_llm_provider import Error, FakeLLMServer, Raw, Text
    from tests.fakes.providers.catalog_oauth import make_jwt

    root = Path(__file__).resolve().parents[2]
    home, user = tmp_path / 'state', tmp_path / 'user'
    user.mkdir()
    member_home = home / 'profiles' / 'helper'
    member_home.mkdir(parents=True)
    old_model = 'deepseek/deepseek-v4.1-flash-1017'
    new_model = 'local-model'
    token = make_jwt('room-quota')
    quota = Raw(json.dumps({
        'status': 402, 'code': 'usage_window_and_credits_exhausted',
        'message': 'Included usage is exhausted', 'display_message': 'Daily limit reached',
    }), status=402)
    exhausted = False

    def old_reply(_request):
        return quota if exhausted else Text('ORIGINAL_ROOM_REPLY')

    def member_session():
        with sqlite3.connect(member_home / 'state.db') as db:
            session, = db.execute(
                "SELECT id FROM sessions WHERE source = 'bot_room' AND title = 'Group: switch-room'"
            ).fetchall()
        return session[0]

    with (FakeLLMServer(old_reply, api_key=token) as nous,
          FakeLLMServer([Error(status=400, message='Local request rejected'), Text('REPLACEMENT_ROOM_REPLY')],
                        api_key='local-only') as local):
        config = {
            'gateway': {'multiplex_profiles': True},
            'hosted_rooms': {'profiles': {'helper': str(member_home)}},
            'model': {'provider': 'nous', 'default': old_model, 'context_length': 128000},
            'platform_toolsets': {'gui': ['terminal']},
            'auxiliary': {'title_generation': {'enabled': False}},
            'terminal': {'cwd': str(home)},
        }
        profile_config = member_home / 'config.yaml'
        for profile in (home, member_home):
            (profile / 'config.yaml').write_text(json.dumps(config), encoding='utf-8')
            (profile / 'auth.json').write_text(json.dumps({
                'version': 1, 'providers': {'nous': {
                    'access_token': token, 'agent_key': token, 'scope': 'inference:invoke',
                }},
            }), encoding='utf-8')
            (profile / '.env').write_text(
                f'NOUS_INFERENCE_BASE_URL={nous.base_url}\n'
                f'HERMES_PORTAL_BASE_URL={nous.base_url.removesuffix("/v1")}\n', encoding='utf-8')
        env = child_env() | dict(
            HOME=str(user), USERPROFILE=str(user), HERMES_HOME=str(home), PYTHONPATH=str(root),
            HERMES_SHARED_AUTH_DIR=str(tmp_path / 'shared-auth'),
            HTTP_PROXY='http://127.0.0.1:1', HTTPS_PROXY='http://127.0.0.1:1',
            NO_PROXY='127.0.0.1,localhost',
        )

        async def run_room(desc):
            nonlocal exhausted
            async with websocket(home, desc) as ws:
                created = await rpc(ws, 'groups.create', room_id='switch-room', name='Switch room', members=[
                    {'member_id': 'one', 'profile': 'default', 'handle': 'one'},
                    {'member_id': 'helper', 'profile': 'helper', 'handle': 'helper'},
                ])
                assert 'result' in created, created

                async def turn(marker):
                    sent = await rpc(ws, 'groups.send', room_id='switch-room', event_id=marker,
                                     payload={'text': f'@helper {marker}', 'thread_id': 'thread'})
                    assert sent['result']['accepted'], sent
                    event_id = sent['result']['event']['event_id']
                    deadline = time.monotonic() + 45
                    while True:
                        log = await rpc(ws, 'groups.log', room_id='switch-room')
                        events = log['result']['events']
                        for event in events:
                            if (event['kind'] in ('turn.settled', 'turn.failed')
                                    and event['payload']['discussion_event_id'] == event_id):
                                return event
                        assert time.monotonic() < deadline, events
                        await asyncio.sleep(.1)

                assert (await turn('warm-room-history'))['kind'] == 'turn.settled'
                sid = member_session()
                exhausted = True
                refused = await turn('quota-refusal')
                assert refused['kind'] == 'turn.failed', refused
                assert 'Daily limit reached' in refused['payload']['error']

                replacement = config | {
                    'model': {'provider': 'local-test', 'default': new_model},
                    'providers': {'local-test': {
                        'base_url': local.base_url, 'api_key': 'local-only', 'api_mode': 'chat_completions',
                    }},
                    # Model changes must not re-read the member's frozen toolset or lift its clarify ban.
                    'platform_toolsets': {'gui': [], 'bot_room': []},
                }
                profile_config.write_text(json.dumps(replacement), encoding='utf-8')
                old_count = len(nous.main_requests())
                switched = await turn('after-profile-edit')
                assert switched['kind'] == 'turn.failed', switched
                assert 'Local request rejected' in switched['payload']['error']
                recovered = await turn('retry-local-provider')
                assert recovered['kind'] == 'turn.settled', recovered
                assert len(nous.main_requests()) == old_count
                requests = local.main_requests()
                assert len(requests) == 2
                assert all(request['model'] == new_model for request in requests)
                request = requests[-1]
                assert 'ORIGINAL_ROOM_REPLY' in json.dumps(request['messages'])
                names = {tool['function']['name'] for tool in request['tools']}
                assert 'terminal' in names and 'clarify' not in names
                assert member_session() == sid

        with daemon(root, home, env, barrier=False) as (_, desc):
            asyncio.run(run_room(desc))


def test_room_unknown_discard_releases_only_its_followers(tmp_path):
    root = Path(__file__).resolve().parents[2]
    home, user = tmp_path / 'state', tmp_path / 'user'
    home.mkdir(mode=0o700)
    user.mkdir()
    target = home / 'profiles' / 'two'
    target.mkdir(parents=True)
    model = ThreadingHTTPServer(('127.0.0.1', 0), RoomModel)
    model.requests = []
    model.blocked, model.release = threading.Event(), threading.Event()
    threading.Thread(target=model.serve_forever, daemon=True).start()
    base = f'http://127.0.0.1:{model.server_port}/v1'
    (home / 'config.yaml').write_text(json.dumps({
        'gateway': {'multiplex_profiles': False}, 'hosted_rooms': {'profiles': {'two': str(target)}},
        'model': {'provider': 'custom', 'default': 'gpt-4o', 'base_url': base, 'supports_vision': True},
        'agent': {'image_input_mode': 'native'},
        'platform_toolsets': {'gui': [], 'bot_room': []},
        'auxiliary': {'title_generation': {'enabled': False}},
        'terminal': {'cwd': str(home)},
    }))
    # The named profile runs its own gateway beside the host: `gateway.standalone: true` is the
    # opt-out (`multiplex_profiles: false` is retired and rewritten to true at boot).
    (target / 'config.yaml').write_text(json.dumps(json.loads((home / 'config.yaml').read_text())
                                                   | {'gateway': {'standalone': True}}))
    env = child_env() | dict(HOME=str(user), USERPROFILE=str(user), HERMES_HOME=str(home),
        PYTHONPATH=str(root), OPENAI_API_KEY='loopback-only', OPENAI_BASE_URL=base, PYTHONUNBUFFERED='1')
    members = [{'member_id': 'one', 'profile': 'default', 'handle': 'one'},
               {'member_id': 'two', 'profile': 'two', 'handle': 'two'}]

    async def state(ws):
        reply = await rpc(ws, 'groups.state', room_id='unknown')
        assert 'result' in reply, reply
        return reply['result']['driver_status']

    previous = {}

    async def first(proc, desc):
        async with websocket(home, desc) as ws:
            for room in ('unknown', 'unrelated'):
                reply = await rpc(ws, 'groups.create', room_id=room, name=room, members=members)
                assert 'result' in reply, reply
            reply = await rpc(ws, 'groups.send', room_id='unknown', event_id='started',
                              payload={'text': '@two BLOCK_HOSTED', 'thread_id': 'thread'})
            assert reply['result']['accepted'], reply
            assert await asyncio.to_thread(model.blocked.wait, 25)
            reply = await rpc(ws, 'groups.send', room_id='unknown', event_id='follower',
                              payload={'text': 'FOLLOWER_HOSTED', 'thread_id': 'thread'})
            assert reply['result']['accepted'], reply
            with sqlite3.connect(f'file:{home / "state.db"}?mode=ro', uri=True) as db:
                previous["lease"] = db.execute("SELECT process_generation FROM hosted_room_driver_leases WHERE room_id=?", ("unknown",)).fetchone()[0]
            proc.kill()
            await asyncio.to_thread(proc.wait, 10)
        # The restarted owner cannot steal its own gateway's live lease (a fresh process generation),
        # so it would wait out the 30 s TTL (acquire_lease -> LeaseHeldError until expiry). Expire the
        # row as the TTL running out would; the takeover below still goes through the real acquire path.
        with sqlite3.connect(home / 'state.db') as db:
            db.execute('UPDATE hosted_room_driver_leases SET expires_at=? WHERE room_id=?', (time.time() - 1, 'unknown'))

    async def recovered(desc):
        async with websocket(home, desc) as ws:
            # ``first`` expired the killed owner's lease: the restarted owner takes it and offers discard.
            deadline = time.monotonic() + 90
            while True:
                snapshot = await state(ws)
                actions = [a for a in snapshot['pending_actions'] if a['kind'] == 'discard']
                if actions:
                    with sqlite3.connect(f'file:{home / "state.db"}?mode=ro', uri=True) as db:
                        lease = db.execute('SELECT process_generation FROM hosted_room_driver_leases WHERE room_id=?', ('unknown',)).fetchone()
                    if lease is not None and lease[0] != previous['lease']:
                        break
                assert time.monotonic() < deadline, f'restarted owner never took the lease and offered discard: {snapshot}'
                await asyncio.sleep(.1)
            assert len(model.requests) == 1, model.requests
            control = {k: v for k, v in actions[0].items() if k != 'kind'}
            for method, params, reason in [
                ('groups.retry', control, 'unknown_execution'),
                ('groups.discard', {**control, 'execution_generation': control['execution_generation'] + 1}, 'stale_generation'),
                ('groups.discard', control | {'room_id': 'unrelated'}, 'stale_generation'),
            ]:
                reply = await rpc(ws, method, **({'room_id': 'unknown'} | params))
                assert reply.get('error', {}).get('message') == reason, reply
            reply = await rpc(ws, 'groups.discard', room_id='unknown', **control)
            assert reply.get('result', {}).get('discarded'), reply
            same = await rpc(ws, 'groups.discard', room_id='unknown', **control)
            assert same == reply, (same, reply)
            deadline = time.monotonic() + 30
            while True:
                snapshot = await state(ws)
                if snapshot['counts'].get('settled', 0) >= 2:
                    break
                assert time.monotonic() < deadline, f'the follower never settled after discard: {snapshot}'
                await asyncio.sleep(.1)
            assert snapshot['counts'].get('cancelled') == 1, snapshot
            assert len(model.requests) == 3, model.requests
    try:
        with daemon(root, target, env | {'HERMES_HOME': str(target)}, barrier=False), daemon(root, home, env, barrier=False) as (proc, desc):
            asyncio.run(first(proc, desc))
        model.release.set()
        with daemon(root, target, env | {'HERMES_HOME': str(target)}, barrier=False), daemon(root, home, env, barrier=False) as (_, desc):
            asyncio.run(recovered(desc))
    finally:
        model.release.set()
        model.shutdown()
        model.server_close()
