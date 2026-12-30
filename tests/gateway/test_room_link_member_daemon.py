"""A default install lends its bots over its own web server: no API server, key or address."""
import asyncio
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import shlex
import signal
import subprocess
import sys
import urllib.error
import urllib.request

import pytest
from websockets.asyncio.client import connect

from tests.gateway.fixtures.local_recovery_probe import child_env, control, daemon, rpc
from tests.gateway.test_session_group_peer_approvals import _ApprovalModel
from tests.gateway.test_session_group_peer_daemons import _model
from tests.loopback_ports import listen_port
from tests.waiting import wait_until

pytestmark = [pytest.mark.live_system_guard_bypass, pytest.mark.platforms('posix')]

_SIGN_IN = 'operator-session-token-for-this-machine-only'
_SCOPE = dict(room_id='lent', home_install_id='install:home', authority_gateway_id='install:home',
              authority_epoch=1, member_id='reviewer')


def _call(url, path, *, grant=None, body=None, sign_in=_SIGN_IN, **headers):
    if sign_in:
        headers['Authorization'] = f'Bearer {sign_in}'
    if grant:
        headers['X-Hermes-Room-Grant'] = grant
    request = urllib.request.Request(
        url + path, data=None if body is None else json.dumps(body).encode(),
        headers={'Content-Type': 'application/json', **{k.replace('_', '-'): v for k, v in headers.items()}})
    try:
        with urllib.request.urlopen(request, timeout=60) as answer:
            return answer.status, json.loads(answer.read())
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read() or b'{}')


def _code(answer):
    return answer[0], (answer[1].get('error') or {}).get('code')


@contextmanager
def _serve(root, home, env):
    """The member's real ``hermes serve``, signed in to with its session token."""
    port = listen_port()
    with (home / 'serve.log').open('w+') as log:
        command = [sys.executable, '-m', 'hermes_cli.main', 'serve', '--host', '127.0.0.1', '--port', str(port)]
        proc = subprocess.Popen(command, cwd=root, env=env | {'HERMES_DASHBOARD_SESSION_TOKEN': _SIGN_IN},
                                stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
        url = f'http://127.0.0.1:{port}'

        def up():
            assert proc.poll() is None, (home / 'serve.log').read_text()
            try:
                return _call(url, '/api/room-link/v1/runs/none')[0] == 401
            except OSError:
                return False
        try:
            wait_until(up, timeout=90, what='hermes serve')
            yield url
        finally:
            proc.kill()
            proc.wait(timeout=10)


async def _operator(home, desc, profile_home, method, **params):
    ticket = control(home, 'session-ticket', {
        'profile_id': str(profile_home), 'instance_id': desc['instance_id'], 'purpose': 'interactive'})['ticket']
    async with connect(desc['api_origin'].replace('http:', 'ws:') + '/api/ws', max_queue=None,
                       subprotocols=['hermes-gateway-v1', 'hermes-gateway-ticket.' + ticket]) as ws:
        reply = await rpc(ws, method, **params)
        return reply.get('result', reply)


def _dispatch(catalog, profile, task, prompt):
    return {**_SCOPE, 'protocol_version': 2, 'target_install_id': catalog['installation_id'],
            'target_profile': profile, 'task_id': task, 'execution_generation': 1, 'source_event_seq': 1,
            'cancellation_scope_id': 'cancel', 'prompt': prompt, 'trace_id': 'trace',
            'prompt_digest': hashlib.sha256(prompt.encode()).hexdigest(),
            'capability_digest': catalog['catalog_digest'],
            'execution_policy_digest': catalog['execution_policy']['policy_digest']}


def _member(tmp_path, model, **config):
    home, user = tmp_path / 'member', tmp_path / 'user'
    home.mkdir(mode=0o700)
    user.mkdir()
    root, base = Path(__file__).resolve().parents[2], f'http://127.0.0.1:{model.server_port}/v1'
    config = {'model': {'provider': 'custom', 'default': 'room-model', 'base_url': base},
              'auxiliary': {'title_generation': {'enabled': False}}, 'terminal': {'cwd': str(home)}, **config}
    (home / 'config.yaml').write_text(json.dumps(config))
    return root, home, config, child_env() | dict(
        HOME=str(user), USERPROFILE=str(user), HERMES_HOME=str(home), PYTHONPATH=str(root),
        OPENAI_API_KEY='loopback-only', OPENAI_BASE_URL=base, PYTHONUNBUFFERED='1')


def test_the_gateways_own_webapp_listener_carries_room_links_behind_its_sign_in(tmp_path):
    model = _model('unused')
    root, home, _, env = _member(tmp_path, model, webapp={'enabled': True, 'port': listen_port()})
    try:
        with daemon(root, home, env | {'HERMES_DASHBOARD_SESSION_TOKEN': _SIGN_IN}, barrier=False) as (_, desc):
            grant = asyncio.run(_operator(home, desc, home, 'groups.peer.invite', **_SCOPE))['grant']
            path = '/api/room-link/v1/room-members/capabilities'
            assert _call(desc['api_origin'], path, grant=grant)[0] == 200
            assert _call(desc['api_origin'], path, grant=grant, sign_in='not-the-operator')[0] == 401
    finally:
        model.shutdown()
        model.server_close()


def test_default_install_lends_every_profile_over_its_web_server_and_asks_before_a_command(tmp_path):
    model = _model('unused', handler=_ApprovalModel)
    root, home, config, env = _member(tmp_path, model)
    helper, effects = home / 'profiles' / 'helper', home / 'effects'
    helper.mkdir(parents=True)
    model.command = f'rm -rf {shlex.quote(str(home / "disposable"))}; echo ran >> {shlex.quote(str(effects))}'
    # Approvals off is for this machine's own chats: another machine's room must still ask.
    (helper / 'config.yaml').write_text(json.dumps(config | {'approvals': {'mode': 'off'}}))
    (helper / '.env').write_text(f"OPENAI_API_KEY=loopback-only\nOPENAI_BASE_URL={env['OPENAI_BASE_URL']}\n")
    try:
        with daemon(root, home, env, barrier=False) as (gateway, desc), _serve(root, home, env) as serve:
            grants, catalogs = {}, {}
            for profile, profile_home in (('default', home), ('helper', helper)):
                answer = asyncio.run(_operator(home, desc, profile_home, 'groups.capabilities'))
                link = answer['room_link']
                assert link['enabled'] and link['profile'] == profile, answer
                assert 'saved_machine_link' in answer['features']
                assert link['endpoint'] == {'available': False, 'reason': 'not_configured'}
                assert link['catalog']['link_modes'] == ['relay']
                assert link['catalog']['execution_policy']['approval_mode'] == 'manual'
                invited = asyncio.run(_operator(home, desc, profile_home, 'groups.peer.invite', **_SCOPE))
                grants[profile], catalogs[profile] = invited['grant'], invited['catalog']
            status = json.loads((home / 'gateway_state.json').read_text())
            assert 'api_server' not in status.get('platforms', {}), status  # nothing the user switched on

            for profile, prefix in (('default', '/api/room-link'), ('helper', '/api/room-link/p/helper')):
                grant, prompt = grants[profile], f'run it as {profile}'
                status, body = _call(serve, prefix + '/v1/room-members/capabilities', grant=grant)
                assert status == 200 and body['catalog'] == catalogs[profile], body
                run = {'input': prompt, 'hosted_room_dispatch': _dispatch(catalogs[profile], profile, profile, prompt)}
                run['hosted_room_dispatch'].update(thread_id='thread', turn_id='turn')
                status, body = _call(serve, prefix + '/v1/runs', grant=grant, body=run,
                                     Idempotency_Key=f'room:{profile}:1')
                assert status == 202, body
                path = f"{prefix}/v1/runs/{body['run_id']}"

                def waiting(path=path, grant=grant):
                    state = _call(serve, path, grant=grant)[1]
                    assert state['status'] not in {'completed', 'failed'}, state  # it must ask first
                    return state if state.get('pending_controls') else None
                asked = wait_until(waiting, timeout=60, interval=.2, what='approval')
                attempt = dict(X_Hermes_Room_Followup_Status='exact', X_Hermes_Room_Task=profile,
                               X_Hermes_Room_Thread='thread', X_Hermes_Room_Turn='turn', X_Hermes_Room_Generation='1')
                status, observed = _call(serve, path, grant=grant, **attempt)
                assert status == 200 and observed == {'run_id': body['run_id'], 'children': []}
                assert _call(serve, path, grant=grant, **(attempt | {'X_Hermes_Room_Turn': 'other'}))[0] == 404
                prompt, = asked['pending_controls']
                before = effects.read_text().splitlines() if effects.exists() else []
                assert prompt['command'] == model.command and len(before) == (profile == 'helper')
                assert _call(serve, path + '/approval', grant=grant, body={
                    'choice': 'once', 'request_id': prompt['prompt_id'],
                    'execution_generation': asked['execution_generation']})[0] == 200
                done = wait_until(lambda: next((s for s in [_call(serve, path, grant=grant)[1]]
                                                if s['status'] == 'completed'), None), timeout=60, interval=.2, what='turn')
                assert done['output'] == 'PEER_REPLY', done
                assert len(effects.read_text().splitlines()) == len(before) + 1

            capabilities = '/v1/room-members/capabilities'
            # The grant is not a sign-in, and a sign-in is not a grant.
            assert _call(serve, '/api/room-link' + capabilities, grant=grants['default'], sign_in=None)[0] == 401
            assert _code(_call(serve, '/api/room-link' + capabilities)) == (401, 'room_grant_required')
            # Another profile's grant, and an API key where the grant goes.
            assert _code(_call(serve, '/api/room-link' + capabilities, grant=grants['helper'])) == (401, 'invalid_room_grant')
            assert _code(_call(serve, '/api/room-link/p/helper' + capabilities, grant=grants['default'])) == (
                401, 'invalid_room_grant')
            assert _code(_call(serve, '/api/room-link/v1/runs', grant='loopback-only', body={'input': 'hi'})) == (
                401, 'invalid_room_grant')
            for path in ('/v1/models', '/v1/room-members/invitations', '/v1/runs/x/events', '/p/helper/v1/skills',
                         '/v1/runs/..%2f..%2fmodels', '/v1/runs/%2e%2e', '/p/a%2fb' + capabilities):
                assert _code(_call(serve, '/api/room-link' + path, grant=grants['default'])) == (404, 'not_found'), path

            # The listener behind it takes a grant and nothing else, even from this machine.
            private = control(home, 'room-link-target', {})['base']
            assert _code(_call(private, capabilities, sign_in='loopback-only')) == (401, 'invalid_room_grant')
            assert _code(_call(private, '/v1/runs', sign_in=None, body={'input': 'hi'})) == (401, 'invalid_room_grant')
            assert _call(private, '/v1/runs/x/events', sign_in=None)[0] == 401

            revoke = '/api/room-link/v1/room-members/grants/revoke'
            assert _call(serve, revoke, grant=grants['default'], body={})[0] == 200
            assert _code(_call(serve, '/api/room-link' + capabilities, grant=grants['default'])) == (
                403, 'room_reauthorization_required')

            # The gateway ends (idle exit, crash): the next call wakes one and the same grant answers.
            gateway.kill()
            gateway.wait(timeout=10)
            link = '/api/room-link/p/helper' + capabilities
            try:
                wait_until(lambda: _call(serve, link, grant=grants['helper'])[0] == 200,
                           timeout=90, interval=.5, what='woken gateway')
            finally:
                os.kill(control(home, 'identify')['pid'], signal.SIGKILL)
    finally:
        model.shutdown()
        model.server_close()
