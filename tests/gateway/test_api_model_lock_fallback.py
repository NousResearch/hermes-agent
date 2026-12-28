"""A confirmed Browser model lock on a canonical API turn never falls back (main parity).

One ordinary daemon with the API server: the locked primary answers 429 ``insufficient_quota``
and ``fallback_providers`` names a healthy backup. Main builds the locked agent with
``fallback_model=None`` and fails a turn served by another runtime; the shared owner must too.
"""
import asyncio
import json
import os
from pathlib import Path

import aiohttp
import pytest

from tests.gateway.fixtures.local_recovery_probe import child_env, daemon
from tests.loopback_ports import listen_port
from tests.gateway.test_managed_worker_construct import Backup, Primary, _serve


@pytest.mark.platforms("linux")
def test_locked_session_chat_does_not_fall_back_to_the_profile_chain(tmp_path):
    root = Path(__file__).resolve().parents[2]
    home, user = tmp_path / 'state', tmp_path / 'user'
    home.mkdir(mode=0o700)
    user.mkdir()
    primary, backup = _serve(Primary), _serve(Backup)
    primary.refuse = True
    purl, burl = (f'http://127.0.0.1:{s.server_port}/v1' for s in (primary, backup))
    api_port = listen_port()
    config = {'model': {'provider': 'custom', 'default': 'primary-model', 'base_url': purl},
              'gateway': {'multiplex_profiles': False,
                          'platforms': {'api_server': {'enabled': True, 'port': api_port, 'host': '127.0.0.1'}}},
              'auxiliary': {'title_generation': {'enabled': False}}, 'terminal': {'cwd': str(home)},
              'platform_toolsets': {'api_server': []},
              'fallback_providers': [{'provider': 'custom', 'model': 'backup-model', 'base_url': burl,
                                      'api_key': 'loopback-only'}]}
    (home / 'config.yaml').write_text(json.dumps(config), encoding='utf-8')
    env = {**child_env(), **{k: os.environ[k] for k in ('TIRITH_ENABLED',) if k in os.environ}}
    env.update(HOME=str(user), USERPROFILE=str(user), HERMES_HOME=str(home), PYTHONPATH=str(root),
               OPENAI_API_KEY='loopback-only', OPENAI_BASE_URL=purl, API_SERVER_KEY='lock-owned-secret',
               API_SERVER_ENABLED='true', API_SERVER_PORT=str(api_port), PYTHONUNBUFFERED='1')

    async def exercise():
        headers = {'Authorization': 'Bearer lock-owned-secret'}
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=90)) as client:
            base = f'http://127.0.0.1:{api_port}/api/sessions'
            async with client.post(base, json={'id': 'locked', 'title': 'Locked'}, headers=headers) as response:
                assert response.status in (200, 201), await response.text()
            async with client.post(f'{base}/locked/chat', headers=headers, json={
                    'message': 'NEED_FALLBACK', 'provider': 'custom', 'model': 'primary-model',
                    'require_model_lock': True}) as response:
                return response.status, await response.text()
    try:
        with daemon(root, home, env, barrier=False):
            status, text = asyncio.run(exercise())
    finally:
        for server in (primary, backup):
            server.shutdown()
            server.server_close()
    assert primary.requests, (status, text)
    assert backup.requests == [], 'a confirmed model lock was served by the profile fallback chain'
    body = json.loads(text)
    assert body['status'] == 'failed' and 'BACKUP_OK' not in text, body
    assert body['usage']['runtime']['model_lock'] == 'confirmed', body


def test_locked_turn_served_by_another_runtime_settles_failed(api):
    """Main's settlement refusal: a locked turn whose agent ran on another provider/model is a
    failed turn carrying the mismatch, never a completed answer from the wrong runtime."""
    from types import SimpleNamespace
    from gateway.run_turn_runner import _settle_api_runtime_lock
    from gateway.session_api_turn import api_execution

    agent = SimpleNamespace(provider='custom', model='backup-model', _hermes_api_runtime={'provider': 'custom'})
    result, captured = {'final_response': 'BACKUP_OK', 'completed': True}, {'usage': {}}
    token = api_execution.set({'adapter': api, 'settings': {
        'confirmed_runtime_lock': True, 'route': {'provider': 'custom', 'model': 'primary-model'},
        'route_source': 'raw_request'}})
    try:
        _settle_api_runtime_lock(agent, result, captured)
    finally:
        api_execution.reset(token)
    assert result['failed'] is True and result['completed'] is False and result['final_response'] == ''
    assert 'confirmed model lock runtime mismatch' in result['error']


def test_named_provider_lock_still_refuses_a_different_provider_class(api):
    """The resolved identity a named lock is held to (``custom``) is the lock's own resolution,
    never the serving agent's provider: an agent on another provider still fails the turn."""
    from types import SimpleNamespace
    from gateway.run_turn_runner import _settle_api_runtime_lock
    from gateway.session_api_turn import api_execution

    agent = SimpleNamespace(provider='openrouter', model='model-b')
    result, captured = {'final_response': 'WRONG_OK', 'completed': True}, {'usage': {}}
    token = api_execution.set({'adapter': api, 'resolved_runtime': {'provider': 'custom'}, 'settings': {
        'confirmed_runtime_lock': True, 'route': {'provider': 'my-gateway', 'model': 'model-b'},
        'route_source': 'raw_request'}})
    try:
        _settle_api_runtime_lock(agent, result, captured)
    finally:
        api_execution.reset(token)
    assert result['failed'] is True and result['final_response'] == ''
    assert 'expected provider=my-gateway model=model-b; actual provider=openrouter' in result['error']


@pytest.mark.platforms("linux")
def test_named_custom_provider_session_stream_confirmed_lock(tmp_path):
    """Regression for #148601: a named provider resolves to the 'custom' runtime class."""
    root = Path(__file__).resolve().parents[2]
    home, user = tmp_path / 'state', tmp_path / 'user'
    home.mkdir(mode=0o700)
    user.mkdir()
    primary = _serve(Primary)
    purl = f'http://127.0.0.1:{primary.server_port}/v1'
    api_port = listen_port()
    config = {
        'model': {'provider': 'my-gateway', 'default': 'model-a'},
        'providers': {'my-gateway': {'base_url': purl, 'key_env': 'MY_GATEWAY_KEY'}},
        'gateway': {'multiplex_profiles': False, 'platforms': {
            'api_server': {'enabled': True, 'port': api_port, 'host': '127.0.0.1'}}},
        'auxiliary': {'title_generation': {'enabled': False}},
        'terminal': {'cwd': str(home)},
        'platform_toolsets': {'api_server': []},
    }
    (home / 'config.yaml').write_text(json.dumps(config), encoding='utf-8')
    (home / '.env').write_text('MY_GATEWAY_KEY=loopback-only\n', encoding='utf-8')
    env = {**child_env(), **{k: os.environ[k] for k in ('TIRITH_ENABLED',) if k in os.environ}}
    env.update(HOME=str(user), USERPROFILE=str(user), HERMES_HOME=str(home), PYTHONPATH=str(root),
               MY_GATEWAY_KEY='loopback-only', API_SERVER_KEY='lock-owned-secret',
               API_SERVER_ENABLED='true', API_SERVER_PORT=str(api_port), PYTHONUNBUFFERED='1')

    async def exercise():
        headers = {'Authorization': 'Bearer lock-owned-secret'}
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=90)) as client:
            base = f'http://127.0.0.1:{api_port}/api/sessions'
            async with client.post(base, json={'id': 'locked', 'title': 'Locked'}, headers=headers) as response:
                assert response.status in (200, 201), await response.text()
            async with client.post(f'{base}/locked/chat/stream', headers=headers, json={
                    'message': 'hi', 'provider': 'my-gateway', 'model': 'model-b',
                    'require_model_lock': True}) as response:
                assert response.status == 200, await response.text()
                return await response.text()

    try:
        with daemon(root, home, env, barrier=False):
            body = asyncio.run(exercise())
    finally:
        primary.shutdown()
        primary.server_close()

    assert any(request.get('model') == 'model-b' for request in primary.requests), body
    assert 'PRIMARY_OK' in body, body
    assert 'event: run.completed' in body, body
    assert 'event: run.failed' not in body, body


def test_unlocked_routed_turn_records_the_served_runtime(api):
    """#118254: an unlocked API turn that named a model records what served it (fallback
    included) so the OpenAI-compatible doors report it, and never fails on a mismatch."""
    from types import SimpleNamespace
    from gateway.run_turn_runner import _settle_api_runtime_lock
    from gateway.session_api_turn import api_execution

    agent = SimpleNamespace(provider='custom', model='backup-model', _hermes_api_runtime={'provider': 'custom'})
    result, captured = {'final_response': 'BACKUP_OK', 'completed': True}, {'usage': {}}
    token = api_execution.set({'adapter': api, 'settings': {
        'requested_model': 'other-model', 'requested_runtime': {'provider': '', 'model': 'other-model'},
        'route_source': 'raw_request'}})
    try:
        _settle_api_runtime_lock(agent, result, captured)
    finally:
        api_execution.reset(token)
    assert result == {'final_response': 'BACKUP_OK', 'completed': True}
    assert captured['usage']['runtime']['model'] == 'backup-model'
    assert captured['usage']['runtime']['requested']['model'] == 'other-model'


def test_unrouted_turn_records_no_runtime(api):
    from types import SimpleNamespace
    from gateway.run_turn_runner import _settle_api_runtime_lock
    from gateway.session_api_turn import api_execution

    captured = {'usage': {}}
    token = api_execution.set({'adapter': api, 'settings': {'route_source': 'global'}})
    try:
        _settle_api_runtime_lock(SimpleNamespace(provider='custom', model='m'), {'completed': True}, captured)
    finally:
        api_execution.reset(token)
    assert captured == {'usage': {}}
