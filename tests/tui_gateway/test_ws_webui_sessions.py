"""Exercise legacy webui frames through the canonical websocket dispatch boundary."""
import asyncio
from types import SimpleNamespace

import pytest

from tui_gateway.contracts import CANONICAL_METHODS
from tui_gateway.contracts.registry import canonical_param_problems
from tui_gateway.ws import WSTransport, _dispatch_request


@pytest.mark.asyncio
@pytest.mark.parametrize('method', ['session.create', 'session.resume'])
async def test_webui_can_submit_before_first_build(method):
    info = {'lazy': True, 'profile_name': 'default', 'desktop_protocol': 'hermes-gateway-v1'}
    snapshot = {'session_id': 's', 'authority_epoch': 'epoch', 'info': info}
    seen = []

    async def dispatch(req):
        seen.append(req['params'])
        if req['method'] == 'prompt.submit':
            return {'result': {'status': 'queued'}}
        return {'result': snapshot}

    authority = SimpleNamespace(actor=None, dispatch=dispatch)
    transport = WSTransport(None, asyncio.get_running_loop())

    async def send(name, **params):
        req = {'jsonrpc': '2.0', 'method': name, 'params': params, 'id': len(seen) + 1}
        return await _dispatch_request(authority, req, name, transport)

    extra = {'fast': False, 'reasoning_effort': 'low'} if method == 'session.create' else {'session_id': 's'}
    reply = await send(method, source='webui', cols=80, profile='default', **extra)
    assert not canonical_param_problems(CANONICAL_METHODS[method], seen[-1])
    if method == 'session.create':
        assert seen[-1] == dict(source='gui', profile='default', reasoning='low', service_tier='normal')
    assert reply['result']['info'].get('lazy') is not True
    assert reply['result']['info']['profile_name'] == 'default'
    assert info['lazy'] is True
    await send('prompt.submit', session_id='s', text='hello')
    assert seen[-1]['submission_id']
    await send('prompt.submit', session_id='s', text='hello', submission_id='existing')
    assert seen[-1]['submission_id'] == 'existing'
    await send('prompt.submit', session_id='other', text='hello')
    assert 'submission_id' not in seen[-1]
    native = await send('session.resume', session_id='s')
    assert native['result']['info']['lazy'] is True
    await send('prompt.submit', session_id='s', text='hello')
    assert 'submission_id' not in seen[-1]
