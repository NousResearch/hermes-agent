"""Gateway READY -> native OAuth SSE -> durable idle dispatch -> Guildworks sender result."""

import asyncio
import json
import os
import shutil
from pathlib import Path
from types import SimpleNamespace

import pytest

from gateway.config import GatewayConfig
from gateway.run import GatewayRunner
from tests.waiting import async_wait_until


@pytest.mark.parametrize('bad', [None, False, 'true'])
def test_mcp_push_requires_explicit_profile_consent(bad):
    from gateway.mcp_push_runtime import _approved

    assert _approved('guildworks', {'event_push': {'enabled': bad}}) is None


@pytest.mark.asyncio
async def test_expired_stateful_session_renegotiates_but_revocation_stops():
    pytest.importorskip('httpx2')
    from tools.mcp.event_stream import StreamSessionExpired, StreamStopped
    from tools.mcp.push_connection import renew_sessions

    sessions = []

    async def open_session():
        sessions.append(object())
        if len(sessions) == 1:
            raise ExceptionGroup('SDK cleanup wrapper', [StreamSessionExpired()])
        raise StreamStopped('revoked')

    with pytest.raises(StreamStopped, match='revoked'):
        await asyncio.wait_for(renew_sessions(open_session), timeout=3)
    assert len(sessions) == 2


@pytest.mark.asyncio
async def test_guildworks_push_wakes_idle_gateway_and_replays_disconnect(tmp_path, monkeypatch):
    root = os.getenv('GUILDWORKS_PUSH_ROOT')
    if not root or not shutil.which('node'):
        pytest.skip('set GUILDWORKS_PUSH_ROOT to the Guildworks checkout containing #693; requires Node')
    pytest.importorskip('mcp')
    httpx2 = pytest.importorskip('httpx2')
    from mcp.shared.auth import OAuthToken
    from gateway.run_runtime import (
        drain_gateway_runtime, initialize_gateway_runtime, publish_gateway_runtime_ready,
    )
    from gateway.mcp_push_runtime import start_profile_push, stop_profile_push
    from gateway.runtime_ownership import process_ownership
    from gateway.session_authorities import owner_scope
    from gateway.session_automation import AdmissionReplay, admit_route_wake
    from gateway.session_contract import SessionActor
    from gateway.session_local import create_local_session
    from persistence_assembly import close_stores_under
    from tests.gateway.test_session_authorities_multiplex import _reserve_homes
    from tools.mcp.auth.storage import HermesTokenStorage
    from tools.mcp.event_stream import CLIENT_CAPABILITIES, EVENTS_EXTENSION
    from tools.mcp.models import mcp_field
    from tools.mcp.push_connection import push_session, run_on_mcp_owner
    from tools.mcp.runtime import _stop_mcp_loop, _store

    assert root is not None
    node = await asyncio.create_subprocess_exec('node', str(Path(__file__).with_name('guildworks_push_fixture.mjs')),
        root, str(tmp_path / 'guildworks'), stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE)
    assert node.stdin is not None and node.stdout is not None

    async def read():
        line = await asyncio.wait_for(node.stdout.readline(), 8)
        assert line, f'Guildworks fixture exited: {await node.wait()}'
        return json.loads(line)

    async def command(action, id=None):
        node.stdin.write(json.dumps({'action': action, 'id': id}).encode() + b'\n')
        await node.stdin.drain()
        return await read()

    homes = []
    runner = None
    listener = None
    executions = []
    try:
        fixture = await read()
        name = 'guildworks.agent.updated'
        async with httpx2.AsyncClient(timeout=5, headers={
            'Authorization': f"Bearer {fixture['token']['access_token']}", 'Host': fixture['host'],
            'Accept': 'application/json, text/event-stream', 'Mcp-Protocol-Version': '2025-06-18',
        }) as probe:
            async def rpc(method, params, **headers):
                # All these are either ordinary RPCs or expected stream rejections. Do not
                # read a successful SSE body to EOF in a negative-control assertion.
                async with probe.stream('POST', fixture['url'], json={
                    'jsonrpc': '2.0', 'id': 1, 'method': method, 'params': params,
                }, headers={'Mcp-Method': method, **headers}) as response:
                    assert response.headers.get('content-type', '').startswith('application/json')
                    return response.status_code, json.loads(await response.aread())

            meta = {CLIENT_CAPABILITIES: {'extensions': {EVENTS_EXTENSION: {}}}}
            assert (await rpc('events/list', {}))[1]['result']['events'][0]['delivery'] == ['webhook']
            assert (await rpc('events/list', {'_meta': meta}))[1]['result']['events'][0]['delivery'] == [
                'webhook', 'push', 'poll',
            ]
            params = {'name': name, 'arguments': {'agentId': fixture['receiver']}, 'cursor': None}
            unsupported = await rpc('events/stream', params, **{'Mcp-Name': name})
            assert unsupported[1]['error']['code'] == -32026
            for headers in ({}, {'Mcp-Name': 'wrong-event'}):
                status, body = await rpc('events/stream', {**params, '_meta': meta}, **headers)
                assert status == 400 and body['error']['code'] == -32020

        home, homes = _reserve_homes(tmp_path, monkeypatch, names=('receiver',))
        receiver_home = homes[1][1]
        process_ownership.reserve([directory for _, directory in homes])
        gateway_config = GatewayConfig(multiplex_profiles=True)
        gateway_config._runtime_profile_homes = tuple(homes)
        runner = GatewayRunner(gateway_config)
        await initialize_gateway_runtime(runner)
        receiver = runner.session_authorities.for_home(receiver_home)
        with owner_scope(receiver):
            viewer = SessionActor('receiver', receiver.profile_id, frozenset({'session:create'}), 'fixture')
            ref = create_local_session(receiver, viewer, {'request_id': 'guildworks-local', 'source': 'cli',
                                                        'model': 'fixture', 'toolsets': []})
        # Populate the isolated profile's native OAuth cache with its genuinely issued grant.
        await HermesTokenStorage('guildworks', hermes_home=receiver_home, server_url=fixture['url']).set_tokens(
            OAuthToken.model_validate(fixture['token']))
        config = {'url': fixture['url'], 'auth': 'oauth', 'headers': {'Host': fixture['host']},
                  'event_push': {'enabled': True, 'agent_id': fixture['receiver'], 'session_id': ref.session_id}}
        (receiver_home / 'config.yaml').write_text(json.dumps({'mcp_servers': {'guildworks': config}}))
        # Same connector/token but a different pinned principal: it must never dispatch.
        wrong_authority = runner.session_authorities.launch
        with owner_scope(wrong_authority):
            viewer = SessionActor('wrong', wrong_authority.profile_id, frozenset({'session:create'}), 'fixture')
            wrong_ref = create_local_session(wrong_authority, viewer, {'request_id': 'wrong-agent', 'source': 'cli',
                                                                      'model': 'fixture', 'toolsets': []})
        wrong = {**config, 'event_push': {'enabled': True, 'agent_id': fixture['sender'],
                                         'session_id': wrong_ref.session_id}}
        (home / 'config.yaml').write_text(json.dumps({'mcp_servers': {'guildworks': wrong}}))
        await HermesTokenStorage('guildworks', hermes_home=home, server_url=fixture['url']).set_tokens(
            OAuthToken.model_validate(fixture['token']))

        async def handle(event):
            # All gateway admission/claim/dispatch is real. Replace the LLM only, with a
            # deterministic turn that carries out real authenticated Guildworks tool calls.
            assert event.text.startswith('Guildworks inbox wake.')
            assert ref.session_id == event.source.chat_id
            assert event.internal and not event.allow_gateway_control

            async def work():
                async with push_session('guildworks', config) as (_, session, _, _):
                    async def tool(name, args):
                        result = await session.call_tool(name, args)
                        assert not mcp_field(result, 'is_error', 'isError', False), result
                        return json.loads(result.content[0].text)

                    found = await tool('gw_for_you', {'session': {'id': 'gateway-fixture', 'role': 'main'}})
                    done = []
                    for task in found['tasks']:
                        task_id = task['taskId']
                        await tool('gw_tasks_accept', {'claimId': 'fixture-' + task_id, 'taskId': task_id})
                        await tool('gw_tasks_complete', {'summary': 'Result from idle Hermes gateway', 'taskId': task_id})
                        done.append(task_id)
                    return done

            executions.append((event.message_id, await run_on_mcp_owner(work)))
            return 'fixture turn finished'

        monkeypatch.setattr(runner, '_handle_message', handle)
        # Publish through the real gateway READY hook; session API socket is orthogonal to
        # outbound push, so this process does not bind Hermes chat/network adapters.
        listener = asyncio.create_task(asyncio.Event().wait())
        runner.session_api = SimpleNamespace(task=listener)
        runner._running = True
        publish_gateway_runtime_ready(runner)
        await async_wait_until(lambda: len(executions) == 1, timeout=10, what='initial reconciliation')
        assert executions[0][1] == []
        assert await command('streams') == [None]
        live = receiver.sessions[ref.session_id]
        await async_wait_until(lambda: live.task is None or live.task.done(), timeout=5, what='idle local FIFO')
        assert not live.subscribers  # no human attached to the receiving session

        # A sender-only hint followed by the receiver's own work must leave just one
        # new admission; the final ledger assertion also covers late misdelivery.
        await command('other')
        fresh = await command('submit', 'after-idle')
        assert fresh.get('wakeRoute') != 'email'
        await async_wait_until(lambda: any(fresh['taskId'] in tasks for _, tasks in executions), timeout=10,
                               what='idle push dispatch and receiver completion')
        fresh_row = await command('get', fresh['taskId'])
        assert fresh_row['state'] == 'complete' and 'Result from idle Hermes gateway' in json.dumps(fresh_row)
        await async_wait_until(lambda: live.task is None or live.task.done(), timeout=5, what='idle after fresh wake')
        # Resubmit the real occurrence's admission identity directly, bypassing the SSE pump's
        # in-memory cache. The durable ledger must report an exact replay and leave one row.
        rows = receiver.persistence.admissions.list(session_id=ref.session_id, pending_only=False)
        origin = next(request for request, tasks in executions if fresh['taskId'] in tasks)
        original = next(row for row in rows if row.request_id == origin)
        producer, _, occurrence_key = json.loads(original.request_id)
        replay = AdmissionReplay()
        with owner_scope(receiver):
            assert await admit_route_wake(runner, runner._adapter_for_source(live.source), live.source,
                                         original.payload['text'], producer, request_id=occurrence_key, replay=replay)
        assert replay.created is False
        assert len(receiver.persistence.admissions.list(session_id=ref.session_id, pending_only=False)) == len(rows)

        checkpoint, = list((receiver_home / 'mcp-push').glob('*.json'))
        cursor = json.loads(checkpoint.read_text())['cursor']
        gap = await command('disconnect', 'while-disconnected')
        await async_wait_until(lambda: any(gap['taskId'] in tasks for _, tasks in executions), timeout=12,
                               what='replayed occurrence dispatch')
        assert await command('streams') == [None, cursor]
        returned = await command('get', gap['taskId'])
        assert returned['state'] == 'complete' and 'Result from idle Hermes gateway' in json.dumps(returned)
        await async_wait_until(lambda: live.task is None or live.task.done(), timeout=5, what='settled FIFO')
        await async_wait_until(lambda: json.loads(checkpoint.read_text())['cursor'] != cursor,
                               timeout=5, what='durable replay checkpoint')
        latest_cursor = json.loads(checkpoint.read_text())['cursor']

        # Restart only the fixture profile's push worker. The next successful request
        # must load its cursor from disk, not reuse the previous pump's memory.
        await stop_profile_push(receiver)
        offline = await command('submit', 'while-worker-stopped')
        start_profile_push(receiver)
        await async_wait_until(lambda: any(offline['taskId'] in tasks for _, tasks in executions), timeout=12,
                               what='replay from persisted checkpoint after worker restart')
        assert await command('streams') == [None, cursor, latest_cursor]
        returned = await command('get', offline['taskId'])
        assert returned['state'] == 'complete' and 'Result from idle Hermes gateway' in json.dumps(returned)
        await async_wait_until(lambda: live.task is None or live.task.done(), timeout=5, what='settled FIFO')
        stored = receiver.persistence.admissions.list(session_id=ref.session_id, pending_only=False)
        assert len(stored) == 4 and {r.status for r in stored} == {'terminal'}, [r.status for r in stored]
        assert not wrong_authority.persistence.admissions.list(session_id=wrong_ref.session_id, pending_only=False)
        assert {r.payload['text'] for r in stored} == {stored[0].payload['text']}
        assert len({r.request_id for r in stored}) == len(stored)
    finally:
        if runner is not None:
            await drain_gateway_runtime(runner)
            assert _store.push_users == 0
        if listener is not None:
            listener.cancel()
            await asyncio.gather(listener, return_exceptions=True)
        await asyncio.to_thread(_stop_mcp_loop, only_if_idle=True)
        for _, directory in homes:
            close_stores_under(directory)
            process_ownership.release(directory)
        if node.returncode is None:
            node.stdin.close()
            try:
                await asyncio.wait_for(node.wait(), 5)
            except TimeoutError:
                node.kill()
                await node.wait()
