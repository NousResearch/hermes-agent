"""A caller leaving after rotation must not discard a still-deliverable refresh (#162048)."""

import asyncio
import json
import threading

import anyio
import pytest

from tests.tools.mcp.fixtures import RunningFakeHttpMcpServer, RunningFakeOAuthServer, get_server_entry, reset_mcp_state
from tests.tools.mcp.test_mcp_oauth_refresh_outage import _SignedIn
from tools.mcp.auth import HermesTokenStorage, coordinator, login_device, refresh, suppress_interactive_oauth
from tools.mcp.connection import MCPServerTask, sdk_httpx
from tools.mcp.manager import register_mcp_servers
from tools.mcp.models import get_runtime_store
from tools.mcp.runtime import _drain_mcp_loop_tasks, borrowed_mcp_loop, shutdown_mcp_servers
from tools.mcp.transport import _build_mcp_http_client


def _client(signed_in):
    httpx = sdk_httpx()
    return _build_mcp_http_client(httpx, signed_in.url, headers=None, timeout=httpx.Timeout(5),
                                  ssl_verify=True, client_cert=None, oauth_auth=signed_in.provider)


@pytest.mark.parametrize('leave', ['cancel', 'scope', 'concurrent', 'peer', 'timeout', 'drain', 'drain_timeout', 'save_error'])
def test_refresh_in_flight(hermes_home, monkeypatch, caplog, leave):
    async def run():
        rotated, deliver = asyncio.Event(), asyncio.Event()

        async def pause_response(response):
            if response.request.url.path == '/token':
                # The server has rotated, but the SDK has not yet read the body.
                rotated.set()
                # Independent release even if the shield accidentally outlives its deadline.
                release = asyncio.get_running_loop().call_later(3, deliver.set)
                try:
                    await deliver.wait()
                finally:
                    release.cancel()

        async with _client(signed_in) as client:
            client.event_hooks['response'].append(pause_response)
            scope = anyio.CancelScope()

            async def request():
                with scope:
                    await client.get(signed_in.url)
                    assert leave == 'concurrent', 'cancelled request unexpectedly completed'

            caller = asyncio.create_task(request())
            await asyncio.wait_for(rotated.wait(), 3)
            if leave in ('concurrent', 'peer'):
                peer = asyncio.create_task(client.get(signed_in.url))
                await asyncio.sleep(0)
                if leave == 'peer':
                    caller.cancel()
                deliver.set()
                if leave == 'peer':
                    with pytest.raises(asyncio.CancelledError):
                        await caller
                    await peer
                else:
                    await asyncio.gather(caller, peer)
                sent = [r['headers'].get('authorization') for r in srv.config.requests if r['path'] == '/mcp']
                assert sent == [f'Bearer {srv.config.refreshed_token}'] * (1 if leave == 'peer' else 2)
            else:
                loop = asyncio.get_running_loop()
                started = loop.time()
                if leave not in ('timeout', 'drain_timeout'):
                    loop.call_later(0.02, deliver.set)
                if leave.startswith('drain'):
                    # This private loop has no unrelated work or pytest tasks.
                    await _drain_mcp_loop_tasks(timeout=0.5)
                    assert caller.cancelled()
                elif leave == 'scope':
                    scope.cancel()
                    await caller
                    assert scope.cancelled_caught
                else:
                    caller.cancel()
                    loop.call_soon(caller.cancel)
                    with pytest.raises(asyncio.CancelledError):
                        await caller
                assert loop.time() - started < 2
                assert not any(r['path'] == '/mcp' for r in srv.config.requests)
            assert signed_in.provider._hermes_fence is None
            with anyio.fail_after(1):
                async with signed_in.provider.context.lock:
                    pass
        if leave == 'save_error':
            await refresh.settle_refreshes(signed_in.storage._tokens_path())  # the refresh outlives its caller and reports the failure itself
            assert 'OSError' in caplog.text and 'was not saved' in caplog.text
            assert 'private-test-detail' not in caplog.text
            return
        if leave in ('timeout', 'drain_timeout'):
            return
        # A fresh provider has only the durable grant, not the first one's memory.
        srv.config.reject_refresh = True
        coordinator.reset_manager_for_tests()
        signed_in.provider = coordinator.get_manager().get_or_build_provider('srv', signed_in.url, {})
        async with _client(signed_in) as client:
            await client.get(signed_in.url)
        assert srv.config.requests[-1]['headers'].get('authorization') == f'Bearer {srv.config.refreshed_token}'
        assert [r['path'] for r in srv.config.requests].count('/token') == 1
        assert (await signed_in.storage.get_tokens()).refresh_token == f'{srv.config.refresh_token}-1'

    with reset_mcp_state(), RunningFakeOAuthServer() as srv, suppress_interactive_oauth():
        signed_in = _SignedIn(hermes_home, srv, monkeypatch)
        if leave == 'save_error':
            async def fail_save(tokens):
                raise OSError('private-test-detail')

            monkeypatch.setattr(signed_in.provider.context.storage, 'set_tokens', fail_save)
        if leave == 'timeout':
            monkeypatch.setattr(coordinator, '_OAUTH_REQUEST_TIMEOUT_SECONDS', 0.5)
        asyncio.run(run())


@pytest.mark.parametrize('names', [None, {'srv'}])
def test_reload_during_stalled_refresh(hermes_home, monkeypatch, names):
    # Scale down the grace and shutdown deadlines, not the ordinary exchange timeout.
    monkeypatch.setattr(refresh, '_SHUTDOWN_GRACE_SECONDS', 0.1)
    started = threading.Event()
    exchange = refresh._exchange

    async def stall_once(*args):
        if not started.is_set():
            started.set()
            # No rotation: the replacement connection can still refresh. Independent
            # release prevents an unbounded wait if cancellation stops working.
            await asyncio.wait_for(asyncio.Event().wait(), timeout=4)
        return await exchange(*args)

    with RunningFakeHttpMcpServer() as srv, RunningFakeOAuthServer() as issuer, reset_mcp_state():
        issuer.config.resource_url = srv.url
        issuer.config.device_pending_polls = 0
        srv.faults.require_bearer = issuer.config.access_token
        srv.faults.resource_metadata_url = issuer.protected_resource_metadata_url
        asyncio.run(login_device('srv', srv.url, {}))
        config = {'srv': {'url': srv.url, 'trust': 'full', 'auth': 'oauth'}}
        assert register_mcp_servers(config)
        key, old = get_server_entry('srv')
        store = get_runtime_store()
        provider = coordinator.get_manager().get_or_build_provider('srv', srv.url, None)
        monkeypatch.setattr(refresh, '_exchange', stall_once)
        token_file = provider.context.storage._tokens_path()
        payload = json.loads(token_file.read_text(encoding='utf-8'))
        token_file.write_text(json.dumps({**payload, 'expires_at': 1.0, 'expires_in': 1}), encoding='utf-8')
        provider.context.token_expiry_time = 1.0
        srv.faults.require_bearer = issuer.config.refreshed_token
        pending = asyncio.run_coroutine_threadsafe(old.session.list_tools(), store.loop)
        try:
            assert started.wait(3)
            shutdown_mcp_servers(names=names, timeout=1.5)
            assert key not in store.servers
            assert register_mcp_servers(config)
            _, new = get_server_entry('srv')
            assert new is not old and new.session is not None
            assert asyncio.run_coroutine_threadsafe(new.session.list_tools(), store.loop).result(3).tools
        finally:
            pending.cancel()


def test_stopping_a_server_leaves_the_refresh_of_another_profiles_namesake(tmp_path, monkeypatch):
    monkeypatch.setattr(refresh, '_SHUTDOWN_GRACE_SECONDS', 0.05)

    async def run():
        files = [HermesTokenStorage('srv', hermes_home=tmp_path / profile) for profile in ('a', 'b')]
        tasks = [asyncio.create_task(asyncio.Event().wait()) for _ in files]
        for task, storage in zip(tasks, files):
            refresh.track_refresh(task, storage)
        await refresh.settle_refreshes(files[0]._tokens_path())
        assert [task.cancelled() for task in tasks] == [True, False]
        tasks[1].cancel()

    asyncio.run(run())


def test_closing_a_temporary_connection_leaves_its_refresh_waiting_for_the_answer(tmp_path, monkeypatch):
    monkeypatch.setattr(refresh, '_SHUTDOWN_GRACE_SECONDS', 0.05)
    with reset_mcp_state():
        with borrowed_mcp_loop():
            loop = get_runtime_store().loop

            async def start():
                task = asyncio.create_task(asyncio.Event().wait())
                storage = HermesTokenStorage('srv', hermes_home=tmp_path)
                refresh.track_refresh(task, storage)
                server = MCPServerTask('srv')
                server._oauth_token_file = storage._tokens_path()
                await server.shutdown()
                return task

            task = asyncio.run_coroutine_threadsafe(start(), loop).result(3)
        assert loop.is_running() and not task.done()
        loop.call_soon_threadsafe(task.cancel)
