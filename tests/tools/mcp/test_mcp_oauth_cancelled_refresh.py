"""A caller leaving after rotation must not discard a still-deliverable refresh (#162048)."""

import asyncio

import anyio
import pytest

from tests.tools.mcp.fixtures import RunningFakeOAuthServer, reset_mcp_state
from tests.tools.mcp.test_mcp_oauth_refresh_outage import _SignedIn
from tools.mcp.auth import coordinator, suppress_interactive_oauth
from tools.mcp.connection import sdk_httpx
from tools.mcp.transport import _build_mcp_http_client


def _client(signed_in):
    httpx = sdk_httpx()
    return _build_mcp_http_client(httpx, signed_in.url, headers=None, timeout=httpx.Timeout(5),
                                  ssl_verify=True, client_cert=None, oauth_auth=signed_in.provider)


@pytest.mark.parametrize('leave', ['cancel', 'scope', 'concurrent', 'timeout'])
def test_refresh_in_flight(hermes_home, monkeypatch, leave):
    async def run():
        rotated, deliver = asyncio.Event(), asyncio.Event()

        async def pause_response(response):
            if response.request.url.path == '/token':
                # The server has rotated, but the SDK has not yet read the body.
                rotated.set()
                await deliver.wait()

        async with _client(signed_in) as client:
            client.event_hooks['response'].append(pause_response)
            scope = anyio.CancelScope()

            async def request():
                with scope:
                    await client.get(signed_in.url)
                    assert leave == 'concurrent', 'cancelled request unexpectedly completed'

            caller = asyncio.create_task(request())
            await asyncio.wait_for(rotated.wait(), 3)
            if leave == 'concurrent':
                peer = asyncio.create_task(client.get(signed_in.url))
                await asyncio.sleep(0)
                deliver.set()
                await asyncio.gather(caller, peer)
            else:
                loop = asyncio.get_running_loop()
                if leave != 'timeout':
                    loop.call_later(0.02, deliver.set)
                if leave == 'scope':
                    scope.cancel()
                    await caller
                    assert scope.cancelled_caught
                else:
                    caller.cancel()
                    loop.call_soon(caller.cancel)
                    with pytest.raises(asyncio.CancelledError):
                        await caller
                assert not any(r['path'] == '/mcp' for r in srv.config.requests)
            assert signed_in.provider._hermes_fence is None
            async with signed_in.provider.context.lock:
                pass
        if leave == 'timeout':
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
        if leave == 'timeout':
            monkeypatch.setattr(coordinator, '_OAUTH_REQUEST_TIMEOUT_SECONDS', 0.5)
        asyncio.run(asyncio.wait_for(run(), 6))
