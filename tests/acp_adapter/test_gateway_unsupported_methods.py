"""The ACP agent ``hermes acp`` runs refuses SDK methods it doesn't implement instead of answering success."""

import acp
import pytest
from acp.agent.router import build_agent_router

from acp_adapter.gateway_server import GatewayACPAgent


@pytest.mark.asyncio
@pytest.mark.parametrize("method,params", [
    ("session/close", {"sessionId": "s"}), ("session/delete", {"sessionId": "s"}), ("logout", {}),
    ("session/archive", {"sessionId": "s"}), ("_unknown", {}),
])
async def test_unimplemented_requests_are_method_not_found(method, params):
    router = build_agent_router(GatewayACPAgent(), use_unstable_protocol=True)
    with pytest.raises(acp.RequestError) as exc:
        await router(method, params, False)
    assert exc.value.code == -32601 and exc.value.data == {"method": method}


@pytest.mark.asyncio
async def test_extension_notifications_are_ignored():
    router = build_agent_router(GatewayACPAgent(), use_unstable_protocol=True)
    assert await router("_unknown", {}, True) is None
