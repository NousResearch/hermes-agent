"""The ACP agent ``hermes acp`` runs refuses SDK methods it doesn't implement instead of answering success."""

import acp
import pytest
from acp.agent.router import build_agent_router

from acp_adapter.gateway_server import GatewayACPAgent


@pytest.mark.asyncio
@pytest.mark.parametrize("method,params", [
    ("session/delete", {"sessionId": "s"}), ("logout", {}),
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


@pytest.mark.asyncio
async def test_invalid_selector_values_are_protocol_errors():
    agent = GatewayACPAgent()
    agent._snapshots["s"] = {}
    router = build_agent_router(agent, use_unstable_protocol=True)
    for key, value in (("edit_approval_policy", "obsolete"), ("reasoning_effort", True), ("service_tier", "bad")):
        with pytest.raises(acp.RequestError) as exc:
            params = {"sessionId": "s", "configId": key, "value": value}
            if isinstance(value, bool):
                params["type"] = "boolean"
            await router("session/set_config_option", params, False)
        assert exc.value.code == -32602
