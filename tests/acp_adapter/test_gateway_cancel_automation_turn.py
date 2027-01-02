"""Stop in the editor also stops a running turn the gateway started itself, and nobody else's."""
from unittest.mock import AsyncMock

import pytest

from acp_adapter.gateway_server import GatewayACPAgent


def row(admission_id, status="started", automation=True):
    return {"admission_id": admission_id, "status": status, "automation": automation}


@pytest.mark.asyncio
@pytest.mark.parametrize("verb", ["cancel", "close_session"])
@pytest.mark.parametrize(("pending", "cancelled"), [
    ([row("wake"), row("next-wake", "queued"), row("theirs", "queued", automation=False)], ["wake"]),
    ([row("theirs", automation=False), row("wake", "queued")], None),
    # One execution compiled from a background result and another viewer's prompt is that viewer's turn.
    ([row("wake"), row("theirs", automation=False)], None),
], ids=["gateway-started", "another-viewers", "joined-by-another-viewer"])
async def test_stop_reaches_only_a_turn_the_gateway_started(verb, pending, cancelled):
    agent = GatewayACPAgent()
    agent._snapshots["s"] = {"subscription_id": "sub"}
    agent._gateway = AsyncMock()
    # The running turn reaches the editor as the owner's own ``session.info`` event.
    await agent._project({"session_id": "s", "type": "session.info", "payload": {"pending": pending}})
    await getattr(agent, verb)("s")
    sent = [call.kwargs for call in agent._gateway.rpc.await_args_list if call.args == ("prompt.cancel",)]
    assert sent == ([{"session_id": "s", "admission_ids": cancelled}] if cancelled else [])
