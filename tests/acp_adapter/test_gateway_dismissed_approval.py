"""An approval card the editor answers ``cancelled``: a dismissal is a no, the editor's Stop is not."""
import asyncio
from types import SimpleNamespace

import pytest
from acp.schema import DeniedOutcome

from acp_adapter.gateway_server import GatewayACPAgent

APPROVAL = {"kind": "approval", "prompt_id": "p-1", "execution_generation": 3, "command": "rm -r x",
            "description": "remove", "choices": ["once", "deny"]}


@pytest.mark.asyncio
@pytest.mark.parametrize("running, stop, sent", [
    ("ours", None, ["approval.respond"]),
    ("ours", "after", ["prompt.cancel"]),
    ("ours", "before", ["prompt.cancel"]),
    ("theirs", None, []),  # our own prompt is queued behind another window's turn
], ids=["dismissed", "card-then-stop", "stop-then-card", "another-windows-turn"])
async def test_a_cancelled_card_denies_only_when_it_was_dismissed(running, stop, sent):
    calls, shown, answer = [], asyncio.Event(), asyncio.Event()

    async def rpc(method, **params):
        calls.append((method, params.get("choice")))
        return {"status": "terminal", "outcome": "cancelled"}

    async def request_permission(**_):
        shown.set()
        await answer.wait()
        return SimpleNamespace(outcome=DeniedOutcome(outcome="cancelled"))

    async def session_update(**_):
        pass

    agent = GatewayACPAgent()
    agent._gateway = SimpleNamespace(rpc=rpc)
    agent._conn = SimpleNamespace(request_permission=request_permission, session_update=session_update)
    agent._snapshots["s"] = {"pending": [{"admission_id": running, "status": "started"},
                                         {"admission_id": "ours", "status": "queued"}][:1 + (running != "ours")]}
    agent._inflight[("s", "ours")] = None
    agent._permission("s", APPROVAL)
    (card,) = agent._permissions.values()
    await shown.wait()
    if stop == "before":
        await agent.cancel("s")
    answer.set()
    if stop == "after":
        await asyncio.sleep(0)
        await agent.cancel("s")
    await asyncio.wait_for(card, 10)
    assert calls == [(method, "deny" if method == "approval.respond" else None) for method in sent]
