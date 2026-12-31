"""An ACP editor survives a gateway restart: real websockets, the real GatewayClient, two owners."""
import asyncio
from contextlib import asynccontextmanager
import json
from unittest.mock import AsyncMock

import acp
import pytest
from websockets.asyncio.client import connect
from websockets.asyncio.server import serve

import acp_adapter.gateway_server as server
from acp_adapter.gateway_server import GatewayACPAgent
from hermes_cli.gateway_client import GatewayClient


class Owner:
    """One gateway instance: answers the canonical RPCs ACP uses and records them."""

    def __init__(self, profile_id, epoch, *, die_on_submit=None, retire_on_submit=False, retire_on=()):
        self.profile_id, self.epoch, self.die_on_submit = profile_id, epoch, die_on_submit
        self.retire_on_submit, self.retire_on = retire_on_submit, retire_on
        self.calls, self.configs = [], []
        self.server = None

    async def handler(self, ws):
        async for raw in ws:
            frame = json.loads(raw)
            method, params = frame["method"], frame["params"]
            self.calls.append(method)
            if method == "config.set":
                self.configs.append(params)
            if method == "prompt.submit" and self.die_on_submit == "before_ack":
                await ws.close()  # the owner dies with the submit in flight
                return
            if method in self.retire_on or (method == "prompt.submit" and self.retire_on_submit):
                # Authority retired in place: refused before admission, socket stays open.
                await ws.send(json.dumps({"jsonrpc": "2.0", "id": frame["id"], "error": {
                    "code": 4001, "message": "runtime_retired", "data": {"reason": "runtime_retired"}}}))
                continue
            result = {"profile_id": self.profile_id} if method == "runtime.describe" else {}
            if method == "session.resume":
                result = {"session_id": params["session_id"], "messages": [], "pending": [], "prompts": [],
                          "replay_epoch": self.epoch, "last_sequence": 0}
            if method == "prompt.submit":
                result = {"admission_id": f"{self.epoch}-{params['input_id']}"}
            await ws.send(json.dumps({"jsonrpc": "2.0", "id": frame["id"], "result": result}))
            if method == "prompt.submit" and self.die_on_submit == "after_ack":
                await ws.close()
                return
            if method == "prompt.submit":
                await ws.send(json.dumps({"jsonrpc": "2.0", "method": "event", "params": {
                    "session_id": params["session_id"], "type": "message.complete", "replay_epoch": self.epoch,
                    "seq": 1, "admission_id": result["admission_id"],
                    "payload": {"outcome": "completed", "text": "AFTER-RESTART"}}}))

    @property
    def url(self):
        return f"ws://127.0.0.1:{self.server.sockets[0].getsockname()[1]}"


@pytest.mark.asyncio
@pytest.mark.parametrize("die", ["before_ack", "after_ack"])
async def test_editor_reconnects_to_a_restarted_gateway_without_resending(monkeypatch, die):
    agent = GatewayACPAgent()
    agent._conn = AsyncMock()
    home = str(agent._home)
    owners = [Owner(home, "first", die_on_submit=die), Owner(home, "second")]
    for owner in owners:
        owner.server = await serve(owner.handler, "127.0.0.1", 0)
    order = iter(owners)

    @asynccontextmanager
    async def connect_gateway():
        async with connect(next(order).url) as ws:
            async with GatewayClient(ws) as client:
                yield client

    monkeypatch.setattr(server, "connect_gateway", connect_gateway)
    try:
        await agent.load_session(cwd="/", session_id="s")
        # The in-flight turn's outcome is unknown: reported, never silently resubmitted.
        with pytest.raises(Exception, match="outcome is unknown"):
            await asyncio.wait_for(agent.prompt([acp.text_block("in flight")], "s"), 5)
        response = await asyncio.wait_for(agent.prompt([acp.text_block("after restart")], "s"), 5)
        assert response.stop_reason == "end_turn"
        assert agent._failure is None
        # The replacement was re-verified and re-subscribed before the new submit, and asked again
        # for the session's live reasoning: a restarted owner's live session starts without that
        # flag (ACP-4). The lost input was submitted to the first owner only.
        assert owners[1].calls == ["runtime.describe", "session.resume", "config.set", "prompt.submit"]
        assert owners[1].configs == [{"session_id": "s", "key": "show_reasoning", "value": "1"}]
        assert owners[0].calls.count("prompt.submit") == 1
        assert agent._snapshots["s"]["replay_epoch"] == "second"
        texts = [call.kwargs["update"].content.text for call in agent._conn.session_update.await_args_list
                 if call.kwargs["update"].session_update == "agent_message_chunk"]
        assert texts.count("AFTER-RESTART") == 1
    finally:
        await agent.aclose()
        for owner in owners:
            owner.server.close()


@pytest.mark.asyncio
async def test_prompt_reattaches_when_the_owner_retires_the_connection_in_place(monkeypatch):
    """A profile reconcile retires the authority inside a living gateway: the socket stays
    open, prompt.submit is refused ``runtime_retired`` before admission, and the prompt must
    re-attach to the successor and submit once instead of bricking the session."""
    agent = GatewayACPAgent()
    agent._conn = AsyncMock()
    home = str(agent._home)
    owners = [Owner(home, "first", retire_on_submit=True), Owner(home, "second")]
    for owner in owners:
        owner.server = await serve(owner.handler, "127.0.0.1", 0)
    order = iter(owners)

    @asynccontextmanager
    async def connect_gateway():
        async with connect(next(order).url) as ws:
            async with GatewayClient(ws) as client:
                yield client

    monkeypatch.setattr(server, "connect_gateway", connect_gateway)
    try:
        await agent.load_session(cwd="/", session_id="s")
        response = await asyncio.wait_for(agent.prompt([acp.text_block("after retire")], "s"), 5)
        assert response.stop_reason == "end_turn"
        # Refused once on the retired connection (never admitted there), admitted once on
        # the successor after a verified re-attach.
        assert owners[0].calls.count("prompt.submit") == 1
        assert owners[1].calls == ["runtime.describe", "session.resume", "config.set", "prompt.submit"]
        assert agent._snapshots["s"]["replay_epoch"] == "second"
        texts = [call.kwargs["update"].content.text for call in agent._conn.session_update.await_args_list
                 if call.kwargs["update"].session_update == "agent_message_chunk"]
        assert texts.count("AFTER-RESTART") == 1
    finally:
        await agent.aclose()
        for owner in owners:
            owner.server.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("verb", ["session.info", "session.resume"])
async def test_load_reattaches_when_the_owner_retired_the_connection(monkeypatch, verb):
    """The load path retries a verb refused ``runtime_retired`` on a successor: a retired
    authority refusing ``session.info``/``session.resume`` must re-attach, not brick the load."""
    agent = GatewayACPAgent()
    agent._conn = AsyncMock()
    home = str(agent._home)
    owners = [Owner(home, "first", retire_on=(verb,)), Owner(home, "second")]
    for owner in owners:
        owner.server = await serve(owner.handler, "127.0.0.1", 0)
    order = iter(owners)

    @asynccontextmanager
    async def connect_gateway():
        async with connect(next(order).url) as ws:
            async with GatewayClient(ws) as client:
                yield client

    monkeypatch.setattr(server, "connect_gateway", connect_gateway)
    try:
        await asyncio.wait_for(agent.load_session(cwd="/", session_id="s"), 5)
        assert agent._snapshots["s"]["replay_epoch"] == "second"
    finally:
        await agent.aclose()
        for owner in owners:
            owner.server.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("path", ["reconnect", "gap"])
async def test_a_recovered_snapshot_repaints_the_sessions_edit_mode(path):
    """ACP-7: a reconnect or replay gap adopts a fresh snapshot and skips the events before it, so the
    snapshot's own edit policy is what the editor is shown (owner Don't Ask is never left as Default)."""
    agent = GatewayACPAgent()
    agent._conn = AsyncMock()
    agent._snapshots["s"] = {"pending": [], "replay_epoch": "old", "last_sequence": 0}
    agent._modes["s"] = "default"
    snapshot = {"session_id": "s", "pending": [], "prompts": [], "replay_epoch": "new", "last_sequence": 99,
                "info": {"edit_approval_policy": "session"}}

    async def rpc(method, **kwargs):
        assert method in {"session.resume", "config.set"}, method
        return snapshot if method == "session.resume" else {}

    agent._gateway = type("Gateway", (), {"rpc": staticmethod(rpc)})()
    try:
        if path == "reconnect":
            await agent._reattach(agent._gateway)
        else:
            await agent._gap_guard("session.replay_gap", "s", None)
        modes = [call.kwargs["update"].current_mode_id for call in agent._conn.session_update.await_args_list
                 if call.kwargs["update"].session_update == "current_mode_update"]
        assert agent._modes["s"] == "dont_ask" and modes == ["dont_ask"]
    finally:
        for task in agent._background:
            task.cancel()
