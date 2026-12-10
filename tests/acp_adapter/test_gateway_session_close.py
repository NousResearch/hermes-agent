"""ACP ``session/close``: an editor closing one thread lets go of it while the editor keeps running.

Real gateway daemon + real ``acp_adapter.entry`` stdio process. Without the method the closed thread
stayed subscribed until the whole editor quit: its row never ended, its editor MCP servers stayed
bound, a turn still running in it kept going, and every gateway reconnect re-attached it.
"""
import asyncio
import json
import shlex
import sqlite3
from contextlib import suppress

import pytest

from tests.acp_adapter.test_gateway_sessions import editor, viewer
from tests.waiting import async_wait_until


def _ended(home, session_id):
    with sqlite3.connect(f"file:{home / 'state.db'}?mode=ro", uri=True) as db:
        (ended_at, reason), = db.execute("SELECT ended_at, end_reason FROM sessions WHERE id = ?", (session_id,))
    return ended_at is not None, reason


async def _create(daemon, tmp_path, request_id):
    async with viewer(daemon) as ws:  # gone before the editor attaches: the editor is the last viewer
        return (await ws.rpc("session.create", source="acp", cwd=str(tmp_path), request_id=request_id))["session_id"]


async def _open(acp, tmp_path, sid):
    init = await acp.rpc("initialize", protocolVersion=1, clientCapabilities={})
    assert init["result"]["agentCapabilities"]["sessionCapabilities"].get("close") == {}, init
    assert "result" in await acp.rpc("session/load", cwd=str(tmp_path), sessionId=sid, mcpServers=[])


@pytest.mark.platforms("linux")
@pytest.mark.asyncio
async def test_close_ends_the_idle_thread_while_the_editor_keeps_running(daemon, tmp_path, model_peer):
    home = daemon[0]
    sid = await _create(daemon, tmp_path, "close-idle")
    async with editor(daemon, tmp_path) as acp:
        await _open(acp, tmp_path, sid)
        reply = await acp.rpc("session/prompt", sessionId=sid, prompt=[{"type": "text", "text": "WS_SHARED hi"}])
        assert reply["result"]["stopReason"] == "end_turn", reply
        assert _ended(home, sid) == (False, None)

        closed = await acp.rpc("session/close", sessionId=sid)
        assert closed.get("result") == {}, closed
        await async_wait_until(lambda: _ended(home, sid) == (True, "acp_disconnect"), timeout=10,
                               what="the closed thread's row to end while the editor runs")
        after = await acp.rpc("session/prompt", sessionId=sid, prompt=[{"type": "text", "text": "WS_SHARED again"}])
        assert "error" in after, after
        assert acp.process.returncode is None
        # The transcript survives the close: loading it again attaches as before.
        assert "result" in await acp.rpc("session/load", cwd=str(tmp_path), sessionId=sid, mcpServers=[])
        assert "WS_SHARED hi" in json.dumps(acp.frames)


@pytest.mark.platforms("linux")
@pytest.mark.asyncio
async def test_close_cancels_the_threads_running_turn(daemon, tmp_path, model_peer):
    from tests.gateway.fixtures.authority_controls_peer import ModelPeer as ApprovalPeer

    home = daemon[0]
    target = tmp_path / "owned-removal"
    target.mkdir()
    model_peer.command = "rm -r -- " + shlex.quote(str(target))
    model_peer.RequestHandlerClass = ApprovalPeer
    sid = await _create(daemon, tmp_path, "close-running")
    async with editor(daemon, tmp_path) as acp:
        await _open(acp, tmp_path, sid)
        prompt = asyncio.create_task(acp.rpc("session/prompt", sessionId=sid,
                                             prompt=[{"type": "text", "text": "Remove the owned fixture"}]))
        try:
            await async_wait_until(lambda: any(f.get("method") == "session/request_permission" for f in acp.frames),
                                   timeout=15, what="the turn to block on its approval")
            closed = await acp.rpc("session/close", sessionId=sid)
            assert closed.get("result") == {}, closed
            reply = await asyncio.wait_for(prompt, 20)
            assert reply.get("result", {}).get("stopReason") == "cancelled", reply
        finally:
            prompt.cancel()
            with suppress(asyncio.CancelledError):
                await prompt
        await async_wait_until(lambda: _ended(home, sid) == (True, "acp_disconnect"), timeout=20,
                               what="the cancelled thread's row to end once its FIFO drained")
        assert target.exists(), "closing the thread must not approve its pending command"
