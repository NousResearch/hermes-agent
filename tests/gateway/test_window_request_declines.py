"""Regression for #163519: a bystander cannot settle the showing window's request."""
from __future__ import annotations

import asyncio
import json

import pytest

from gateway import session_server_requests as requests
from tests.gateway.test_local_desktop_identity import _connect
from tests.gateway.test_session_presence import _Client, _attach, _session
from tests.waiting import async_wait_until
from tui_gateway import server_requests


@pytest.mark.asyncio
@pytest.mark.parametrize("unanimous", [False, True])
async def test_window_declines_wait_for_each_answering_viewer(tmp_path, monkeypatch, unanimous):
    conn = await _connect(tmp_path, monkeypatch)
    bystander, owner, legacy = _Client(conn), _Client(conn), _Client(conn)
    clients = [bystander, owner, legacy]
    task = None
    try:
        sid = await _session(bystander, "preview-chat")
        for client in clients:
            await _attach(client, sid)
        for client in (bystander, owner):
            await client.call("client.capabilities", server_requests=True)
        events = conn.authority.sessions[sid].event_stream
        task = asyncio.create_task(asyncio.to_thread(
            requests.ask_viewer, events, sid, "preview.act", {"action": "elements"},
            timeout=5, replay=False))
        await async_wait_until(
            lambda: any(f.get("method") == "preview.act" for f in bystander.transport.frames),
            timeout=5, what="preview request")
        rid = next(f["id"] for f in bystander.transport.frames if f.get("method") == "preview.act")
        decline = {"jsonrpc": "2.0", "id": rid, "error": {
            "code": server_requests.NOT_SHOWN_CODE, "message": "not shown here"}}
        await legacy.connection.dispatch(decline)
        assert requests.waiting(events, sid, "preview.act")
        for _ in range(2):
            await bystander.connection.dispatch(decline)
            assert requests.waiting(events, sid, "preview.act")
        if unanimous:
            await owner.connection.dispatch(decline)
            assert json.loads(await asyncio.wait_for(task, 10)) == {
                "success": False, "error": server_requests.NOT_SHOWN_MESSAGE}
        else:
            await owner.connection.dispatch({"jsonrpc": "2.0", "id": rid,
                                             "result": {"value": "visible page"}})
            assert await asyncio.wait_for(task, 10) == "visible page"
        assert not requests.waiting(events, sid, "preview.act")
    finally:
        if task is not None and not task.done():
            requests.withdraw(conn.authority.sessions[sid].event_stream, sid, "preview.act")
            await asyncio.wait_for(task, 10)
        for client in clients:
            server_requests.forget(client.transport)
            await client.connection.close()
        await conn.connection.close()
        conn.runner.session_store.close_all_db_handles()
