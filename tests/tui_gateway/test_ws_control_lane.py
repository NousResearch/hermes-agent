"""A control verb must never wait behind a long handler on the same socket.

`handle_ws` dispatches the connection's frames one at a time in arrival order
(`_dispatch_loop`). The verbs a user reaches for *during* a running turn — `session.interrupt`,
`session.redirect`, `session.steer`, `prompt.cancel` — ride that same lane, so any slow frame
ahead of them (a `shell.exec` that runs a real command for tens of seconds, a cold
`session.resume`, a model-list refresh) parks Stop and mid-thinking corrections until the
client's 30 s request deadline expires. The desktop then reports "Prompt failed: request timed
out after 30s: session.redirect", its own force-close drops the queued frame, and the message the
user typed never reaches the agent.

Ordering does not require the parking: the authority fences these verbs on the session's
`execution_generation` under the event-stream lock (`gateway/session_busy_controls.py::correct`
-> `authority.check_approval_generation`), so a control verb that arrives late is refused as
stale rather than silently mis-ordered.
"""
import asyncio
import contextlib
import json

import pytest

from tui_gateway import server
from tui_gateway import ws as ws_mod


class Socket:
    def __init__(self):
        self.inbound = asyncio.Queue()
        self.sent = []
        self.fail_ids = set()

    async def accept(self):
        pass

    async def send_text(self, line):
        frame = json.loads(line)
        if frame.get("id") in self.fail_ids:
            raise RuntimeError("peer gone")
        self.sent.append(frame)

    async def receive_text(self):
        item = await self.inbound.get()
        if item is None:
            raise ws_mod._WebSocketDisconnect()
        return json.dumps(item)

    async def close(self):
        pass


@pytest.fixture
def rig(monkeypatch):
    gates, log = {}, []

    async def dispatch(authority, req, method, transport):
        log.append(f"start:{method}")
        gate = gates.get(method)
        if gate is not None:
            await gate.wait()
        log.append(f"done:{method}")
        return {"jsonrpc": "2.0", "id": req["id"], "result": {}}

    monkeypatch.setattr(ws_mod, "_dispatch_request", dispatch)
    monkeypatch.setattr(ws_mod, "_start_backend_liveness", lambda: None)
    monkeypatch.setattr(server, "_ensure_skin_watcher", lambda: None)
    monkeypatch.setattr(server, "_ensure_lease_watcher", lambda: None)
    monkeypatch.setattr(server, "_WS_ORPHAN_REAP_GRACE_S", 0)
    monkeypatch.setattr(server, "_close_sessions_for_transport", lambda *a, **k: (0, 0))
    return Socket(), gates, log


def rpc(req_id, method):
    return {"jsonrpc": "2.0", "id": req_id, "method": method, "params": {}}


async def settle(predicate, timeout=2.0):
    deadline = asyncio.get_running_loop().time() + timeout
    while not predicate():
        if asyncio.get_running_loop().time() > deadline:
            return False
        await asyncio.sleep(0.01)
    return True


@pytest.mark.asyncio
@pytest.mark.parametrize("method", ["session.interrupt", "session.redirect", "session.steer",
                                    "prompt.cancel"])
async def test_control_verb_runs_while_a_long_handler_holds_the_lane(rig, method):
    sock, gates, log = rig
    gates["shell.exec"] = release = asyncio.Event()
    task = asyncio.create_task(ws_mod.handle_ws(sock))
    try:
        sock.inbound.put_nowait(rpc(1, "shell.exec"))
        assert await settle(lambda: "start:shell.exec" in log), "the occupant never started"

        sock.inbound.put_nowait(rpc(2, method))
        assert await settle(lambda: f"start:{method}" in log, timeout=0.25), (
            f"{method} stayed parked behind a slow handler until its caller's deadline would "
            f"expire; dispatch log: {log}"
        )
    finally:
        release.set()
        sock.inbound.put_nowait(None)
        await asyncio.wait_for(task, timeout=5)


@pytest.mark.asyncio
async def test_control_verbs_keep_arrival_order_among_themselves(rig):
    """The control lane must not reorder two corrections: Stop then redirect arrives in the
    order the user sent them."""
    sock, gates, log = rig
    gates["shell.exec"] = release = asyncio.Event()
    task = asyncio.create_task(ws_mod.handle_ws(sock))
    try:
        sock.inbound.put_nowait(rpc(1, "shell.exec"))
        assert await settle(lambda: "start:shell.exec" in log)
        sock.inbound.put_nowait(rpc(2, "session.interrupt"))
        sock.inbound.put_nowait(rpc(3, "session.redirect"))
        assert await settle(lambda: "start:session.redirect" in log, timeout=0.5)
        order = [entry for entry in log if entry.startswith("start:session")]
        assert order == ["start:session.interrupt", "start:session.redirect"], order
    finally:
        release.set()
        sock.inbound.put_nowait(None)
        await asyncio.wait_for(task, timeout=5)


@pytest.mark.asyncio
async def test_control_reply_send_failure_ends_the_read_loop(rig):
    """A control verb whose reply cannot be written must still end the connection.

    The control lane sits outside the serial dispatcher, so unless it raises the same alarm a
    serial-lane or concurrent-read send failure raises, the read loop waits in ``receive_text()``
    with a dead lane behind it and every later control verb queues into a queue nothing drains —
    the user's Stop would hang instead of failing."""
    sock, _gates, log = rig
    sock.fail_ids = {2}
    task = asyncio.create_task(ws_mod.handle_ws(sock))
    try:
        sock.inbound.put_nowait(rpc(2, "session.interrupt"))
        done, _pending = await asyncio.wait({task}, timeout=2.0)
        assert task in done, (
            "read loop still parked after a failed control reply (control lane swallowed "
            f"_SendFailed); dispatch log: {log!r}"
        )
    finally:
        sock.inbound.put_nowait(None)
        with contextlib.suppress(Exception):
            await asyncio.wait_for(task, timeout=5)


@pytest.mark.asyncio
async def test_mutations_still_serialise_behind_the_lane_owner(rig):
    """The exception is not a licence to reorder a session's writes: `prompt.submit` and
    `session.mutate` keep arrival order against each other on the control-free lane."""
    sock, gates, log = rig
    gates["slash.exec"] = release = asyncio.Event()
    task = asyncio.create_task(ws_mod.handle_ws(sock))
    try:
        sock.inbound.put_nowait(rpc(1, "slash.exec"))
        assert await settle(lambda: "start:slash.exec" in log)
        sock.inbound.put_nowait(rpc(2, "prompt.submit"))
        await asyncio.sleep(0.2)
        assert "start:prompt.submit" not in log, (
            "prompt.submit jumped the lane while a handler was in flight: session writes must "
            "stay ordered"
        )
    finally:
        release.set()
        sock.inbound.put_nowait(None)
        await asyncio.wait_for(task, timeout=5)
