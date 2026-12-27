"""Bounded reader-park watchdog for wedged WS dispatch lanes (#165300).

When a serial-lane handler (or a saturated concurrent-read / held-profile lane) wedges
indefinitely, ``pending`` fills and ``handle_ws``'s reader parks forever while the kernel keeps
accepting unread client bytes. The watchdog bounds that park by ``_WS_READER_PARK_DEADLINE_S``:
it logs a WARNING naming the peer, elapsed time, queue depth, and stuck head method/id, closes the
socket with 1011 so the client reconnects, and cancels the wedged lane so teardown finishes.
"""

from __future__ import annotations

import asyncio
import json
import logging
from types import SimpleNamespace

import pytest

from tests.waiting import async_wait_until
from tui_gateway import server
from tui_gateway import ws as ws_mod


class Socket:
    def __init__(self, peer_host: str = "127.0.0.1", peer_port: int = 50218) -> None:
        self.client = SimpleNamespace(host=peer_host, port=peer_port)
        self.inbound: asyncio.Queue = asyncio.Queue()
        self.sent: list[dict] = []
        self.close_codes: list[int] = []

    async def accept(self) -> None:
        pass

    async def send_text(self, line: str) -> None:
        self.sent.append(json.loads(line))

    async def receive_text(self) -> str:
        item = await self.inbound.get()
        if item is None:
            raise ws_mod._WebSocketDisconnect()
        return json.dumps(item)

    async def close(self, code: int = 1000) -> None:
        self.close_codes.append(code)


@pytest.fixture
def rig(monkeypatch):
    gates: dict[str, asyncio.Event] = {}
    started: dict[str, asyncio.Event] = {}
    log: list[str] = []

    async def dispatch(authority, req, method, transport):
        req_id = req["id"]
        log.append(f"start:{req_id}")
        ev = started.get(method)
        if ev is not None:
            ev.set()
        try:
            gate = gates.get(method)
            if gate is not None:
                await gate.wait()
        except asyncio.CancelledError:
            log.append(f"cancelled:{req_id}")
            raise
        log.append(f"done:{req_id}")
        return {"jsonrpc": "2.0", "id": req_id, "result": {}}

    monkeypatch.setattr(ws_mod, "_dispatch_request", dispatch)
    monkeypatch.setattr(ws_mod, "_start_backend_liveness", lambda: None)
    monkeypatch.setattr(server, "_ensure_skin_watcher", lambda: None)
    monkeypatch.setattr(server, "_ensure_lease_watcher", lambda: None)
    monkeypatch.setattr(server, "_WS_ORPHAN_REAP_GRACE_S", 0)
    monkeypatch.setattr(
        server,
        "_close_sessions_for_transport",
        lambda transport, end_reason: (log.append("teardown"), (0, 0))[1],
    )
    return Socket(), gates, started, log


def rpc(req_id: str | int, method: str, **params) -> dict:
    return {"jsonrpc": "2.0", "id": req_id, "method": method, "params": params}


@pytest.mark.asyncio
async def test_wedged_serial_handler_triggers_reader_park_watchdog(rig, monkeypatch, caplog):
    """A hung serial handler that fills ``pending`` must trip the watchdog, log the stuck head,
    close the socket with 1011, and let ``handle_ws`` exit cleanly."""
    sock, gates, started, log = rig
    monkeypatch.setattr(ws_mod, "_WS_DISPATCH_QUEUE_MAX", 4)
    monkeypatch.setattr(ws_mod, "_WS_READER_PARK_DEADLINE_S", 0.1, raising=False)

    gates["session.resume"] = release = asyncio.Event()
    started["session.resume"] = resume_started = asyncio.Event()

    caplog.set_level(logging.INFO, logger=ws_mod.__name__)
    task = asyncio.create_task(ws_mod.handle_ws(sock))
    try:
        sock.inbound.put_nowait(rpc("stuck-42", "session.resume"))
        await asyncio.wait_for(resume_started.wait(), timeout=2.0)

        # Fill the serial queue past capacity so the reader parks on pending.put().
        for idx in range(ws_mod._WS_DISPATCH_QUEUE_MAX + 2):
            sock.inbound.put_nowait(rpc(f"poll-{idx}", "session.info"))

        try:
            await asyncio.wait_for(task, timeout=2.0)
        except TimeoutError:
            pytest.fail("handle_ws stayed wedged instead of triggering the reader-park watchdog")

        assert sock.close_codes == [1011], sock.close_codes
        assert "cancelled:stuck-42" in log, log
        assert "teardown" in log, log

        warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
        assert any(
            "127.0.0.1:50218" in msg
            and "session.resume" in msg
            and "stuck-42" in msg
            and "queue_depth=" in msg
            for msg in warnings
        ), warnings
        infos = [r.getMessage() for r in caplog.records if r.levelno == logging.INFO]
        assert any("reason=dispatch_lane_stalled" in msg for msg in infos), infos
    finally:
        release.set()
        if not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)


@pytest.mark.asyncio
async def test_wedged_concurrent_reads_trigger_reader_park_watchdog(rig, monkeypatch, caplog):
    """When concurrent reads hang and exhaust ``read_admission``, the watchdog closes with 1011
    and cancels the hung read tasks so ``handle_ws`` teardown completes."""
    sock, gates, started, log = rig
    monkeypatch.setattr(ws_mod, "_WS_CONCURRENT_READ_LIMIT", 1)
    monkeypatch.setattr(ws_mod, "_WS_WAITING_READ_LIMIT", 1)
    monkeypatch.setattr(ws_mod, "_WS_READER_PARK_DEADLINE_S", 0.1, raising=False)

    gates["session.transcript"] = release = asyncio.Event()
    started["session.transcript"] = read_started = asyncio.Event()

    caplog.set_level(logging.WARNING, logger=ws_mod.__name__)
    task = asyncio.create_task(ws_mod.handle_ws(sock))
    try:
        sock.inbound.put_nowait(rpc("read-0", "session.transcript"))
        await asyncio.wait_for(read_started.wait(), timeout=2.0)

        # Exceed running + waiting admission (1 + 1) so the reader parks on read_admission.acquire().
        for idx in range(1, 5):
            sock.inbound.put_nowait(rpc(f"read-{idx}", "session.transcript"))

        try:
            await asyncio.wait_for(task, timeout=2.0)
        except TimeoutError:
            pytest.fail("handle_ws stayed wedged on read_admission instead of triggering watchdog")

        assert sock.close_codes == [1011], sock.close_codes
        assert "teardown" in log, log
        warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
        assert any("read_admission.acquire" in msg and "127.0.0.1:50218" in msg for msg in warnings), warnings
    finally:
        release.set()
        if not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)


@pytest.mark.asyncio
async def test_wedged_held_profile_start_triggers_watchdog(rig, monkeypatch, caplog):
    """When held frames for a starting profile exhaust ``held_room``, the watchdog closes with
    1011 and cancels the held lane so ``handle_ws`` teardown completes."""
    sock, _gates, _started, log = rig
    monkeypatch.setattr(ws_mod, "_WS_DISPATCH_QUEUE_MAX", 2)
    monkeypatch.setattr(ws_mod, "_WS_READER_PARK_DEADLINE_S", 0.1, raising=False)

    profile_started = asyncio.Event()  # never set -> profile start stays wedged

    class _FakeAuthority:
        actor = SimpleNamespace(profile_id="default")

        def awaits_profile_start(self, req, held):
            return ("profile-stuck", profile_started)

        async def close(self):
            log.append("authority_closed")

    monkeypatch.setattr(ws_mod, "_authority_connection", lambda *a, **k: _FakeAuthority())
    monkeypatch.setattr(server, "_skin_home_for", lambda _pid: None)

    caplog.set_level(logging.WARNING, logger=ws_mod.__name__)
    task = asyncio.create_task(ws_mod.handle_ws(sock))
    try:
        # Exceed held_room capacity (_WS_DISPATCH_QUEUE_MAX == 2) so _hold_for_profile_start parks.
        for idx in range(ws_mod._WS_DISPATCH_QUEUE_MAX + 1):
            sock.inbound.put_nowait(rpc(f"held-{idx}", "session.info"))

        try:
            await asyncio.wait_for(task, timeout=2.0)
        except TimeoutError:
            pytest.fail("handle_ws stayed wedged on held_room instead of triggering watchdog")

        assert sock.close_codes == [1011], sock.close_codes
        assert "authority_closed" in log, log
        assert "teardown" in log, log
        warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
        assert any("held_room.acquire" in msg and "127.0.0.1:50218" in msg for msg in warnings), warnings
    finally:
        profile_started.set()
        if not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)


@pytest.mark.asyncio
async def test_normal_traffic_never_triggers_reader_park_watchdog(rig, monkeypatch, caplog):
    """Healthy bursts larger than ``_WS_DISPATCH_QUEUE_MAX`` drain normally with no 1011 close."""
    sock, _gates, _started, log = rig
    monkeypatch.setattr(ws_mod, "_WS_DISPATCH_QUEUE_MAX", 4)
    monkeypatch.setattr(ws_mod, "_WS_READER_PARK_DEADLINE_S", 2.0, raising=False)

    caplog.set_level(logging.WARNING, logger=ws_mod.__name__)
    task = asyncio.create_task(ws_mod.handle_ws(sock))
    count = 20
    for idx in range(count):
        sock.inbound.put_nowait(rpc(idx, "session.info"))
    sock.inbound.put_nowait(None)

    await asyncio.wait_for(task, timeout=5.0)

    replies = [frame for frame in sock.sent if "id" in frame]
    assert len(replies) == count
    assert 1011 not in sock.close_codes
    assert "teardown" in log
    assert not [r for r in caplog.records if r.levelno == logging.WARNING and "stalled" in r.getMessage()]


@pytest.mark.asyncio
async def test_overflowed_control_verbs_stay_ordered_and_trigger_watchdog_when_wedged(rig, monkeypatch, caplog):
    """Control verbs past ``_WS_CONTROL_QUEUE_MAX`` do not jump ahead onto the serial lane."""
    sock, gates, started, log = rig
    monkeypatch.setattr(ws_mod, "_WS_CONTROL_QUEUE_MAX", 2)
    monkeypatch.setattr(ws_mod, "_WS_READER_PARK_DEADLINE_S", 0.1, raising=False)

    gates["session.interrupt"] = release = asyncio.Event()
    started["session.interrupt"] = interrupt_started = asyncio.Event()
    caplog.set_level(logging.WARNING, logger=ws_mod.__name__)
    task = asyncio.create_task(ws_mod.handle_ws(sock))
    try:
        sock.inbound.put_nowait(rpc("int-0", "session.interrupt"))
        await asyncio.wait_for(interrupt_started.wait(), timeout=2.0)
        # Fill the 2-slot control queue plus one more verb that parks on control_pending.put.
        for idx in range(3):
            sock.inbound.put_nowait(rpc(f"steer-{idx}", "session.steer"))

        await asyncio.wait_for(task, timeout=2.0)

        # steer-2 must NOT have jumped ahead onto the serial lane while int-0 held the control lane.
        assert log == ["start:int-0", "cancelled:int-0", "teardown"], log
        assert sock.close_codes == [1011], sock.close_codes
        warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
        assert any(
            "control_pending.put" in msg and "head_method=session.interrupt" in msg and "head_id=int-0" in msg
            for msg in warnings
        ), warnings
    finally:
        release.set()
        if not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)


@pytest.mark.asyncio
@pytest.mark.parametrize("other_lane", ["session.interrupt", "session.transcript"])
async def test_reply_failing_during_stalled_close_keeps_the_stall_teardown(rig, monkeypatch, caplog, other_lane):
    """A control or concurrent-read reply that fails while the watchdog awaits the socket close must
    not erase the stall: teardown still cancels the stuck serial handler instead of waiting on it."""
    sock, gates, started, log = rig
    monkeypatch.setattr(ws_mod, "_WS_DISPATCH_QUEUE_MAX", 2)
    monkeypatch.setattr(ws_mod, "_WS_READER_PARK_DEADLINE_S", 0.1, raising=False)

    gates["session.resume"] = release_serial = asyncio.Event()
    started["session.resume"] = serial_started = asyncio.Event()
    gates[other_lane] = release_other = asyncio.Event()
    started[other_lane] = other_started = asyncio.Event()
    other_done = asyncio.Event()

    async def yielding_close(code: int = 1000) -> None:
        sock.close_codes.append(code)
        if code == 1011:
            # The other lane's handler finishes mid-close; its reply then fails on the closed transport.
            release_other.set()
            await other_done.wait()

    sock.close = yielding_close
    original_dispatch = ws_mod._dispatch_request

    async def dispatch(authority, req, method, transport):
        try:
            return await original_dispatch(authority, req, method, transport)
        finally:
            if method == other_lane:
                other_done.set()

    monkeypatch.setattr(ws_mod, "_dispatch_request", dispatch)
    caplog.set_level(logging.INFO, logger=ws_mod.__name__)
    task = asyncio.create_task(ws_mod.handle_ws(sock))
    try:
        # The other lane's handler starts first: a concurrent read is spawned by the serial dispatcher.
        sock.inbound.put_nowait(rpc("other-1", other_lane))
        await asyncio.wait_for(other_started.wait(), timeout=2.0)
        sock.inbound.put_nowait(rpc("stuck-1", "session.resume"))
        await asyncio.wait_for(serial_started.wait(), timeout=2.0)
        for idx in range(ws_mod._WS_DISPATCH_QUEUE_MAX + 2):
            sock.inbound.put_nowait(rpc(f"poll-{idx}", "session.info"))

        try:
            await asyncio.wait_for(task, timeout=2.0)
        except TimeoutError:
            pytest.fail("a reply failing during the stalled close erased the stall; teardown hung on the serial handler")

        assert "done:other-1" in log, log
        assert "cancelled:stuck-1" in log, log
        assert "teardown" in log, log
        assert sock.close_codes == [1011], sock.close_codes
        infos = [r.getMessage() for r in caplog.records if r.levelno == logging.INFO]
        assert any("reason=dispatch_lane_stalled" in msg for msg in infos), infos
    finally:
        release_serial.set()
        release_other.set()
        if not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)


def _frame(req_id: str, method: str, session_id: str, **params) -> dict:
    return rpc(req_id, method, session_id=session_id, **params)


async def _answered(sock: Socket, *req_ids: str) -> None:
    await async_wait_until(lambda: set(req_ids) <= {frame.get("id") for frame in sock.sent}, timeout=10,
                           what=f"replies to {req_ids}")


@pytest.mark.asyncio
async def test_a_running_compress_holds_only_its_own_chat(rig):
    """#175807: a manual compress waits minutes for its summary. More reads than the admission bound
    behind it, a heartbeat and another chat's send are all answered meanwhile."""
    sock, gates, started, log = rig
    gates["session.mutate"] = release = asyncio.Event()
    started["session.mutate"] = summary_started = asyncio.Event()
    task = asyncio.create_task(ws_mod.handle_ws(sock))
    try:
        sock.inbound.put_nowait(_frame("compress", "session.mutate", "A", operation="compress"))
        await asyncio.wait_for(summary_started.wait(), timeout=10)
        reads = [f"read-{n}" for n in range(2 * (ws_mod._WS_CONCURRENT_READ_LIMIT + ws_mod._WS_WAITING_READ_LIMIT))]
        for n, read in enumerate(reads):
            sock.inbound.put_nowait(_frame(read, "session.transcript", "AB"[n % 2]))
        sock.inbound.put_nowait(_frame("send-B", "prompt.submit", "B"))
        sock.inbound.put_nowait(rpc("beat", "gateway.ping"))
        await _answered(sock, *reads, "send-B", "beat")
        assert "done:compress" not in log
        release.set()
        await _answered(sock, "compress")
    finally:
        release.set()
        sock.inbound.put_nowait(None)
        await asyncio.wait_for(task, 10)


@pytest.mark.asyncio
async def test_member_compress_does_not_block_the_shared_socket(rig):
    """A room member has no client-visible session id. Other chats and the heartbeat
    must still get replies, and the room owner must see competing writes while busy."""
    sock, gates, started, log = rig
    method = "groups.member.compress"
    gates[method] = release = asyncio.Event()
    started[method] = summary_started = asyncio.Event()
    task = asyncio.create_task(ws_mod.handle_ws(sock))
    try:
        sock.inbound.put_nowait(rpc("compress", method, room_id="crew", member_id="ops",
                                    member_profile="ops", version="v1"))
        await asyncio.wait_for(summary_started.wait(), timeout=10)
        sock.inbound.put_nowait(_frame("private", "prompt.submit", "ops"))
        sock.inbound.put_nowait(rpc("stop", "groups.stop", room_id="other"))
        sock.inbound.put_nowait(rpc("disband", "groups.disband", room_id="crew"))
        sock.inbound.put_nowait(rpc("beat", "gateway.ping"))
        await _answered(sock, "private", "stop", "disband", "beat")
        assert "done:compress" not in log
        release.set()
        await _answered(sock, "compress")
    finally:
        release.set()
        sock.inbound.put_nowait(None)
        await asyncio.wait_for(task, 10)


@pytest.mark.asyncio
async def test_frames_of_the_compressing_chat_keep_their_order(rig):
    """Changes to that chat wait for the summary and run in the order they were sent. Reopening it
    overtakes the running summary, never a change that is already queued."""
    sock, gates, started, log = rig
    gates["session.mutate"] = release = asyncio.Event()
    started["session.mutate"] = summary_started = asyncio.Event()
    task = asyncio.create_task(ws_mod.handle_ws(sock))
    try:
        sock.inbound.put_nowait(_frame("compress", "session.mutate", "A", operation="compress"))
        await asyncio.wait_for(summary_started.wait(), timeout=10)
        sock.inbound.put_nowait(_frame("reopen-A", "session.resume", "A"))
        await _answered(sock, "reopen-A")
        sock.inbound.put_nowait(_frame("send-A", "prompt.submit", "A"))
        sock.inbound.put_nowait(_frame("rename-A", "session.mutate", "A", operation="rename"))
        sock.inbound.put_nowait(_frame("resume-A", "session.resume", "A"))
        sock.inbound.put_nowait(_frame("send-B", "prompt.submit", "B"))
        await _answered(sock, "send-B")
        assert not {"start:send-A", "start:rename-A", "start:resume-A"} & set(log), log
        release.set()
        await _answered(sock, "resume-A")
        order = [frame["id"] for frame in sock.sent if str(frame.get("id")).endswith("-A") or frame.get("id") == "compress"]
        assert order == ["reopen-A", "compress", "send-A", "rename-A", "resume-A"]
    finally:
        release.set()
        sock.inbound.put_nowait(None)
        await asyncio.wait_for(task, 10)
