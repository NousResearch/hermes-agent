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


def rpc(req_id: str | int, method: str) -> dict:
    return {"jsonrpc": "2.0", "id": req_id, "method": method, "params": {}}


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

        # Exceed running + waiting admission (1 + 1) so the dispatcher parks on read_admission.acquire().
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


@pytest.mark.asyncio
async def test_the_stall_warning_names_the_change_that_hangs_and_its_chat(rig, monkeypatch, caplog):
    """``head_method=session.mutate`` alone does not say which of a dozen operations hung (#177204)."""
    sock, gates, started, _log = rig
    monkeypatch.setattr(ws_mod, "_WS_DISPATCH_QUEUE_MAX", 2)
    monkeypatch.setattr(ws_mod, "_WS_READER_PARK_DEADLINE_S", 0.1)
    gates["session.mutate"] = asyncio.Event()
    started["session.mutate"] = hangs = asyncio.Event()
    caplog.set_level(logging.WARNING, logger=ws_mod.__name__)
    task = asyncio.create_task(ws_mod.handle_ws(sock))
    sock.inbound.put_nowait(_frame("stuck", "session.mutate", "chat-A", operation="branch"))
    await asyncio.wait_for(hangs.wait(), timeout=10)
    for idx in range(6):
        sock.inbound.put_nowait(rpc(f"poll-{idx}", "session.info"))
    await asyncio.wait_for(task, timeout=10)
    assert any("head_method=session.mutate operation=branch session_id=chat-A head_id=stuck" in r.getMessage()
               for r in caplog.records), caplog.text


def _frame(req_id: str, method: str, session_id: str, **params) -> dict:
    return {"jsonrpc": "2.0", "id": req_id, "method": method, "params": {"session_id": session_id, **params}}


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


@pytest.mark.asyncio
async def test_reopen_and_heartbeat_survive_compress_with_a_read_burst(rig):
    """A manual compress holds its chat's writes, not the transport: reopening the chat overtakes
    the running summary while a desktop read burst beyond admission and heartbeats are answered."""
    sock, gates, started, log = rig
    gates["session.mutate"] = release = asyncio.Event()
    started["session.mutate"] = summary_started = asyncio.Event()
    task = asyncio.create_task(ws_mod.handle_ws(sock))
    try:
        sock.inbound.put_nowait(_frame("compress", "session.mutate", "A", operation="compress"))
        await asyncio.wait_for(summary_started.wait(), timeout=10)
        sock.inbound.put_nowait(_frame("reopen-A", "session.resume", "A"))
        reads = [f"read-{n}" for n in range(2 * (ws_mod._WS_CONCURRENT_READ_LIMIT + ws_mod._WS_WAITING_READ_LIMIT))]
        for n, read in enumerate(reads):
            sock.inbound.put_nowait(_frame(read, "session.transcript", "AB"[n % 2]))
        sock.inbound.put_nowait(rpc("beat", "gateway.ping"))
        await _answered(sock, "reopen-A", *reads, "beat")
        assert "done:compress" not in log
        release.set()
        await _answered(sock, "compress")
        order = [frame["id"] for frame in sock.sent if frame.get("id") in {"reopen-A", "compress"}]
        assert order == ["reopen-A", "compress"]
    finally:
        release.set()
        sock.inbound.put_nowait(None)
        await asyncio.wait_for(task, 10)


async def _settle(predicate, timeout=5.0):
    try:
        await async_wait_until(predicate, timeout=timeout)
        return True
    except AssertionError:
        return False


@pytest.fixture
def lanes(monkeypatch):
    built = []

    class Recorded(ws_mod._WSDispatchLanes):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            built.append(self)

    monkeypatch.setattr(ws_mod, "_WSDispatchLanes", Recorded)
    return built


@pytest.mark.asyncio
@pytest.mark.parametrize("head", ["projects.list", "pet.info", "session.transcript"])
async def test_read_burst_does_not_park_ping_or_stop(rig, monkeypatch, head):
    """Reproduce the Desktop burst behind a slow serial handler or occupied read slots."""
    sock, gates, started, log = rig
    monkeypatch.setattr(ws_mod, "_WS_CONCURRENT_READ_LIMIT", 1)
    monkeypatch.setattr(ws_mod, "_WS_WAITING_READ_LIMIT", 1)
    gates[head] = release = asyncio.Event()
    started[head] = busy = asyncio.Event()
    started["session.interrupt"] = stopped = asyncio.Event()
    all_read = asyncio.Event()
    send = sock.send_text

    async def record(line):
        await send(line)
        if sock.sent[-1].get("id") == 19:
            all_read.set()

    monkeypatch.setattr(sock, "send_text", record)
    task = asyncio.create_task(ws_mod.handle_ws(sock))
    try:
        sock.inbound.put_nowait(rpc("first", head))
        await asyncio.wait_for(busy.wait(), 5)
        for index in range(20):
            sock.inbound.put_nowait(rpc(index, "session.transcript"))
        sock.inbound.put_nowait(rpc("ping", "gateway.ping"))
        sock.inbound.put_nowait(rpc("stop", "session.interrupt"))
        await asyncio.wait_for(stopped.wait(), 3)
        assert "done:first" not in log
        assert any(row.get("id") == "ping" and row["result"]["ok"] for row in sock.sent)
        finished = started["session.mutate"] = asyncio.Event()
        sock.inbound.put_nowait(rpc("barrier", "session.mutate"))
        release.set()
        await asyncio.wait_for(finished.wait(), 5)
        await asyncio.wait_for(all_read.wait(), 5)
        sock.inbound.put_nowait(None)
        await asyncio.wait_for(task, 5)
        assert sock.close_codes == [1000]
        assert log.count("start:barrier") == 1
        assert [v for v in log if v.startswith("start:") and v[6:].isdigit()] == [
            f"start:{n}" for n in range(20)
        ]
    finally:
        release.set()
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


@pytest.mark.asyncio
async def test_disconnect_drops_waiting_projections_but_drains_received_input(rig, monkeypatch):
    sock, gates, started, log = rig
    monkeypatch.setattr(ws_mod, "_WS_CONCURRENT_READ_LIMIT", 1)
    monkeypatch.setattr(ws_mod, "_WS_WAITING_READ_LIMIT", 1)
    gates["session.transcript"] = release = asyncio.Event()
    started["session.transcript"] = busy = asyncio.Event()
    started["prompt.submit"] = submitted = asyncio.Event()
    task = asyncio.create_task(ws_mod.handle_ws(sock))
    try:
        sock.inbound.put_nowait(rpc("first", "session.transcript"))
        await asyncio.wait_for(busy.wait(), 5)
        for index in range(12):
            sock.inbound.put_nowait(rpc(index, "session.transcript"))
        sock.inbound.put_nowait(rpc("input", "prompt.submit"))
        sock.inbound.put_nowait(None)
        await asyncio.wait_for(submitted.wait(), 3)
        release.set()
        await asyncio.wait_for(task, 5)
        assert log.count("done:input") == 1
        assert "done:first" in log
        assert not any(line.startswith("start:") and line[6:].isdigit() for line in log)
    finally:
        release.set()
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


@pytest.mark.asyncio
async def test_read_admission_watchdog_close_is_single_and_bounded_while_close_hangs(rig, monkeypatch, caplog):
    """A1: the watchdog sets send_failed and starts close(1011), then teardown cancels the parked
    dispatcher while the peer socket holds close(1011) suspended. The close must stay one attempt,
    not be cancelled with the dispatcher, and teardown must finish within its bounded wait."""
    sock, gates, started, log = rig
    monkeypatch.setattr(ws_mod, "_WS_CONCURRENT_READ_LIMIT", 1)
    monkeypatch.setattr(ws_mod, "_WS_WAITING_READ_LIMIT", 1)
    monkeypatch.setattr(ws_mod, "_WS_READER_PARK_DEADLINE_S", 0.1, raising=False)
    monkeypatch.setattr(ws_mod, "_WS_CLOSE_WAIT_S", 0.1, raising=False)

    gates["session.transcript"] = release = asyncio.Event()
    started["session.transcript"] = read_started = asyncio.Event()
    started["session.interrupt"] = stop_started = asyncio.Event()
    close_entered = asyncio.Event()
    close_release = asyncio.Event()
    close_finished = asyncio.Event()
    close_calls = []

    async def hanging_close(code=1000):
        close_calls.append(code)
        close_entered.set()
        await close_release.wait()  # barrier: the peer never lets close(1011) finish
        close_finished.set()

    monkeypatch.setattr(sock, "close", hanging_close)
    caplog.set_level(logging.INFO, logger=ws_mod.__name__)
    task = asyncio.create_task(ws_mod.handle_ws(sock))
    try:
        sock.inbound.put_nowait(rpc("read-0", "session.transcript"))
        await asyncio.wait_for(read_started.wait(), 2.0)
        # Behind the blocked head, ping and Stop are answered before anything is released.
        sock.inbound.put_nowait(rpc("ping", "gateway.ping"))
        sock.inbound.put_nowait(rpc("stop", "session.interrupt"))
        await asyncio.wait_for(stop_started.wait(), 2.0)
        assert any(row.get("id") == "ping" and row["result"]["ok"] for row in sock.sent)
        assert "done:read-0" not in log

        # Exhaust running + waiting admission: the dispatcher parks on read_admission and the
        # watchdog trips while the socket close below stays suspended.
        for idx in range(1, 5):
            sock.inbound.put_nowait(rpc(f"read-{idx}", "session.transcript"))
        await asyncio.wait_for(close_entered.wait(), 2.0)
        assert close_calls == [1011], close_calls

        await asyncio.wait_for(task, 2.0)
        assert not close_release.is_set()
        assert not close_finished.is_set()
        assert close_calls == [1011], close_calls
        assert "teardown" in log, log
        assert any("reason=dispatch_lane_stalled" in r.getMessage()
                   for r in caplog.records if r.levelno == logging.INFO)

        close_release.set()
        await asyncio.wait_for(close_finished.wait(), 2.0)
        assert close_calls == [1011], "teardown started a second close"
    finally:
        release.set()
        close_release.set()
        if not task.done():
            task.cancel()
        await asyncio.gather(task, return_exceptions=True)


@pytest.mark.asyncio
async def test_continuous_buffered_frames_yield_within_eight_frames(rig, monkeypatch):
    """G3: a socket with every frame already buffered must not monopolise the loop; the reader
    yields after at most 8 frames so another ready task runs before the burst continues."""
    sock, _gates, _started, _log = rig
    first_frame = asyncio.Event()
    stop = asyncio.Event()
    received = 0
    observed = []

    async def continuous_receive():
        nonlocal received
        if stop.is_set():
            raise ws_mod._WebSocketDisconnect()
        received += 1
        if received > 64:
            raise ws_mod._WebSocketDisconnect()
        first_frame.set()
        return json.dumps(rpc(received, "session.info"))

    monkeypatch.setattr(sock, "receive_text", continuous_receive)

    async def other():
        await first_frame.wait()
        observed.append(received)
        stop.set()

    task = asyncio.create_task(ws_mod.handle_ws(sock))
    competitor = asyncio.create_task(other())
    try:
        await asyncio.wait_for(task, 5.0)
        await asyncio.wait_for(competitor, 5.0)
    finally:
        stop.set()
        if not task.done():
            task.cancel()
        if not competitor.done():
            competitor.cancel()
        await asyncio.gather(task, competitor, return_exceptions=True)
    assert observed == [8], (observed, received)
    assert received == 8
    assert 1011 not in sock.close_codes


@pytest.mark.asyncio
async def test_dispatcher_yields_within_eight_queued_frames(monkeypatch):
    """Regression: a queued FIFO burst whose handlers never suspend must not monopolise the loop;
    the serial dispatcher yields after 8 frames (like the reader) and keeps FIFO order."""
    lane = ws_mod._WSDispatchLanes("peer-test")
    total = 200
    dispatched: list[int] = []
    first = asyncio.Event()
    done = asyncio.Event()

    async def dispatch(req):
        dispatched.append(req["id"])
        first.set()
        if len(dispatched) == total:
            done.set()

    monkeypatch.setattr(lane, "dispatch_one", dispatch)
    for index in range(total):
        lane.pending.put_nowait(rpc(index, "session.info"))

    observed: list[int] = []

    async def competitor():
        await first.wait()
        observed.append(len(dispatched))

    lane.start()
    rival = asyncio.create_task(competitor())
    try:
        await asyncio.wait_for(rival, 2.0)
        # The first ordered frame takes its head start before the dispatcher continues, so the
        # rival runs then; the invariants are that it ran before the burst could monopolise the
        # loop (at most 8 frames, as the reader does) and that the FIFO order is unchanged.
        assert observed and observed[0] <= 8, (observed, len(dispatched))
        await asyncio.wait_for(done.wait(), 5.0)
        assert dispatched == list(range(total))
    finally:
        await lane.shutdown()


@pytest.mark.asyncio
async def test_buffered_frames_reuse_one_reader_task_not_one_per_receive(rig, monkeypatch):
    """G3: the reader consumes a buffered burst in one task; no task is wrapped around each receive."""
    sock, _gates, _started, _log = rig
    frame_count = 24
    seen = 0
    receive_tasks = []

    async def buffered_receive():
        nonlocal seen
        receive_tasks.append(asyncio.current_task())
        if seen >= frame_count:
            raise ws_mod._WebSocketDisconnect()
        seen += 1
        return json.dumps(rpc(f"p{seen}", "gateway.ping"))

    monkeypatch.setattr(sock, "receive_text", buffered_receive)
    task = asyncio.create_task(ws_mod.handle_ws(sock))
    await asyncio.wait_for(task, 5.0)
    assert seen == frame_count
    assert len(receive_tasks) == frame_count + 1
    assert len(set(receive_tasks)) == 1, "a fresh task was created per receive"
    assert {row.get("id") for row in sock.sent if "id" in row} == {f"p{n}" for n in range(1, frame_count + 1)}


@pytest.mark.asyncio
@pytest.mark.parametrize("head", ["projects.list", "pet.info", "session.transcript"])
async def test_ping_behind_read_burst_is_answered_before_head_releases(rig, monkeypatch, head):
    """G3: a ping behind a buffered read burst is answered while the head is still blocked."""
    sock, gates, started, log = rig
    monkeypatch.setattr(ws_mod, "_WS_CONCURRENT_READ_LIMIT", 1)
    monkeypatch.setattr(ws_mod, "_WS_WAITING_READ_LIMIT", 1)
    gates[head] = release = asyncio.Event()
    started[head] = busy = asyncio.Event()
    pong = asyncio.Event()
    send = sock.send_text

    async def record(line):
        await send(line)
        if sock.sent[-1].get("id") == "ping":
            pong.set()

    monkeypatch.setattr(sock, "send_text", record)
    task = asyncio.create_task(ws_mod.handle_ws(sock))
    try:
        sock.inbound.put_nowait(rpc("head", head))
        await asyncio.wait_for(busy.wait(), 2.0)
        for index in range(40):
            sock.inbound.put_nowait(rpc(index, "session.transcript"))
        sock.inbound.put_nowait(rpc("ping", "gateway.ping"))
        await asyncio.wait_for(pong.wait(), 2.0)
        assert not release.is_set()
        assert "done:head" not in log
        assert 1011 not in sock.close_codes
    finally:
        release.set()
        sock.inbound.put_nowait(None)
        await asyncio.wait_for(task, 10.0)


@pytest.mark.asyncio
async def test_full_dispatch_fifo_is_the_remaining_reader_limit(rig, monkeypatch, lanes):
    """G3 limit, separate from read admission: once the bounded dispatch FIFO is full, the next
    serial write parks the reader and a ping behind that frame waits until the head releases.
    Limit: 1 active serial + _WS_DISPATCH_QUEUE_MAX queued + 1 parked write."""
    sock, gates, started, log = rig
    gates["session.resume"] = release = asyncio.Event()
    started["session.resume"] = head_started = asyncio.Event()
    pong = asyncio.Event()
    send = sock.send_text

    async def record(line):
        await send(line)
        if sock.sent[-1].get("id") == "ping":
            pong.set()

    monkeypatch.setattr(sock, "send_text", record)
    capacity = ws_mod._WS_DISPATCH_QUEUE_MAX
    task = asyncio.create_task(ws_mod.handle_ws(sock))
    try:
        sock.inbound.put_nowait(rpc("head", "session.resume"))
        await asyncio.wait_for(head_started.wait(), 2.0)
        assert await _settle(lambda: bool(lanes) and [req.get("id") for req in lanes[0].frames.values()][:1] == ["head"])
        for index in range(capacity):
            sock.inbound.put_nowait(rpc(f"w{index}", "session.info"))
        assert await _settle(lambda: lanes[0].pending.full())
        # The frame that discovers the full FIFO parks in the reader's pending.put, so the ping
        # behind it stays unread in the socket buffer until the head releases.
        sock.inbound.put_nowait(rpc("parked", "session.info"))
        assert await _settle(lambda: sock.inbound.empty(), timeout=2.0)
        sock.inbound.put_nowait(rpc("ping", "gateway.ping"))
        for _ in range(50):
            await asyncio.sleep(0)
        assert not pong.is_set()
        assert not sock.inbound.empty()
        assert lanes[0].pending.full()
        assert "done:head" not in log
    finally:
        release.set()
        sock.inbound.put_nowait(None)
        await asyncio.wait_for(task, 10.0)
    await asyncio.wait_for(pong.wait(), 2.0)


@pytest.mark.asyncio
async def test_server_shutdown_joins_an_idle_reader(rig, monkeypatch):
    sock, _, _, log = rig
    receiving = asyncio.Event()
    stopped = asyncio.Event()

    async def idle():
        receiving.set()
        try:
            await asyncio.Event().wait()
        finally:
            stopped.set()

    monkeypatch.setattr(sock, "receive_text", idle)
    task = asyncio.create_task(ws_mod.handle_ws(sock))
    await asyncio.wait_for(receiving.wait(), 5)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(task, 5)
    assert stopped.is_set()
    assert log.count("teardown") == 1


@pytest.mark.asyncio
async def test_parse_error_does_not_echo_frame_or_block_heartbeat(rig, monkeypatch, caplog):
    sock, _, _, _ = rig
    frames = iter(['{"privateText":"frame-content-marker"', json.dumps(rpc("ping", "gateway.ping"))])

    async def receive():
        raw = next(frames, None)
        if raw is None:
            raise ws_mod._WebSocketDisconnect()
        return raw

    monkeypatch.setattr(sock, "receive_text", receive)
    await asyncio.wait_for(ws_mod.handle_ws(sock), 5)
    assert sock.sent[1]["error"]["code"] == -32700
    assert sock.sent[2]["id"] == "ping" and sock.sent[2]["result"]["ok"]
    assert "ws parse error" in caplog.text
    assert "frame-content-marker" not in caplog.text + json.dumps(sock.sent)
