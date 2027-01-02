"""The WS concurrent-read lane (#134889 GW-18 review): waiting context reads stay bounded, a server
shutdown or client hang-up never waits for reads that have not started, and a reply the read lane
cannot send never cancels the control handler the serial lane is running.

The lane tests drive ``handle_ws`` with a gated async dispatcher. The legacy context-breakdown
regression also exercises the real request dispatcher, replacing only the expensive computation.
"""
import asyncio
import json
import threading
import types
from concurrent.futures import ThreadPoolExecutor

import pytest

from tui_gateway import server
from tui_gateway import ws as ws_mod


class Socket:
    def __init__(self):
        self.inbound = asyncio.Queue()
        self.received = 0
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
        self.received += 1
        return json.dumps(item)

    async def close(self):
        pass


@pytest.fixture
def socket_rig(monkeypatch):
    """Use a real WS reader and lanes, with only unrelated liveness/teardown work stubbed."""
    log = []
    monkeypatch.setattr(ws_mod, "_start_backend_liveness", lambda: None)
    monkeypatch.setattr(server, "_ensure_skin_watcher", lambda: None)
    monkeypatch.setattr(server, "_ensure_lease_watcher", lambda: None)
    monkeypatch.setattr(server, "_WS_ORPHAN_REAP_GRACE_S", 0)
    monkeypatch.setattr(server, "_close_sessions_for_transport", lambda transport, end_reason: (log.append("teardown"), (0, 0))[1])
    return Socket(), log


@pytest.fixture
def rig(monkeypatch, socket_rig):
    sock, log = socket_rig
    gates = {}

    async def dispatch(authority, req, method, transport):
        log.append(f"start:{req['id']}")
        try:
            gate = gates.get(method)
            if gate is not None:
                await gate.wait()
        except asyncio.CancelledError:
            log.append(f"cancelled:{req['id']}")
            raise
        log.append(f"done:{req['id']}")
        return {"jsonrpc": "2.0", "id": req["id"], "result": {}}

    monkeypatch.setattr(ws_mod, "_dispatch_request", dispatch)
    return sock, gates, log


@pytest.fixture
def owner(monkeypatch):
    """The socket is bound to a session authority with one restored session, ``live``."""
    class Owner:
        authority = type("Authority", (), {"sessions": {"live": object()}})()
        actor = type("Actor", (), {"profile_id": "home"})()
        host_scoped = False

        def awaits_profile_start(self, req, held=()):
            return None

        def serving_connection(self, params):
            return self

        async def close(self):
            pass

    monkeypatch.setattr(ws_mod, "_authority_connection", lambda *a: Owner())
    monkeypatch.setattr(server, "_skin_home_for", lambda profile_id: None)


@pytest.fixture
def lanes(monkeypatch):
    """The socket's dispatch lanes, captured as ``handle_ws`` builds them (ordering checkpoints)."""
    built = []

    class Recorded(ws_mod._WSDispatchLanes):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            built.append(self)

    monkeypatch.setattr(ws_mod, "_WSDispatchLanes", Recorded)
    return built


async def serial_lane_holds(lanes, head, queued):
    """Checkpoint: *head* runs with *queued* ordered frames still waiting behind it."""
    return await settle(lambda: bool(lanes) and [req["id"] for req in lanes[0].frames.values()][:1] == [head]
                        and len(lanes[0].frames) == queued + 1)


def rpc(req_id, method="session.context_breakdown", **params):
    return {"jsonrpc": "2.0", "id": req_id, "method": method, "params": params}


async def settle(predicate, timeout=5.0):
    deadline = asyncio.get_running_loop().time() + timeout
    while not predicate():
        if asyncio.get_running_loop().time() > deadline:
            return False
        await asyncio.sleep(0.01)
    return True


@pytest.mark.asyncio
async def test_waiting_context_reads_keep_reader_backpressure(rig):
    sock, gates, log = rig
    gates["session.context_breakdown"] = release = asyncio.Event()
    task = asyncio.create_task(ws_mod.handle_ws(sock))
    burst = ws_mod._WS_DISPATCH_QUEUE_MAX * 4
    for n in range(burst):
        sock.inbound.put_nowait(rpc(n))
    try:
        # A bounded reader parks with frames unread; give it every chance to drain them all.
        assert not await settle(lambda: sock.inbound.empty(), timeout=2.0)
        bound = ws_mod._WS_DISPATCH_QUEUE_MAX + ws_mod._WS_CONCURRENT_READ_LIMIT + ws_mod._WS_WAITING_READ_LIMIT + 2
        assert sock.received <= bound, (sock.received, bound)
        assert sum(entry.startswith("start:") for entry in log) == ws_mod._WS_CONCURRENT_READ_LIMIT
    finally:
        release.set()
    assert await settle(lambda: sock.inbound.empty())
    sock.inbound.put_nowait(None)
    await asyncio.wait_for(task, 30)
    assert len(sock.sent) == burst + 1  # gateway.ready + one reply per read


@pytest.mark.asyncio
async def test_legacy_breakdown_dispatch_keeps_admission_until_response(monkeypatch, socket_rig, lanes):
    """The real WS dispatcher must hold its bounded lane throughout the context calculation."""
    sock, _ = socket_rig
    sid = "legacy-context-breakdown"
    session = {
        "agent": types.SimpleNamespace(skip_context_files=True),
        "session_key": sid,
        "history": [],
        "history_lock": threading.Lock(),
    }
    monkeypatch.setitem(server._sessions, sid, session)
    limit = ws_mod._WS_CONCURRENT_READ_LIMIT
    admission = limit + ws_mod._WS_WAITING_READ_LIMIT
    burst = admission + 4
    started = 0
    lock = threading.Lock()
    release = threading.Event()
    pooled = threading.Event()

    def count_started():
        with lock:
            return started

    def payload():
        return {
            "categories": [], "context_max": 4096, "context_percent": 3,
            "context_used": 123, "estimated_total": 123, "context_estimated": True,
            "context_source": "local_estimate", "model": "fixture",
        }

    def slow_breakdown(agent, history):
        nonlocal started
        assert agent is session["agent"] and history == []
        with lock:
            started += 1
        assert release.wait(timeout=30.0)
        return payload()

    monkeypatch.setattr("agent.compaction.ui.display.compute_session_context_breakdown", slow_breakdown)
    # Observe the real pool, not a stand-in dispatcher: a stdio-style handoff would
    # detach the calculation from the socket even if it has not started running yet.
    with ThreadPoolExecutor(max_workers=limit + 1) as pool:
        submit = pool.submit

        def record_submission(*args, **kwargs):
            pooled.set()
            return submit(*args, **kwargs)

        monkeypatch.setattr(pool, "submit", record_submission)
        monkeypatch.setattr(server, "_pool", pool)
        task = asyncio.create_task(ws_mod.handle_ws(sock))
        for n in range(burst):
            sock.inbound.put_nowait(rpc(n, session_id=sid))
        try:
            # Reader has consumed one additional frame, but cannot admit it. No deadline
            # guess is needed: the real handler has entered and is still behind the latch.
            assert await settle(lambda: count_started() >= limit and sock.received >= admission + 1)
            assert not pooled.is_set(), "legacy WebSocket detached an in-flight read to the RPC pool"
            assert sock.received == admission + 1
            assert count_started() == limit
            assert lanes[0].read_admission.locked()
            assert lanes[0].concurrent_read_slots.locked()
            assert not any("id" in frame for frame in sock.sent)

            release.set()
            assert await settle(lambda: len(sock.sent) == burst + 1, timeout=20.0)
            expected = {**payload(), "context_files": []}
            replies = {frame["id"]: frame for frame in sock.sent if "id" in frame}
            assert replies == {n: {"jsonrpc": "2.0", "id": n, "result": expected} for n in range(burst)}
        finally:
            release.set()
            sock.inbound.put_nowait(None)
            await asyncio.wait_for(task, 30)


@pytest.mark.asyncio
async def test_server_shutdown_does_not_wait_for_a_running_context_read(rig):
    sock, gates, log = rig
    gates["session.context_breakdown"] = release = asyncio.Event()
    task = asyncio.create_task(ws_mod.handle_ws(sock))
    sock.inbound.put_nowait(rpc(1))
    try:
        assert await settle(lambda: "start:1" in log)
        task.cancel()
        done, _ = await asyncio.wait({task}, timeout=5)
        assert task in done, "socket shutdown still waits for the slow context read"
        assert "cancelled:1" in log
    finally:
        release.set()
        await asyncio.gather(task, return_exceptions=True)


@pytest.mark.asyncio
async def test_hang_up_drops_reads_that_never_started(rig):
    sock, gates, log = rig
    gates["session.context_breakdown"] = release = asyncio.Event()
    task = asyncio.create_task(ws_mod.handle_ws(sock))
    for n in range(6):
        sock.inbound.put_nowait(rpc(n))
    assert await settle(lambda: sock.received == 6 and sum(e.startswith("start:") for e in log) == 2)
    sock.inbound.put_nowait(None)
    assert not await settle(lambda: "teardown" in log, timeout=2.0), "teardown ran under a started read"
    release.set()
    await asyncio.wait_for(task, 10)
    assert sorted(e for e in log if e.startswith("start:")) == ["start:0", "start:1"]
    assert log[-1] == "teardown"


@pytest.mark.asyncio
async def test_a_failed_read_reply_does_not_cancel_the_running_control(rig):
    """The serial lane's handler (a submit, an interrupt, a mutate) finishes; then the link ends."""
    sock, gates, log = rig
    gates["prompt.submit"] = release = asyncio.Event()
    gates["session.context_breakdown"] = read_gate = asyncio.Event()
    sock.fail_ids.add("read")
    task = asyncio.create_task(ws_mod.handle_ws(sock))
    sock.inbound.put_nowait(rpc("read"))
    assert await settle(lambda: "start:read" in log)
    sock.inbound.put_nowait(rpc("submit", "prompt.submit"))
    assert await settle(lambda: "start:submit" in log)
    read_gate.set()  # the read's reply now fails while the submit is mid-await
    assert await settle(lambda: "done:read" in log)
    assert not await settle(lambda: task.done(), timeout=2.0), "the link ended under the running control"
    release.set()
    await asyncio.wait_for(task, 10)
    assert "cancelled:submit" not in log and "done:submit" in log
    assert log[-1] == "teardown"


@pytest.mark.asyncio
@pytest.mark.parametrize("method", ["session.transcript", "session.account_usage", "model.options"])
async def test_a_slow_stored_read_never_holds_an_interrupt(rig, method):
    """A picker paging a long stored transcript must not queue the socket's interrupt behind it (#150091).
    The picker's on-demand usage read (``model.options`` + ``picker_usage``) must not hold a model switch."""
    sock, gates, log = rig
    gates[method] = release = asyncio.Event()
    task = asyncio.create_task(ws_mod.handle_ws(sock))
    read = rpc(1, method)
    if method == "model.options":
        read["params"] = {"picker_usage": True}
    sock.inbound.put_nowait(read)
    sock.inbound.put_nowait(rpc(2, "session.mutate" if method == "model.options" else "session.interrupt"))
    try:
        assert await settle(lambda: "done:2" in log), log
        assert "done:1" not in log
    finally:
        release.set()
    sock.inbound.put_nowait(None)
    await asyncio.wait_for(task, 30)


# Desktop's post-create burst, in the order it sends it, right before the chat's first prompt.submit.
DESKTOP_BURST = ("session.info", "subagent.list", "process.list", "config.get", "commands.catalog",
                 "model.options", "complete.path", "session.active_list")


@pytest.mark.asyncio
async def test_a_slow_read_burst_never_delays_the_prompt_submit_behind_it(rig, owner):
    """Every read of the burst hangs (a loaded gateway: catalog and model list took ~3 s each);
    the prompt the user sent after it still starts at once, and the reads all still answer."""
    sock, gates, log = rig
    release = asyncio.Event()
    for method in DESKTOP_BURST:
        gates[method] = release
    task = asyncio.create_task(ws_mod.handle_ws(sock))
    for n, method in enumerate(DESKTOP_BURST):
        sock.inbound.put_nowait(rpc(f"r{n}", method, session_id="live"))
    sock.inbound.put_nowait(rpc("submit", "prompt.submit"))
    try:
        assert await settle(lambda: "done:submit" in log), log
        assert not any(e.startswith("done:r") for e in log)
    finally:
        release.set()
    assert await settle(lambda: sum(e.startswith("done:r") for e in log) == len(DESKTOP_BURST)), log
    sock.inbound.put_nowait(None)
    await asyncio.wait_for(task, 30)


@pytest.mark.asyncio
async def test_a_control_read_finishes_before_the_pause_sent_after_it(rig, lanes):
    """``session.control.read`` can save the goal it loaded (an expired wait cleared on read), and its
    reply repaints a client's loop state: run beside a later ``/loop pause`` it would undo the
    persisted pause or repaint 'active' over it. It stays in arrival order with the writes."""
    sock, gates, log = rig
    gates["session.control.read"] = release = asyncio.Event()
    task = asyncio.create_task(ws_mod.handle_ws(sock))
    sock.inbound.put_nowait(rpc("read", "session.control.read"))
    sock.inbound.put_nowait(rpc("pause", "command.dispatch"))
    try:
        assert await serial_lane_holds(lanes, "read", queued=1), log
    finally:
        release.set()
    assert await settle(lambda: "done:pause" in log), log
    assert log.index("done:read") < log.index("start:pause")
    sock.inbound.put_nowait(None)
    await asyncio.wait_for(task, 30)


@pytest.mark.asyncio
@pytest.mark.parametrize("bound", ["cold-session", "legacy"])
async def test_a_burst_read_that_may_write_keeps_arrival_order(rig, lanes, request, bound):
    """A read whose dispatch can commit state stays in order with the write after it: one naming a
    session the authority has not restored (its first dispatch adopts that session's compression
    catch-up), and any burst read on a socket with no authority (unaudited legacy handlers)."""
    if bound == "cold-session":
        request.getfixturevalue("owner")
    sock, gates, log = rig
    gates["commands.catalog"] = release = asyncio.Event()
    task = asyncio.create_task(ws_mod.handle_ws(sock))
    sock.inbound.put_nowait(rpc("read", "commands.catalog", session_id="cold"))
    sock.inbound.put_nowait(rpc("write", "session.mutate"))
    try:
        assert await serial_lane_holds(lanes, "read", queued=1), log
    finally:
        release.set()
    assert await settle(lambda: "done:write" in log), log
    assert log.index("done:read") < log.index("start:write")
    sock.inbound.put_nowait(None)
    await asyncio.wait_for(task, 30)


@pytest.mark.asyncio
async def test_a_picker_usage_read_naming_a_session_is_answered_without_an_authority(rig):
    """The picker's usage read keeps main's lane on a socket with no session authority, session id
    or not: it is answered and the socket keeps serving (a crashed dispatcher left it unanswered)."""
    sock, _gates, log = rig
    task = asyncio.create_task(ws_mod.handle_ws(sock))
    sock.inbound.put_nowait(rpc("usage", "model.options", picker_usage=True, session_id="s1"))
    sock.inbound.put_nowait(rpc("after", "session.mutate"))
    assert await settle(lambda: {"usage", "after"} <= {f.get("id") for f in sock.sent}, timeout=5.0), log
    sock.inbound.put_nowait(None)
    await asyncio.wait_for(task, 30)


@pytest.mark.asyncio
async def test_a_write_before_the_submit_keeps_its_place(rig, owner, lanes):
    """A setting the user changed before sending (a model pick) commits before the prompt starts,
    and a read sent after that write never observes the state from before it."""
    sock, gates, log = rig
    gates["session.mutate"] = release = asyncio.Event()
    task = asyncio.create_task(ws_mod.handle_ws(sock))
    for frame in (rpc("write", "session.mutate"), rpc("read", "commands.catalog"), rpc("submit", "prompt.submit")):
        sock.inbound.put_nowait(frame)
    try:
        assert await serial_lane_holds(lanes, "write", queued=2), log
    finally:
        release.set()
    assert await settle(lambda: "done:submit" in log and "done:read" in log), log
    assert log.index("done:write") < log.index("start:read") and log.index("done:write") < log.index("start:submit")
    sock.inbound.put_nowait(None)
    await asyncio.wait_for(task, 30)


# The test's own copy, on purpose: a method that starts leaving the ordered chain must be argued here too.
LEAVES_THE_CHAIN = {"prompt.submit", "shell.exec", "session.resume", "file.attach",
                    "image.attach_bytes", "media.attach_bytes", "rollback.file_restore", "session.control"}
READS = {"session.context_breakdown", "session.transcript", "session.account_usage", "session.info", "subagent.list",
         "process.list", "config.get", "commands.catalog", "complete.path", "complete.slash", "session.active_list",
         "model.options", "setup.status", "inbox.list"}
OWN_LANE = {"session.interrupt", "session.redirect", "session.steer", "prompt.cancel", "prompt.replace_queued",
            "prompt.steer_queued", "prompt.send_queued_next", "client.capabilities", "client.activity", "clarify.lock",
            "clarify.activity", "gateway.ping"}


@pytest.fixture
def held(rig, owner, monkeypatch):
    """``rig`` with two owned chats, no head start, and handlers held by request id (``held(id)``)."""
    _sock, _gates, log = rig
    holds = {}

    async def dispatch(authority, req, method, transport):
        log.append(f"start:{req['id']}")
        if req["id"] in holds:
            await holds[req["id"]].wait()
        log.append(f"done:{req['id']}")
        return {"jsonrpc": "2.0", "id": req["id"], "result": {}}

    both = ws_mod._authority_connection()
    both.authority.sessions["other"] = object()
    monkeypatch.setattr(ws_mod, "_authority_connection", lambda *a: both)
    monkeypatch.setattr(ws_mod, "_dispatch_request", dispatch)
    monkeypatch.setattr(ws_mod, "_WS_HEAD_START_S", 0)
    return lambda req_id: holds.setdefault(req_id, asyncio.Event())


def started(log):
    return [entry[6:] for entry in log if entry.startswith("start:")]


def contract_methods():
    from tui_gateway.contracts import registry
    return sorted({*registry.METHODS, *registry.CANONICAL_METHODS, "a.method.added.later", *ws_mod._WS_CHAT_METHODS,
                   *ws_mod._WS_CONCURRENT_READ_METHODS, *ws_mod._WS_OWNER_READ_METHODS, *ws_mod._WS_CONTROL_METHODS})


@pytest.mark.asyncio
async def test_no_method_is_overtaken_unless_it_is_listed(rig, held):
    """Chat ``live`` runs a slow command; then any gateway method, a reopen and a Send in another chat, New
    chat and a session list. While the method is unfinished, none of them starts: a turn never runs under
    settings older than the user's last choice. Listed reads let the reopen and the Send pass (and the rest
    once they started); listed harmless requests naming the chat, and the list of every agent's rooms, let
    everything pass."""
    sock, _gates, log = rig
    turn, chain = {"open", "send"}, {"new", "list"}
    for method in contract_methods():
        for named in (True, False):
            if method in OWN_LANE | {"client.hello"} or (named and method == "session.control.read"):
                continue  # the named control read: test_a_chats_controls_wait_only_for_their_own_changes
            log.clear()
            sock.inbound, sock.sent, sock.received = asyncio.Queue(), [], 0
            shell, slow = held("shell"), held("x")
            shell.clear(), slow.clear()
            free = method in LEAVES_THE_CHAIN if named else method == "groups.list_all"
            read = method in READS
            passes = turn | chain if free else turn if read or method == "session.list" else set()
            task = asyncio.create_task(ws_mod.handle_ws(sock))
            for frame in (rpc("shell", "shell.exec", session_id="live"),
                          rpc("x", method, **({"session_id": "live"} if named else {})),
                          rpc("open", "session.resume", session_id="other"), rpc("send", "prompt.submit", session_id="other"),
                          rpc("new", "session.create"), rpc("list", "session.list")):
                sock.inbound.put_nowait(frame)

            async def only(expected, where=(method, named)):
                assert await settle(lambda: sock.received == 6 and set(started(log)) >= expected), (where, log)
                for _ in range(20):
                    await asyncio.sleep(0)
                assert set(started(log)) == expected, (where, log)
            try:
                if named:
                    await only({"shell"} | passes)
                    shell.set()
                await only({"shell", "x"} | passes | (chain if read else set()))
                slow.set()
                await only({"shell", "x"} | turn | chain)
                assert started(log).index("new") < started(log).index("list")
            finally:
                shell.set(), slow.set()
                sock.inbound.put_nowait(None)
                await asyncio.wait_for(task, 30)


@pytest.mark.asyncio
async def test_what_a_client_polls_of_a_chat_with_a_slow_pick_holds_no_other_chat(rig, held):
    """#177204: the window keeps reading the chat whose provider does not answer; New chat still opens at once."""
    sock, _gates, log = rig
    pick = held("pick")
    task = asyncio.create_task(ws_mod.handle_ws(sock))
    for frame in (rpc("pick", "session.mutate", session_id="live", operation="model"),
                  rpc("info", "session.info", session_id="live"), rpc("read", "session.transcript", session_id="live"),
                  rpc("new", "session.create"), rpc("open", "session.resume", session_id="other")):
        sock.inbound.put_nowait(frame)
    try:
        assert await settle(lambda: {"done:new", "done:open"} <= set(log)), log
        assert "start:info" not in log and "start:read" not in log
        pick.set()
        assert await settle(lambda: {"done:info", "done:read"} <= set(log)), log
    finally:
        pick.set()
        sock.inbound.put_nowait(None)
        await asyncio.wait_for(task, 30)
    assert log.index("done:pick") < min(log.index("start:info"), log.index("start:read"))


@pytest.mark.asyncio
async def test_a_chats_controls_wait_only_for_their_own_changes(rig, held):
    """A goal draft in one chat waits for a model, a command runs in the other: the other's controls load, and
    it can pause its loop and take a message, at once (#178416). The drafted goal's own read, and a pause after
    a read of the same chat, keep arrival order: no reply repaints what was changed after it."""
    sock, _gates, log = rig
    draft, model, read = held("draft"), held("model"), held("read")
    task = asyncio.create_task(ws_mod.handle_ws(sock))
    for frame in (rpc("draft", "command.dispatch", session_id="live", name="goal", arg="draft tidy up"),
                  rpc("pause", "session.control", session_id="other", action="loop.pause"),
                  rpc("send", "prompt.submit", session_id="other"),
                  rpc("model", "session.mutate", session_id="other", operation="rename"),
                  rpc("shell", "shell.exec", session_id="other"),
                  rpc("own", "session.control.read", session_id="live"),
                  rpc("new", "session.create")):
        sock.inbound.put_nowait(frame)
    try:
        assert await settle(lambda: sock.received == 7 and {"done:pause", "done:send", "start:model"} <= set(log)), log
        assert started(log) == ["draft", "pause", "send", "model"]
        model.set()
        assert await settle(lambda: {"done:shell", "done:new"} <= set(log)), log
        shell = held("shell2")
        for frame in (rpc("slow", "a.method.added.later"), rpc("shell2", "shell.exec", session_id="other"),
                      rpc("read", "session.control.read", session_id="other"),
                      rpc("resume", "session.control", session_id="other", action="loop.resume")):
            sock.inbound.put_nowait(frame)
        assert await settle(lambda: "start:read" in log), log
        shell.set()
        assert await settle(lambda: "done:shell2" in log), log
        assert "start:resume" not in log and "start:own" not in log
    finally:
        for hold in (draft, model, read, held("shell2")):
            hold.set()
        sock.inbound.put_nowait(None)
        await asyncio.wait_for(task, 30)
    assert log.index("done:draft") < log.index("start:own") and log.index("done:read") < log.index("start:resume")


@pytest.mark.asyncio
@pytest.mark.parametrize("change, harmless", [
    (("config.set", {"key": "reasoning", "value": "high", "scope": "global"}), False),
    (("command.dispatch", {"name": "reasoning", "arg": "high --global"}), False),
    (("slash.exec", {"command": "/personality pirate"}), False),
    (("slash.exec", {"command": "/memory approval on"}), False),
    (("slash.exec", {"command": "/thinkhigh"}), False),  # a quick command: may stand for anything
    (("session.resume", {"title": "notes"}), False),
    (("slash.exec", {"command": "/status"}), True),
    (("command.dispatch", {"name": "usage"}), True),
    (("session.mutate", {"operation": "rename"}), False),  # a list by title asked for next must show it
    *((("session.mutate", {"operation": pick}), True)  # #177204: the chat's own policy, no one else's
      for pick in ("model", "reasoning", "workspace", "editor_mcp", "edit_policy")),
], ids=str)
async def test_new_chats_and_turns_wait_for_a_queued_change_but_not_for_a_harmless_command(rig, held, change, harmless):
    sock, _gates, log = rig
    shell, (method, params) = held("shell"), change
    task = asyncio.create_task(ws_mod.handle_ws(sock))
    for frame in (rpc("shell", "shell.exec", session_id="live"), rpc("before", "session.create"),
                  rpc("early", "prompt.submit", session_id="other"), rpc("change", method, session_id="live", **params), rpc("after", "session.create"),
                  rpc("open", "session.resume", session_id="other"), rpc("cold", "session.resume", session_id="cold"),
                  rpc("send", "prompt.submit", session_id="other")):
        sock.inbound.put_nowait(frame)
    try:
        behind = {"after", "open", "cold", "send"}
        assert await settle(lambda: sock.received == 8 and set(started(log)) >= {"shell", "before", "early"}
                            | (behind if harmless else set())), log
        assert harmless or not behind & set(started(log)), log
        assert "start:change" not in log, log
    finally:
        shell.set()
        sock.inbound.put_nowait(None)
        await asyncio.wait_for(task, 30)
    order = started(log)
    assert order.index("shell") < order.index("change")
    assert harmless or order.index("change") < min(map(order.index, behind))


@pytest.mark.asyncio
async def test_a_turn_waits_for_a_setting_queued_behind_a_slow_list_but_not_for_the_list(rig, held):
    """The approval menu names no chat: approvals turned on there hold a Send made right after it."""
    sock, _gates, log = rig
    slow, titled = held("list"), held("titled")
    task = asyncio.create_task(ws_mod.handle_ws(sock))
    for frame in (rpc("list", "session.list"), rpc("before", "prompt.submit", session_id="other"),
                  rpc("set", "config.set", key="approvals.mode", value="manual"),
                  rpc("after", "prompt.submit", session_id="other"), rpc("titled", "session.list", title="notes"),
                  rpc("last", "prompt.submit", session_id="live")):
        sock.inbound.put_nowait(frame)
    try:
        assert await settle(lambda: sock.received == 6 and "done:before" in log), log
        assert started(log) == ["list", "before"]
        slow.set()
        assert await settle(lambda: {"start:titled", "done:after"} <= set(log)), log
        assert "start:last" not in log  # a list by title may restore the chat it finds
    finally:
        slow.set(), titled.set()
        sock.inbound.put_nowait(None)
        await asyncio.wait_for(task, 30)
    assert log.index("done:set") < log.index("start:after")


@pytest.mark.asyncio
async def test_a_slow_list_of_every_agents_rooms_holds_only_the_next_one(rig, held):
    """#171133: with many agents the list takes seconds, and a window asks again while one runs. It shows the
    room made just before it, runs once at a time, and the rest of the window goes on."""
    sock, _gates, log = rig
    made, slow = held("made"), held("list")
    task = asyncio.create_task(ws_mod.handle_ws(sock))
    for frame in (rpc("made", "groups.create"), rpc("list", "groups.list_all"), rpc("again", "groups.list_all")):
        sock.inbound.put_nowait(frame)
    try:
        assert await settle(lambda: sock.received == 3 and "start:made" in log), log
        assert started(log) == ["made"]
        made.set()
        assert await settle(lambda: "start:list" in log), log
        rest = (rpc("new", "session.create"), rpc("send", "prompt.submit", session_id="other"),
                rpc("read", "session.transcript", session_id="other"), rpc("made2", "groups.create"))
        for frame in rest:
            sock.inbound.put_nowait(frame)
        assert await settle(lambda: {f"done:{frame['id']}" for frame in rest} <= set(log)), log
        assert "start:again" not in log
    finally:
        made.set(), slow.set()
        sock.inbound.put_nowait(None)
        await asyncio.wait_for(task, 30)
    assert log.index("done:list") < log.index("start:again")


@pytest.mark.asyncio
async def test_a_reconnect_runs_its_hello_first_and_its_quick_reopens_one_at_a_time(rig, held, monkeypatch):
    sock, _gates, log = rig
    monkeypatch.setattr(ws_mod, "_WS_HEAD_START_S", 5.0)
    hello = held("hello")
    task = asyncio.create_task(ws_mod.handle_ws(sock))
    sock.inbound.put_nowait(rpc("hello", "client.hello"))
    for n in range(12):
        sock.inbound.put_nowait(rpc(str(n), "session.resume", session_id=("live", "other")[n % 2]))
    assert await settle(lambda: sock.received == 13)
    assert started(log) == ["hello"]
    hello.set()
    sock.inbound.put_nowait(None)
    await asyncio.wait_for(task, 30)
    ids = ["hello", *map(str, range(12))]
    assert [entry for entry in log if entry != "teardown"] == [f"{step}:{n}" for n in ids for step in ("start", "done")]


@pytest.mark.asyncio
async def test_a_compress_queued_behind_a_slow_command_holds_only_its_own_chat(rig, held):
    sock, _gates, log = rig
    shell, compress = held("shell"), held("compress")
    task = asyncio.create_task(ws_mod.handle_ws(sock))
    for frame in (rpc("shell", "shell.exec", session_id="live"),
                  rpc("compress", "session.mutate", session_id="live", operation="compress"),
                  rpc("set", "config.set", session_id="live"), rpc("read", "process.list", session_id="live"),
                  rpc("new", "session.create")):
        sock.inbound.put_nowait(frame)
    shell.set()
    try:
        assert await settle(lambda: {"start:compress", "done:read", "done:new"} <= set(log)), log
        assert "start:set" not in log
    finally:
        compress.set()
        sock.inbound.put_nowait(None)
        await asyncio.wait_for(task, 30)
    assert log.index("done:compress") < log.index("start:set")


@pytest.mark.asyncio
@pytest.mark.parametrize("between", [False, True])
async def test_a_compress_asked_for_twice_still_holds_only_its_own_chat(rig, held, between):
    """Reads never wait for a summary; reopening the chat waits only for what was queued between the two."""
    sock, _gates, log = rig
    first, second = held("first"), held("second")
    compress = [rpc(name, "session.mutate", session_id="live", operation="compress") for name in ("first", "second")]
    message = [rpc("message", "prompt.submit", session_id="live")] if between else []
    task = asyncio.create_task(ws_mod.handle_ws(sock))
    for frame in (compress[0], *message, compress[1], rpc("open", "session.resume", session_id="live"),
                  rpc("read", "process.list", session_id="live"), rpc("new", "session.create")):
        sock.inbound.put_nowait(frame)
    try:
        assert await settle(lambda: {"start:first", "done:read", "done:new"} <= set(log)), log
        assert ("done:open" in log) is not between
        assert "start:second" not in log
    finally:
        first.set()
        second.set()
        sock.inbound.put_nowait(None)
        await asyncio.wait_for(task, 30)
    if between:
        assert log.index("done:message") < log.index("start:open")


@pytest.mark.asyncio
async def test_a_failed_reply_ends_the_socket_while_reads_wait_for_their_chat(rig, held):
    """Reads waiting behind a slow command keep neither the reader (Stop still answers) nor teardown."""
    sock, _gates, log = rig
    shell = held("shell")
    sock.fail_ids.add("bad")
    task = asyncio.create_task(ws_mod.handle_ws(sock))
    sock.inbound.put_nowait(rpc("shell", "shell.exec", session_id="live"))
    for n in range(40):
        sock.inbound.put_nowait(rpc(n, "process.list", session_id="live"))
    sock.inbound.put_nowait(rpc("stop", "session.interrupt", session_id="live"))
    assert await settle(lambda: "done:stop" in log), log
    sock.inbound.put_nowait(rpc("bad", "prompt.submit", session_id="other"))
    assert await settle(lambda: "done:bad" in log), log
    shell.set()
    await asyncio.wait_for(task, 10)
    assert log[-1] == "teardown" and started(log) == ["shell", "stop", "bad"]


@pytest.mark.asyncio
async def test_new_chat_on_a_starting_profile_waits_for_the_change_before_it(rig, held, monkeypatch):
    """The profile's start holds the create only once its turn has come, and then nothing else."""
    sock, _gates, log = rig
    shell, profile_up = held("shell"), asyncio.Event()
    monkeypatch.setattr(type(ws_mod._authority_connection()), "awaits_profile_start", lambda self, req, held=(): (
        ("p", profile_up) if req["params"].get("profile") == "p" and ("p" in held or not profile_up.is_set()) else None))
    task = asyncio.create_task(ws_mod.handle_ws(sock))
    for frame in (rpc("shell", "shell.exec", session_id="live"), rpc("set", "config.set", session_id="live"),
                  rpc("new", "session.create", profile="p"), rpc("list", "session.list")):
        sock.inbound.put_nowait(frame)
    assert await settle(lambda: sock.received == 4)
    shell.set()
    try:
        assert await settle(lambda: "done:list" in log), log
        assert "start:new" not in log
    finally:
        profile_up.set()
        sock.inbound.put_nowait(None)
        await asyncio.wait_for(task, 30)
    assert started(log) == ["shell", "set", "list", "new"]
