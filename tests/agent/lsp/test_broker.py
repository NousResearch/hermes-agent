"""Integration tests for the shared LSP broker (:mod:`agent.lsp.broker`).

The broker is in-process (same event loop as the test), the *real* language server is
``_mock_lsp_server.py`` spawned as a subprocess by the broker, and the clients are real
:class:`agent.lsp.client.LSPClient` instances in shared mode — so id rewriting, document
ref-counting, diagnostics fan-out, disconnect release, idle shutdown and crash handling are
all exercised over the actual unix socket.
"""
from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import os
import stat
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import pytest

from agent.lsp.broker import LSPBroker, read_state
from agent.lsp.client import LSPClient, file_uri
from agent.lsp.protocol import encode_message, make_request, read_message

pytestmark = pytest.mark.platforms("linux")

MOCK_SERVER = str(Path(__file__).with_name("_mock_lsp_server.py"))


@dataclass
class Harness:
    broker: LSPBroker
    task: asyncio.Task


@contextlib.asynccontextmanager
async def running_broker(tmp_path: Path, *, idle_timeout: float = 600.0):
    broker = LSPBroker(
        socket_path=tmp_path / "broker.sock", state_path=tmp_path / "broker-state.json", idle_timeout=idle_timeout
    )
    await broker.start()
    task = asyncio.create_task(broker.serve_forever())
    try:
        yield Harness(broker, task)
    finally:
        broker.close()
        with contextlib.suppress(asyncio.TimeoutError):
            await asyncio.wait_for(task, timeout=20)


def make_client(sock: Path | str, root: Path | str, *, script: str = "clean", server_id: str = "mock-server",
                log: Path | None = None, trusted: bool = True) -> LSPClient:
    env = {"MOCK_LSP_SCRIPT": script}
    if log is not None:
        env["MOCK_LSP_EVENT_LOG"] = str(log)
    return LSPClient(
        server_id=server_id, workspace_root=str(root), command=[sys.executable, MOCK_SERVER], env=env,
        cwd=str(root), shared=True, shared_socket=str(sock), trusted=trusted,
    )


def read_events(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


async def wait_until(predicate, timeout: float = 10.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        await asyncio.sleep(0.02)
    return False


async def assert_eventually(predicate, message: str, timeout: float = 10.0) -> None:
    assert await wait_until(predicate, timeout), message


# ---- one process for N clients --------------------------------------------


@pytest.mark.asyncio
async def test_two_clients_share_one_server_process(tmp_path: Path) -> None:
    ws1, ws2 = tmp_path / "ws1", tmp_path / "ws2"
    ws1.mkdir(), ws2.mkdir()
    f1, f2 = ws1 / "a.py", ws2 / "b.py"
    f1.write_text("x: int = 1\n", encoding="utf-8")
    f2.write_text("y: int = 2\n", encoding="utf-8")
    async with running_broker(tmp_path) as h:
        c1, c2 = make_client(h.broker.socket_path, ws1, script="errors"), make_client(h.broker.socket_path, ws2,
                                                                                     script="errors")
        await asyncio.gather(c1.start(), c2.start())
        try:
            assert c1.is_running and c2.is_running
            # Neither client owns a private server process.
            assert c1._proc is None and c2._proc is None
            assert len(h.broker.servers) == 1
            srv = next(iter(h.broker.servers.values()))
            assert srv.proc.pid > 0

            v1 = await c1.open_file(str(f1), language_id="python")
            v2 = await c2.open_file(str(f2), language_id="python")
            assert await c1.wait_for_diagnostics(str(f1), v1, timeout=10)
            assert await c2.wait_for_diagnostics(str(f2), v2, timeout=10)
            assert c1.diagnostics_for(str(f1))
            assert c2.diagnostics_for(str(f2))

            state = h.broker.snapshot()
            assert len(state["clients"]) == 2
            assert len(state["servers"]) == 1
            assert state["servers"][0]["pid"] == srv.proc.pid
            assert state["servers"][0]["rss_kb"] > 0
            assert sorted(state["servers"][0]["folders"]) == sorted([str(ws1), str(ws2)])
        finally:
            await asyncio.gather(c1.shutdown(), c2.shutdown())
        # Per-client shutdown never tears down the shared server.
        assert srv.proc.returncode is None
        assert "mock-server" in h.broker.servers


@pytest.mark.asyncio
async def test_initialize_names_the_broker_pid_not_the_client_pid(tmp_path: Path) -> None:
    """``initialize`` must tell the shared server to watch the BROKER, never a client.

    ``vscode-languageserver`` arms a 3 s ``process.kill(params.processId, 0)`` watchdog and exits 1
    when that pid disappears, so a client pid forwarded verbatim kills a server that is supposed to
    outlive that client (see ``test_broker_client_exit_survives.py`` for the real-pyright case).
    """
    ws1, ws2 = tmp_path / "ws1", tmp_path / "ws2"
    ws1.mkdir(), ws2.mkdir()
    log = tmp_path / "events.jsonl"
    client_pid = 999_999  # a pid no live client owns: if it reaches the server, the watchdog kills it
    async with running_broker(tmp_path) as h:
        sock = str(h.broker.socket_path)

        async def initialize_from(pid: int, root: Path) -> dict:
            reader, writer = await asyncio.open_unix_connection(sock)
            try:
                writer.write(encode_message(make_request(1, "hermes/attach", {
                    "server_id": "mock-server", "command": [sys.executable, MOCK_SERVER],
                    "env": {"MOCK_LSP_SCRIPT": "clean", "MOCK_LSP_EVENT_LOG": str(log)},
                    "workspace_root": str(root), "cwd": str(root), "trusted": True,
                })))
                await writer.drain()
                assert (await asyncio.wait_for(read_message(reader), timeout=10)) is not None
                writer.write(encode_message(make_request(2, "initialize", {
                    "processId": pid, "rootUri": file_uri(str(root)),
                    "workspaceFolders": [], "capabilities": {},
                })))
                await writer.drain()
                reply = await asyncio.wait_for(read_message(reader), timeout=20)
                assert reply is not None
                return reply
            finally:
                writer.close()

        first = await initialize_from(client_pid, ws1)
        second = await initialize_from(client_pid, ws2)  # cached: the server must see only one
        assert first["result"]["capabilities"] is not None
        assert second["result"]["serverInfo"]["name"] == "mock-lsp"
        srv = next(iter(h.broker.servers.values()))
        await assert_eventually(
            lambda: len([e for e in read_events(log) if e["method"] == "initialize"]) == 1,
            "the server never logged exactly one initialize",
        )
        events = [e for e in read_events(log) if e["method"] == "initialize"]
        assert events[0]["processId"] == os.getpid(), events  # the broker's pid, not 999999
        assert srv.proc.pid > 0 and srv.initialized


@pytest.mark.asyncio
async def test_watchdog_server_survives_an_already_dead_client_pid(tmp_path: Path) -> None:
    """Behavioural half: a server that self-exits when ``processId`` disappears must stay up.

    The mock's ``watchdog`` script replicates ``vscode-languageserver``'s 3 s probe exactly, so
    forwarding a dead client pid here would kill the server while the broker is still serving it.
    """
    ws = tmp_path / "ws"
    ws.mkdir()

    def reaped_pid() -> int:
        """A pid that existed and is gone: exactly what a crashed client leaves behind."""
        dead = subprocess.Popen([sys.executable, "-c", "pass"])
        dead.wait()
        return dead.pid

    dead_pid = await asyncio.to_thread(reaped_pid)
    async with running_broker(tmp_path) as h:
        reader, writer = await asyncio.open_unix_connection(str(h.broker.socket_path))
        try:
            writer.write(encode_message(make_request(1, "hermes/attach", {
                "server_id": "mock-server", "command": [sys.executable, MOCK_SERVER],
                "env": {"MOCK_LSP_SCRIPT": "watchdog", "MOCK_WATCHDOG_INTERVAL": "0.1"},
                "workspace_root": str(ws), "cwd": str(ws), "trusted": True,
            })))
            await writer.drain()
            assert (await asyncio.wait_for(read_message(reader), timeout=10)) is not None
            writer.write(encode_message(make_request(2, "initialize", {
                "processId": dead_pid, "rootUri": file_uri(str(ws)),
                "workspaceFolders": [], "capabilities": {},
            })))
            await writer.drain()
            assert (await asyncio.wait_for(read_message(reader), timeout=20)) is not None
            srv = next(iter(h.broker.servers.values()))
            await asyncio.sleep(1.0)  # 10 watchdog ticks on a pid that is already dead
            assert srv.proc.returncode is None, "the watchdog killed the shared server"
            writer.write(encode_message(make_request(3, "textDocument/hover", {
                "textDocument": {"uri": file_uri(str(ws / "a.py"))}, "position": {"line": 0, "character": 0},
            })))
            await writer.drain()
            reply = await asyncio.wait_for(read_message(reader), timeout=10)
            assert reply is not None and reply.get("result", {}).get("contents", {}).get("value") == "watchdog-alive"
        finally:
            writer.close()


@pytest.mark.asyncio
async def test_colliding_request_ids_route_to_the_right_client(tmp_path: Path) -> None:
    ws1, ws2 = tmp_path / "ws1", tmp_path / "ws2"
    ws1.mkdir(), ws2.mkdir()
    f1, f2 = ws1 / "a.py", ws2 / "b.py"
    f1.write_text("AAA = 1\n", encoding="utf-8")
    f2.write_text("BBB = 2\n", encoding="utf-8")
    async with running_broker(tmp_path) as h:
        c1 = make_client(h.broker.socket_path, ws1, script="incremental")
        c2 = make_client(h.broker.socket_path, ws2, script="incremental")
        await asyncio.gather(c1.start(), c2.start())
        try:
            await c1.open_file(str(f1), language_id="python")
            await c2.open_file(str(f2), language_id="python")
            # Both clients deliberately use the SAME JSON-RPC id (7) for different documents:
            # only correct rewriting at the broker keeps the answers apart.
            r1, r2 = await asyncio.gather(
                _raw_request(c1, 7, "textDocument/hover",
                             {"textDocument": {"uri": file_uri(str(f1))}, "position": {"line": 0, "character": 0}}),
                _raw_request(c2, 7, "textDocument/hover",
                             {"textDocument": {"uri": file_uri(str(f2))}, "position": {"line": 0, "character": 0}}),
            )
            assert "AAA" in r1["contents"]["value"]
            assert "BBB" in r2["contents"]["value"]
        finally:
            await asyncio.gather(c1.shutdown(), c2.shutdown())


async def _raw_request(client: LSPClient, req_id: int, method: str, params: dict):
    """Send a request with a forced id (bypassing the client's own counter) and await the result."""
    fut = asyncio.get_running_loop().create_future()
    client._pending[req_id] = fut
    await client._write(make_request(req_id, method, params))
    return await asyncio.wait_for(fut, timeout=10)


# ---- document ref-counting -------------------------------------------------


@pytest.mark.asyncio
async def test_shared_uri_is_refcounted_and_diagnostics_fan_out(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    doc = ws / "shared.py"
    doc.write_text("value: int = 1\n", encoding="utf-8")
    log = tmp_path / "events.jsonl"
    async with running_broker(tmp_path) as h:
        c1 = make_client(h.broker.socket_path, ws, script="errors", log=log)
        c2 = make_client(h.broker.socket_path, ws, script="errors", log=log)
        await asyncio.gather(c1.start(), c2.start())
        try:
            await c1.open_file(str(doc), language_id="python")
            v2 = await c2.open_file(str(doc), language_id="python")  # same uri, second client
            v1 = await c1.open_file(str(doc), language_id="python")  # didChange → push fans out
            assert await c1.wait_for_diagnostics(str(doc), v1, timeout=10)
            assert await c2.wait_for_diagnostics(str(doc), v2, timeout=10)
            assert c1.diagnostics_for(str(doc)) and c2.diagnostics_for(str(doc))

            events = read_events(log)
            opens = [e for e in events if e["method"] == "textDocument/didOpen" and e["uri"] == file_uri(str(doc))]
            assert len(opens) == 1, events  # one didOpen for the real server, not two
            assert h.broker.snapshot()["documents"][file_uri(str(doc))] == [1, 2]

            await c1.shutdown()
            await assert_eventually(lambda: len(h.broker.clients) == 1, "c1 not released")
            assert [e for e in read_events(log) if e["method"] == "textDocument/didClose"] == []
            # The survivor still edits the same file and still gets diagnostics.
            v3 = await c2.open_file(str(doc), language_id="python")
            assert await c2.wait_for_diagnostics(str(doc), v3, timeout=10)
        finally:
            await asyncio.gather(c1.shutdown(), c2.shutdown())
        await assert_eventually(
            lambda: [e for e in read_events(log) if e["method"] == "textDocument/didClose"], "no final didClose"
        )
        closes = [e for e in read_events(log) if e["method"] == "textDocument/didClose"]
        assert len(closes) == 1 and closes[0]["uri"] == file_uri(str(doc))


@pytest.mark.asyncio
async def test_abrupt_client_disconnect_releases_only_its_documents(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    f1, f2 = ws / "one.py", ws / "two.py"
    f1.write_text("a = 1\n", encoding="utf-8")
    f2.write_text("b = 2\n", encoding="utf-8")
    log = tmp_path / "events.jsonl"
    async with running_broker(tmp_path) as h:
        c1 = make_client(h.broker.socket_path, ws, script="errors", log=log)
        c2 = make_client(h.broker.socket_path, ws, script="errors", log=log)
        await asyncio.gather(c1.start(), c2.start())
        try:
            await c1.open_file(str(f1), language_id="python")
            await c2.open_file(str(f2), language_id="python")
            assert c1._broker_writer is not None
            c1._broker_writer.close()  # simulate a crashed worker: socket goes away, no `exit`
            await assert_eventually(
                lambda: any(e["method"] == "textDocument/didClose" and e["uri"] == file_uri(str(f1))
                            for e in read_events(log)),
                "broker did not release the dead client's document",
            )
            assert [e for e in read_events(log)
                    if e["method"] == "textDocument/didClose" and e["uri"] == file_uri(str(f2))] == []
            v3 = await c2.open_file(str(f2), language_id="python")
            assert await c2.wait_for_diagnostics(str(f2), v3, timeout=10)
        finally:
            await asyncio.gather(c1.shutdown(), c2.shutdown(), return_exceptions=True)


# ---- fallback, idle shutdown, crash ---------------------------------------


@pytest.mark.asyncio
async def test_falls_back_to_a_local_spawn_when_no_broker_exists(tmp_path: Path, caplog) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    doc = ws / "a.py"
    doc.write_text("x = 1\n", encoding="utf-8")
    missing = tmp_path / "nope" / "broker.sock"
    with caplog.at_level(logging.WARNING, logger="agent.lsp.client"):
        c1 = make_client(missing, ws)
        c2 = make_client(missing, ws)
        await c1.start()
        await c2.start()
        try:
            assert c1._proc is not None and c2._proc is not None and c1.is_running
            v = await c1.open_file(str(doc), language_id="python")
            assert await c1.wait_for_diagnostics(str(doc), v, timeout=10)
        finally:
            await asyncio.gather(c1.shutdown(), c2.shutdown())
    warnings = [r for r in caplog.records if "no LSP broker socket" in r.getMessage()]
    assert len(warnings) == 1, [r.getMessage() for r in warnings]  # warned once per socket, not per client


@pytest.mark.asyncio
async def test_idle_timeout_stops_the_server_and_the_broker(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    async with running_broker(tmp_path, idle_timeout=0.5) as h:
        c = make_client(h.broker.socket_path, ws)
        await c.start()
        srv = next(iter(h.broker.servers.values()))
        await c.shutdown()
        await asyncio.wait_for(h.task, timeout=30)
        assert srv.proc.returncode is not None
        assert not h.broker.socket_path.exists()


async def detached(broker: LSPBroker, server_id: str) -> None:
    await assert_eventually(lambda: all(c.server_id != server_id for c in broker.clients.values()),
                            f"the {server_id} client never detached")


def backdate_idle(broker: LSPBroker, *servers) -> None:
    """Stamp ``servers`` idle for longer than the timeout, so the next reap decides without waiting."""
    for srv in servers:
        srv.idle_since = time.monotonic() - broker.idle_timeout - 1


@pytest.mark.asyncio
async def test_idle_server_is_stopped_while_other_clients_keep_the_broker_alive(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    async with running_broker(tmp_path) as h:
        ca = make_client(h.broker.socket_path, ws, server_id="mock-a")
        cb = make_client(h.broker.socket_path, ws, server_id="mock-b", script="errors")
        await asyncio.gather(ca.start(), cb.start())
        try:
            srv_a, srv_b = h.broker.servers["mock-a"], h.broker.servers["mock-b"]
            await ca.shutdown()
            await detached(h.broker, "mock-a")
            backdate_idle(h.broker, srv_a, srv_b)  # B's attached client must still protect it
            h.broker._reap_idle_servers()  # what the watchdog tick does
            await asyncio.gather(*h.broker._stopping)
            assert "mock-a" not in h.broker.servers and srv_a.dead and srv_a.proc.returncode is not None
            # B still has a client: its server and the broker keep running, and it still answers.
            assert h.broker.servers.get("mock-b") is srv_b and srv_b.serving and srv_b.idle_since is None
            assert srv_b.proc.returncode is None and not h.task.done() and cb.is_running
            doc = ws / "b.py"
            doc.write_text("b = 1\n", encoding="utf-8")
            v = await cb.open_file(str(doc), language_id="python")
            assert await cb.wait_for_diagnostics(str(doc), v, timeout=10)
            assert [s["server_id"] for s in h.broker.snapshot()["servers"]] == ["mock-b"]
        finally:
            await asyncio.gather(ca.shutdown(), cb.shutdown(), return_exceptions=True)


@pytest.mark.asyncio
async def test_reattach_before_the_idle_timeout_keeps_the_same_server(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    async with running_broker(tmp_path) as h:
        c1 = make_client(h.broker.socket_path, ws, server_id="mock-a")
        await c1.start()
        c2 = make_client(h.broker.socket_path, ws, server_id="mock-a")
        try:
            srv = h.broker.servers["mock-a"]
            pid = srv.proc.pid
            await c1.shutdown()
            await detached(h.broker, "mock-a")
            h.broker._reap_idle_servers()  # the first tick without clients starts the idle clock
            assert srv.idle_since is not None and srv.serving
            await c2.start()
            backdate_idle(h.broker, srv)  # even an expired stamp is cleared, not acted on, once a client is back
            h.broker._reap_idle_servers()
            assert srv.idle_since is None and not h.broker._stopping
            assert h.broker.servers.get("mock-a") is srv and srv.serving
            assert srv.proc.pid == pid and srv.proc.returncode is None
            assert c2.is_running
        finally:
            await asyncio.gather(c1.shutdown(), c2.shutdown(), return_exceptions=True)


@pytest.mark.asyncio
async def test_attach_after_an_idle_reap_spawns_a_fresh_server(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    doc = ws / "a.py"
    doc.write_text("a = 1\n", encoding="utf-8")
    async with running_broker(tmp_path) as h:
        first = make_client(h.broker.socket_path, ws, server_id="mock-a", script="errors")
        await first.start()
        fresh = make_client(h.broker.socket_path, ws, server_id="mock-a", script="errors")
        try:
            old = h.broker.servers["mock-a"]
            await first.shutdown()
            await detached(h.broker, "mock-a")
            backdate_idle(h.broker, old)
            h.broker._reap_idle_servers()
            await asyncio.gather(*h.broker._stopping)
            assert old.proc.returncode is not None
            await fresh.start()
            new = h.broker.servers["mock-a"]
            assert new is not old and new.proc.pid != old.proc.pid and new.serving
            v = await fresh.open_file(str(doc), language_id="python")
            assert await fresh.wait_for_diagnostics(str(doc), v, timeout=10)
            assert fresh.diagnostics_for(str(doc))
        finally:
            await asyncio.gather(first.shutdown(), fresh.shutdown(), return_exceptions=True)


@pytest.mark.asyncio
async def test_attach_while_an_idle_server_is_stopping_gets_a_fresh_server(tmp_path: Path) -> None:
    """The reaper claims the server synchronously, so an attach racing the stop never reuses it."""
    ws = tmp_path / "ws"
    ws.mkdir()
    async with running_broker(tmp_path, idle_timeout=600.0) as h:
        first = make_client(h.broker.socket_path, ws, server_id="mock-a")
        await first.start()
        old = h.broker.servers["mock-a"]
        await first.shutdown()
        await detached(h.broker, "mock-a")
        backdate_idle(h.broker, old)
        h.broker._reap_idle_servers()
        assert old.stopping and "mock-a" not in h.broker.servers
        assert h.broker._stopping, "the stop should still be in flight"
        fresh = make_client(h.broker.socket_path, ws, server_id="mock-a")
        try:
            await fresh.start()
            new = h.broker.servers["mock-a"]
            assert new is not old and new.proc.pid != old.proc.pid
            assert fresh.is_running
            await assert_eventually(lambda: old.proc.returncode is not None, "stopping server was never reaped")
            assert new.proc.returncode is None
        finally:
            await fresh.shutdown()


@pytest.mark.asyncio
async def test_an_idle_reap_stops_the_server_with_the_lsp_shutdown_handshake(tmp_path: Path) -> None:
    """A reaped server gets ``shutdown`` + ``exit`` and exits on its own, not by SIGTERM."""
    ws = tmp_path / "ws"
    ws.mkdir()
    log = tmp_path / "events.jsonl"
    async with running_broker(tmp_path, idle_timeout=600.0) as h:
        c = make_client(h.broker.socket_path, ws, server_id="mock-a", log=log)
        await c.start()
        srv = h.broker.servers["mock-a"]
        await c.shutdown()
        await detached(h.broker, "mock-a")
        backdate_idle(h.broker, srv)
        h.broker._reap_idle_servers()
        await asyncio.gather(*h.broker._stopping)
        assert [e["method"] for e in read_events(log) if e["method"] in {"shutdown", "exit"}] == ["shutdown", "exit"]
        assert srv.proc.returncode == 0  # exited after `exit`; SIGTERM would leave -15
        assert srv.dead
        assert "server exited" not in h.broker.last_error  # an intended stop is not reported as a crash


_HUNG_SERVER = (
    "import signal, time\n"
    "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"  # only SIGKILL ends it
    "time.sleep(120)\n"  # never reads stdin, never answers
)


@pytest.mark.asyncio
@pytest.mark.parametrize("wedge", ["full_stdin", "write_lock_held"])
async def test_stop_of_a_hung_server_is_bounded(tmp_path: Path, monkeypatch, wedge: str) -> None:
    """The shutdown/exit writes wait on ``write_lock`` and ``stdin.drain()``; a server that never reads
    its stdin, or a writer stuck holding the lock, must not keep the stop from reaching SIGKILL."""
    from agent.lsp import broker as broker_mod

    grace = 0.3
    monkeypatch.setattr(broker_mod, "SHUTDOWN_GRACE", grace)
    broker = LSPBroker(socket_path=tmp_path / "broker.sock", state_path=tmp_path / "state.json")
    srv = await broker._spawn_server(
        "hung", {"command": [sys.executable, "-c", _HUNG_SERVER], "cwd": str(tmp_path)}
    )
    assert srv is not None
    try:
        await asyncio.sleep(0.2)  # let it install the SIGTERM handler
        if wedge == "full_stdin":
            assert srv.proc.stdin is not None
            srv.proc.stdin.write(b"x" * (4 << 20))  # far past the pipe buffer: drain() now blocks
        else:
            await srv.write_lock.acquire()  # a writer that never lets go
        started = time.monotonic()
        # The outer bound only turns a regression into a failure instead of a hung test run.
        await asyncio.wait_for(broker._stop_server(srv), timeout=10)
        elapsed = time.monotonic() - started
        assert srv.dead
        assert srv.proc.returncode == -9  # SIGTERM is ignored, so only the SIGKILL path ends it
        assert elapsed < 3 * grace + 1.0  # handshake + SIGTERM wait + SIGKILL wait, plus slack
    finally:
        if srv.proc.returncode is None:
            srv.proc.kill()
            await srv.proc.wait()


@pytest.mark.asyncio
@pytest.mark.parametrize("interrupt", ["unexpected_error", "cancelled"])
async def test_stop_always_reaches_the_kill(tmp_path: Path, monkeypatch, interrupt: str) -> None:
    """Neither an unexpected handshake error nor cancelling the stop task may skip the kill."""
    from agent.lsp import broker as broker_mod

    monkeypatch.setattr(broker_mod, "SHUTDOWN_GRACE", 0.3)
    broker = LSPBroker(socket_path=tmp_path / "broker.sock", state_path=tmp_path / "state.json")
    srv = await broker._spawn_server(
        "hung", {"command": [sys.executable, "-c", _HUNG_SERVER], "cwd": str(tmp_path)}
    )
    assert srv is not None
    try:
        await asyncio.sleep(0.2)  # let it install the SIGTERM handler
        if interrupt == "unexpected_error":
            async def boom(*_args, **_kwargs):
                raise RuntimeError("unexpected")

            monkeypatch.setattr(broker, "_send_upstream", boom)
            with pytest.raises(RuntimeError):
                await asyncio.wait_for(broker._stop_server(srv), timeout=10)
        else:
            task = asyncio.create_task(broker._stop_server(srv))
            await asyncio.sleep(0.1)  # inside the handshake, waiting for a shutdown reply that never comes
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(task, timeout=10)
        assert srv.dead
        assert srv.proc.returncode == -9
    finally:
        if srv.proc.returncode is None:
            srv.proc.kill()
            await srv.proc.wait()


def test_document_pruning_forgets_only_disconnected_holders(tmp_path: Path) -> None:
    """One pruning policy for crash and reap: holders no longer in ``clients`` are dropped, a closing
    holder (``_disconnect`` not run yet) is kept, and a document nobody holds is forgotten."""
    from agent.lsp.broker import ClientConn, Document

    broker = LSPBroker(socket_path=tmp_path / "broker.sock", state_path=tmp_path / "state.json")
    live, closing = (ClientConn(cid=i, reader=None, writer=None) for i in (1, 2))  # type: ignore[arg-type]
    closing.closed = True
    broker.clients = {1: live, 2: closing}
    broker.documents = {"file:///shared": Document("file:///shared", clients={1, 2, 3}),
                        "file:///closing": Document("file:///closing", clients={2, 3}),
                        "file:///orphan": Document("file:///orphan", clients={3})}
    broker._prune_documents()
    assert {uri: doc.clients for uri, doc in broker.documents.items()} == {
        "file:///shared": {1, 2}, "file:///closing": {2}}


@pytest.mark.asyncio
async def test_closing_holder_survives_another_servers_reap_and_still_sends_did_close(tmp_path: Path) -> None:
    """A client whose connection is closing but not yet disconnected keeps its documents through a
    prune triggered by another server's reap, so its ``_disconnect`` still sends didClose upstream."""
    ws = tmp_path / "ws"
    ws.mkdir()
    doc = ws / "a.py"
    doc.write_text("a = 1\n", encoding="utf-8")
    uri = file_uri(str(doc))
    log = tmp_path / "events.jsonl"
    async with running_broker(tmp_path) as h:
        ca = make_client(h.broker.socket_path, ws, server_id="mock-a", log=log)
        cb = make_client(h.broker.socket_path, ws, server_id="mock-b")
        await asyncio.gather(ca.start(), cb.start())
        try:
            await ca.open_file(str(doc), language_id="python")
            await assert_eventually(lambda: uri in h.broker.documents, "broker never recorded the didOpen")
            conn_a = next(c for c in h.broker.clients.values() if c.server_id == "mock-a")
            srv_b = h.broker.servers["mock-b"]
            await cb.shutdown()
            await detached(h.broker, "mock-b")
            # A's connection is closing (as _close_conn leaves it) but _disconnect has not run yet.
            conn_a.closed = True
            backdate_idle(h.broker, srv_b)
            h.broker._reap_idle_servers()  # prunes documents synchronously
            assert h.broker.documents[uri].clients == {conn_a.cid}
            await asyncio.gather(*h.broker._stopping)
            await h.broker._disconnect(conn_a)
            assert uri not in h.broker.documents
            await assert_eventually(
                lambda: any(e["method"] == "textDocument/didClose" and e["uri"] == uri for e in read_events(log)),
                "the closing client's _disconnect never sent didClose",
            )
        finally:
            await asyncio.gather(ca.shutdown(), cb.shutdown(), return_exceptions=True)


@pytest.mark.asyncio
async def test_closing_holder_of_a_crashed_server_releases_its_documents(tmp_path: Path) -> None:
    """A closing client whose server dies before its ``_disconnect`` runs must still release its
    documents, or the respawned server never receives the next client's didOpen of that URI."""
    ws = tmp_path / "ws"
    ws.mkdir()
    doc = ws / "a.py"
    doc.write_text("a = 1\n", encoding="utf-8")
    uri = file_uri(str(doc))
    log = tmp_path / "events.jsonl"

    def did_opens() -> int:
        return sum(1 for e in read_events(log) if e["method"] == "textDocument/didOpen" and e["uri"] == uri)

    async with running_broker(tmp_path) as h:
        ca = make_client(h.broker.socket_path, ws, server_id="mock-a", log=log)
        cb = make_client(h.broker.socket_path, ws, server_id="mock-a", log=log)
        await ca.start()
        try:
            await ca.open_file(str(doc), language_id="python")
            await assert_eventually(lambda: did_opens() == 1, "the first server never got the didOpen")
            conn_a = next(iter(h.broker.clients.values()))
            srv = h.broker.servers["mock-a"]
            conn_a.closed = True  # closing, as _close_conn leaves it; _disconnect has not run yet
            srv.proc.kill()
            await assert_eventually(lambda: "mock-a" not in h.broker.servers, "the dead server was never dropped")
            await h.broker._disconnect(conn_a)  # runs after the dead server's entry is gone
            assert uri not in h.broker.documents
            await cb.start()
            assert h.broker.servers["mock-a"] is not srv
            await cb.open_file(str(doc), language_id="python")
            await assert_eventually(lambda: did_opens() == 2, "the respawned server never got the didOpen")
        finally:
            await asyncio.gather(ca.shutdown(), cb.shutdown(), return_exceptions=True)


@pytest.mark.asyncio
async def test_crashed_server_is_reported_reaped_and_respawned(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    async with running_broker(tmp_path) as h:
        crash = make_client(h.broker.socket_path, ws, script="crash")
        start = asyncio.create_task(crash.start())
        assert await wait_until(lambda: bool(h.broker.servers), 10), "broker never spawned the crashing server"
        srv = next(iter(h.broker.servers.values()))
        crashed_pid = srv.proc.pid
        with contextlib.suppress(Exception):
            await asyncio.wait_for(start, timeout=15)
        await assert_eventually(lambda: not crash.is_running, "client never noticed the crashed server")
        assert crash.state == "error"
        await assert_eventually(lambda: not h.broker.servers, "broker kept the dead server entry")
        assert srv.proc.returncode is not None  # reaped: no zombie
        assert "server exited" in h.broker.last_error

        fresh = make_client(h.broker.socket_path, ws)
        await fresh.start()
        try:
            assert len(h.broker.servers) == 1
            new = next(iter(h.broker.servers.values()))
            assert new.proc.pid != crashed_pid
            assert fresh.is_running
        finally:
            await fresh.shutdown()


# ---- trust, permissions, state file ---------------------------------------


@pytest.mark.asyncio
async def test_attach_refuses_untrusted_non_safe_server(tmp_path: Path) -> None:
    async with running_broker(tmp_path) as h:
        reader, writer = await asyncio.open_unix_connection(str(h.broker.socket_path))
        try:
            writer.write(encode_message(make_request(1, "hermes/attach", {
                "server_id": "gopls", "command": [sys.executable, MOCK_SERVER],
                "workspace_root": str(tmp_path), "trusted": False,
            })))
            await writer.drain()
            reply = await asyncio.wait_for(read_message(reader), timeout=10)
        finally:
            writer.close()
        assert reply is not None and reply["error"]["code"] == -32001
        assert h.broker.servers == {}


@pytest.mark.asyncio
async def test_untrusted_roots_never_share_a_process_spawned_for_a_trusted_root(tmp_path: Path, monkeypatch) -> None:
    """A process keeps the trust it was spawned with (ty: ``untrustedWorkspace``), so the broker
    keys processes by trust: untrusted attaches get their own process and share only with each other."""
    import agent.lsp.broker as broker_mod

    monkeypatch.setattr(broker_mod, "UNTRUSTED_SAFE_SERVERS", frozenset({"mock-safe"}))
    trusted_ws, untrusted1, untrusted2 = tmp_path / "trusted", tmp_path / "u1", tmp_path / "u2"
    for ws in (trusted_ws, untrusted1, untrusted2):
        ws.mkdir()
    async with running_broker(tmp_path) as h:
        sock = h.broker.socket_path
        ct = make_client(sock, trusted_ws, server_id="mock-safe")
        cu1 = make_client(sock, untrusted1, server_id="mock-safe", trusted=False)
        cu2 = make_client(sock, untrusted2, server_id="mock-safe", trusted=False)
        await ct.start()
        try:
            await asyncio.gather(cu1.start(), cu2.start())
            assert ct.is_running and cu1.is_running and cu2.is_running
            assert set(h.broker.servers) == {"mock-safe", "mock-safe#untrusted"}
            trusted_srv = h.broker.servers["mock-safe"]
            untrusted_srv = h.broker.servers["mock-safe#untrusted"]
            assert trusted_srv.proc.pid != untrusted_srv.proc.pid
            assert sorted(trusted_srv.folders) == [str(trusted_ws)]
            assert sorted(untrusted_srv.folders) == sorted([str(untrusted1), str(untrusted2)])
            server_ids = {c["server_id"] for c in h.broker.snapshot()["clients"]}
            assert server_ids == {"mock-safe", "mock-safe#untrusted"}
        finally:
            await asyncio.gather(ct.shutdown(), cu1.shutdown(), cu2.shutdown())


@pytest.mark.asyncio
async def test_socket_is_private_to_the_owner(tmp_path: Path) -> None:
    async with running_broker(tmp_path) as h:
        sock = h.broker.socket_path
        assert stat.S_IMODE(os.stat(sock).st_mode) == 0o600
        assert stat.S_IMODE(os.stat(sock.parent).st_mode) == 0o700


@pytest.mark.asyncio
async def test_state_file_is_written_atomically_next_to_the_socket(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    doc = ws / "a.py"
    doc.write_text("x = 1\n", encoding="utf-8")
    async with running_broker(tmp_path) as h:
        c = make_client(h.broker.socket_path, ws, script="errors")
        await c.start()
        try:
            await c.open_file(str(doc), language_id="python")
            state_file = h.broker.state_path
            await assert_eventually(lambda: read_state(state_file) is not None, "state file never appeared")
            state = read_state(state_file)
            assert state is not None
            assert state["broker_pid"] == os.getpid()
            assert state["socket"] == str(h.broker.socket_path)
            assert len(state["clients"]) == 1
            assert state["servers"][0]["pid"] > 0 and state["servers"][0]["rss_kb"] > 0
            assert file_uri(str(doc)) in state["documents"]
            assert state["last_error"] == ""
        finally:
            await c.shutdown()
