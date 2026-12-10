"""A server install inside ``build_spawn`` must not freeze the LSP event loop."""
from __future__ import annotations

import asyncio
import threading
import time

from agent.lsp import manager
from agent.lsp.manager import LSPService
from agent.lsp.servers import ServerDef


def test_build_spawn_runs_off_the_lsp_event_loop(monkeypatch):
    """A blocking build_spawn (an install subprocess) runs in a worker thread, so a concurrent
    coroutine on the same loop finishes while it is still blocked."""
    service = LSPService(enabled=False, wait_mode="document", wait_timeout=0.1,
                         install_strategy="manual", idle_timeout=0)
    monkeypatch.setattr(manager.eventlog, "log_server_unavailable", lambda *_a, **_k: None)
    spawn_threads: list = []
    build_done = threading.Event()

    def slow_build_spawn(_root, _ctx):  # returns None: no binary
        spawn_threads.append(threading.current_thread())
        time.sleep(0.5)  # stands in for install.try_install -> subprocess.run
        build_done.set()

    server = ServerDef("fake", (".py",), resolve_root=lambda _fp, ws: ws, build_spawn=slow_build_spawn)

    async def main():
        loop_thread = threading.current_thread()
        spawn = asyncio.create_task(service._spawn_client(server, "/repo", True))
        await asyncio.sleep(0.05)
        started = time.monotonic()
        await asyncio.sleep(0)  # trivial work on the same loop
        ticked_while_blocked = not build_done.is_set()
        latency = time.monotonic() - started
        assert await spawn is None
        return loop_thread, ticked_while_blocked, latency

    loop_thread, ticked_while_blocked, latency = asyncio.run(main())
    assert spawn_threads and spawn_threads[0] is not loop_thread
    assert ticked_while_blocked, "the loop was blocked until build_spawn returned"
    assert latency < 0.25
