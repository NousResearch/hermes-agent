"""An s6-supervised gateway restarts off a dependency generation a rebuild superseded (#137116).

A gateway in the container's s6 slot leases its boot generation for life, so every rebuild after
boot left one the collector could never reclaim. It now restarts, with the service-restart code s6
relaunches on, once it pins a superseded generation and nothing is live; never mid-turn.
"""

import asyncio
from types import SimpleNamespace

import pytest

from gateway import dependency_generation_exit as dge
from gateway.restart import GATEWAY_SERVICE_RESTART_EXIT_CODE
from hermes_cli.runtime_state import collect_generations
from tests._fixtures.dependency_generations import make_generations, read_line, select, spawn_reader, stop_reader

GATEWAY = '''
import asyncio, logging
from gateway.dependency_generation_exit import dependency_generation_watcher

class Report(logging.Handler):
    def emit(self, record):
        if "waits" in record.getMessage():
            say("held: " + record.getMessage())

log = logging.getLogger("gateway.run")
log.setLevel(logging.INFO)
log.addHandler(Report())

class Runner:  # the attributes the watcher drives on a GatewayRunner
    _running, _draining, _exit_code = True, False, None
    session_runtime_descriptor = type("D", (), {"update": lambda self, **kw: None})()
    async def stop(self):
        self._running = False

live = {"work": "agent work in flight"}

async def main():
    runner = Runner()
    watcher = asyncio.create_task(dependency_generation_watcher(
        runner, project_root=Path(sys.argv[1]), poll_s=0.05, blocker_fn=lambda r: live["work"]))
    say("ready")
    await asyncio.to_thread(sys.stdin.readline)
    live["work"] = None  # the turn finished
    await watcher
    await runner._dependency_generation_stop
    say(f"stopped {runner._exit_code}")

asyncio.run(main())
'''


def test_s6_gateway_restarts_off_a_superseded_generation_only_after_the_turn(tmp_path, monkeypatch):
    repo = tmp_path / "repo"
    repo.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "home"))
    environments = make_generations(repo, "first", "second")
    select(repo, "first")
    gateway = spawn_reader(repo, GATEWAY, home=tmp_path)
    try:
        assert read_line(gateway) == "ready"
        select(repo, "second")
        held = read_line(gateway)
        assert "agent work in flight" in held, held
        leased: list = []
        collect_generations(repo, min_age_seconds=0, leased_generations=leased)
        assert [g.name for g in leased] == ["first"], "a live turn keeps the gateway, and its generation"
        gateway.stdin.write("turn done\n")
        gateway.stdin.flush()
        assert read_line(gateway) == f"stopped {GATEWAY_SERVICE_RESTART_EXIT_CODE}"
        assert gateway.wait(timeout=30) == 0
    finally:
        stop_reader(gateway)
    assert [g.name for g in collect_generations(repo, min_age_seconds=0)] == ["first"]
    assert (environments / "second").is_dir()


def test_only_an_s6_slot_arms_the_watcher(monkeypatch):
    spawned = []
    runner = SimpleNamespace(_spawn_supervised=lambda factory, name: spawned.append(name))
    monkeypatch.delenv("HERMES_S6_SUPERVISED_CHILD", raising=False)
    assert dge.arm_dependency_generation_watcher(runner) is False  # foreground, systemd, launchd, Desktop
    monkeypatch.setenv("HERMES_S6_SUPERVISED_CHILD", "1")
    assert dge.arm_dependency_generation_watcher(runner) is True
    assert spawned == ["dependency_generation_watcher"]


def test_an_attached_client_or_an_unreadable_probe_keeps_the_gateway():
    assert dge.restart_blocker(SimpleNamespace(_idle_exit_clients=1)) == "1 client(s) attached"
    # No ticket store, no work counters: every probe that cannot answer is a reason to stay.
    assert dge.restart_blocker(SimpleNamespace(_idle_exit_clients=0)).startswith("probe failed")

    stops = []

    class Runner:
        _running, _draining = True, False

        async def stop(self):
            stops.append(1)

    asyncio.run(dge.dependency_generation_watcher(
        Runner(), poll_s=0, reason_fn=lambda root: "pinned", blocker_fn=lambda runner: "client attaching",
        max_polls=4))
    assert stops == []


def test_a_browser_or_webapp_session_socket_holds_the_gateway():
    """Browser, Webapp and mobile sockets reach the dashboard app without a native grant; each still
    counts while it is open, and stops counting when it closes."""
    from gateway.run_api import GatewayRuntimeAPI

    runner = SimpleNamespace(_draining=False, session_runtime_descriptor={"state": "ready"})
    seen = []

    async def dashboard_app(scope, receive, send):
        await send({"type": "websocket.accept"})
        seen.append(dge.restart_blocker(runner))

    async def receive():
        return {"type": "websocket.connect"}

    async def send(message):
        pass

    scope = {"type": "websocket", "path": "/api/ws", "headers": [(b"origin", b"http://localhost")],
             "query_string": b"", "client": ("127.0.0.1", 12345), "scheme": "ws"}
    asyncio.run(GatewayRuntimeAPI(dashboard_app, runner, SimpleNamespace(state=SimpleNamespace()))(scope, receive, send))
    assert seen == ["1 WebSocket(s) open"]
    assert runner._live_websockets == 0


@pytest.mark.platforms("posix")
def test_a_terminal_in_the_mounted_dashboard_holds_the_gateway():
    """The gateway serves the dashboard and Webapp, whose terminals outlive their sockets for a
    reattach: a retained one is still running the user's shell, so it holds the restart."""
    from hermes_cli import web_server
    from hermes_cli.pty_bridge import PtyBridge
    from hermes_cli.pty_session import PtySessionRegistry

    registry = PtySessionRegistry(ttl=60, max_sessions=2, buffer_cap=1024, read_timeout=0.2)
    web_server.app.state._host_terminal_registries = [registry]

    async def retained_shell():
        await registry.attach_or_spawn("webapp-tab", spawn=lambda: PtyBridge.spawn(["sleep", "600"]))
        try:
            return dge._dashboard_mount_busy()
        finally:
            await registry.close_all()

    try:
        assert asyncio.run(retained_shell()) == "host terminal open"
        assert dge._dashboard_mount_busy() is None
    finally:
        del web_server.app.state._host_terminal_registries


@pytest.mark.parametrize("path", ["/api/pty", "/api/host-terminal", "/api/console"])
def test_a_terminal_or_console_request_holds_the_gateway_from_the_moment_it_arrives(path):
    """A terminal request resolving its command (before any spawn or registry entry), a legacy PTY
    that never enters a registry, a console: each counts for as long as its socket is in flight."""
    from gateway.run_api import GatewayRuntimeAPI

    runner = SimpleNamespace(_draining=False, session_runtime_descriptor={"state": "ready"})

    async def scenario():
        resolving, resume = asyncio.Event(), asyncio.Event()

        async def handler(scope, receive, send):  # paused where pty_ws resolves its argv
            resolving.set()
            await resume.wait()

        async def receive():
            return {"type": "websocket.connect"}

        async def send(message):
            pass

        scope = {"type": "websocket", "path": path, "headers": [], "query_string": b"",
                 "client": ("127.0.0.1", 12345), "scheme": "ws"}
        request = asyncio.create_task(GatewayRuntimeAPI(handler, runner, SimpleNamespace(state=SimpleNamespace()))(
            scope, receive, send))
        await resolving.wait()
        held = dge.restart_blocker(runner)
        resume.set()
        await request
        return held

    assert asyncio.run(scenario()) == "1 WebSocket(s) open"
    assert runner._live_websockets == 0


def test_unadmitted_input_a_live_api_worker_or_a_lifted_pin_keeps_the_gateway():
    """A message an adapter buffered but no turn admitted yet, and an API worker thread still running
    after its HTTP client left, are dropped by a stop; and a pin that lifted during the idle check
    (an update or publication now owns the install) must not be acted on."""
    batch = SimpleNamespace(source=None)

    def runner(*, workers=0, batches=None):
        return SimpleNamespace(_running=True, _draining=False, _active_work_count=lambda: 0,
                               _active_api_worker_count=lambda: workers,
                               adapters={"simplex": SimpleNamespace(_pending_text_batches=batches or {})})

    assert dge.restart_blocker(runner(workers=1)) == "agent work in flight"
    assert dge.restart_blocker(runner(batches={"chat": batch})) == "message waiting for a turn"

    # An adapter's own buffer (a Telegram album waiting for its delayed flush) holds it too.
    from plugins.platforms.telegram.telegram_held_inbound import TelegramHeldInboundMixin

    class AlbumAdapter(TelegramHeldInboundMixin):
        _media_group_tasks = _pending_photo_batches = _pending_photo_batch_tasks = {}
        _held_inbound_events: list = []

        def __init__(self):
            self._media_group_events = {"album-1": batch}

    album = runner()
    album.adapters["telegram"] = AlbumAdapter()
    assert dge.restart_blocker(album) == "message waiting for a turn"
    album.adapters["telegram"]._media_group_events.clear()
    assert dge.any_buffered_input(album) is False

    stops = []

    class Runner:
        _running, _draining = True, False
        session_runtime_descriptor = SimpleNamespace(update=lambda **kw: None)

        async def stop(self):
            stops.append(1)

    readings = iter(["pinned", "pinned"])
    gateway = Runner()
    asyncio.run(dge.dependency_generation_watcher(
        gateway, poll_s=0, reason_fn=lambda root: next(readings, None), blocker_fn=lambda runner: None,
        max_polls=3))
    assert not hasattr(gateway, "_dependency_generation_stop") and stops == [], "no restart off a stale reading"


def test_pending_gateway_approval_blocks_dependency_generation_restart(monkeypatch):
    from approval import gate

    runner = SimpleNamespace(
        _running=True, _draining=False,
        _active_work_count=lambda: 0, _active_api_worker_count=lambda: 0,
        _scale_to_zero_has_live_background_work=lambda: False, adapters={})
    for fn in ("_attaching", "any_buffered_input", "background_units", "_dashboard_mount_busy",
               "_cron_running", "_ledger_busy", "_profile_start_busy", "_store_gates_busy"):
        monkeypatch.setattr(dge, fn, lambda *a, **kw: None)
    monkeypatch.setattr(dge, "_served_homes", lambda r: ())
    monkeypatch.setattr(gate, "_gateway_queues", {})
    assert dge._approval_pending() is None
    assert dge.restart_blocker(runner) is None
    from approval.gateway_wait import _ApprovalEntry
    suggestion = _ApprovalEntry({"kind": "schedule", "pattern_key": "cron_create"})
    monkeypatch.setitem(gate._gateway_queues, "s6-test", [suggestion])
    assert dge._approval_pending() is None
    gate._gateway_queues["s6-test"].append(_ApprovalEntry({"command": "example"}))
    assert dge._approval_pending() == "approval pending"
    assert dge.restart_blocker(runner) == "approval pending"
