"""The s6-supervised dashboard lets go of a dependency generation a rebuild superseded (#137116).

The container dashboard boots once and leases its generation for life, so every plugin install or
lazy extra after boot left a 1.5-2 GB generation the collector could never reclaim. A supervised
dashboard now retires once it pins a superseded generation and nothing a user has open lives in it;
s6 restarts it on the selection, and the restarted dashboard reclaims the old generation.

Real processes and real leases: each dashboard below boots on the install's selected generation
the way ``hermes_bootstrap`` does and runs the real watchdog, observer and retirement fence.
"""

import logging
import os
import time

import pytest

from hermes_cli.runtime_state import collect_generations
from tests._fixtures.dependency_generations import make_generations, read_line, select, spawn_reader, stop_reader
from tests.waiting import wait_until

DASHBOARD = '''
import logging, types
import tui_gateway.server as gateway
from hermes_cli.web_server_generation_exit import start_generation_watchdog

class Report(logging.Handler):
    def emit(self, record):
        say("held: " + record.getMessage())

log = logging.getLogger("hermes_cli.web_server_generation_exit")
log.setLevel(logging.INFO)
log.addHandler(Report())
import asyncio, threading
from hermes_cli.pty_bridge import PtyBridge
from hermes_cli.web_server_chat import PTY_REGISTRY

loop = asyncio.new_event_loop()  # the dashboard's serving loop owns the PTY registry
threading.Thread(target=loop.run_forever, daemon=True).start()
if sys.argv[2:] == ["chat-session"]:
    gateway._sessions["browser-chat"] = {}  # an attached in-process chat session (an idle one)
elif sys.argv[2:] == ["chat-terminal"]:  # a real chat terminal: a child process behind a PTY
    asyncio.run_coroutine_threadsafe(PTY_REGISTRY.attach_or_spawn(
        "browser-tab", spawn=lambda: PtyBridge.spawn(["sleep", "600"])), loop).result(30)
server = types.SimpleNamespace(should_exit=False)  # what uvicorn reads; True ends its main loop
watchdog = start_generation_watchdog(server, project_root=Path(sys.argv[1]), poll_s=0.05)
say("ready")
for command in sys.stdin:  # the user closed the chat
    with gateway._sessions_lock:
        gateway._sessions.clear()
    asyncio.run_coroutine_threadsafe(PTY_REGISTRY.close_all(), loop).result(30)
    watchdog.join(60)
    say("retired" if server.should_exit else "stayed")
'''


def _spawn(repo, home, *args):
    child = spawn_reader(repo, DASHBOARD, home=home, args=args)
    assert read_line(child) == "ready"
    return child


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("open_chat", ["chat-session", "chat-terminal"])
def test_supervised_dashboard_retires_off_a_superseded_generation_once_the_chat_closes(tmp_path, monkeypatch, open_chat):
    repo = tmp_path / "repo"
    repo.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "home"))
    environments = make_generations(repo, "first", "second")
    first = environments / "first"
    # Built two days ago: the restarted dashboard's collector keeps day-young generations.
    two_days_ago = time.time() - 2 * 86400
    os.utime(first / ".lease-managed", (two_days_ago, two_days_ago))
    select(repo, "first")
    dashboard = _spawn(repo, tmp_path, open_chat)
    restarted = None
    try:
        select(repo, "second")  # a plugin install published a new generation
        held = read_line(dashboard)
        assert held.startswith("held:") and open_chat.replace("-", " ") in held, held
        leased: list = []
        assert collect_generations(repo, min_age_seconds=0, leased_generations=leased) == []
        assert [g.name for g in leased] == ["first"], "an open chat keeps the dashboard, and its generation"

        dashboard.stdin.write("chat closed\n")
        dashboard.stdin.flush()
        assert read_line(dashboard) == "retired"
        dashboard.stdin.close()
        assert dashboard.wait(timeout=30) == 0

        restarted = _spawn(repo, tmp_path)  # s6 starts it again: it boots on the selection
        wait_until(lambda: not first.exists(), timeout=60, what="the restarted dashboard to reclaim 'first'")
        assert (environments / "second").is_dir()
    finally:
        for child in (dashboard, restarted):
            if child is not None:
                stop_reader(child)


def test_dashboard_on_the_selection_never_retires(tmp_path, monkeypatch, caplog):
    from types import SimpleNamespace

    from hermes_cli.web_server_generation_exit import GenerationObserver, start_generation_watchdog

    caplog.set_level(logging.INFO)
    collected = []
    observer = GenerationObserver(tmp_path, reason=lambda root: None, sessions=lambda: "",
                                  collect=collected.append)
    server = SimpleNamespace(should_exit=False)
    start_generation_watchdog(server, project_root=tmp_path, observe=observer, poll_s=0, max_polls=5).join(30)
    assert server.should_exit is False
    assert collected == [tmp_path], "the current dashboard collects once, then waits out the interval"
    # An unreadable session table is never read as "nothing open".
    held = GenerationObserver(tmp_path, reason=lambda root: "pinned", sessions=lambda: None, collect=collected.append)
    assert held() is None


@pytest.fixture
def fence(monkeypatch):
    """A fresh retirement fence everywhere the process reads it (committing one closes admission for good)."""
    from hermes_cli import backend_retirement
    from hermes_cli.web_routers import chat_ws

    fresh = backend_retirement.RetirementFence()
    monkeypatch.setattr(backend_retirement, "retirement", fresh)
    monkeypatch.setattr(chat_ws, "retirement", fresh)
    return fresh


@pytest.fixture
def serving_loop():
    import asyncio
    import threading

    from hermes_cli.web_server_chat import PTY_REGISTRY

    # A serving dashboard's registry takes spawns; an earlier app lifespan in this process left it closed.
    PTY_REGISTRY.reopen()
    loop = asyncio.new_event_loop()
    thread = threading.Thread(target=loop.run_forever, daemon=True)
    thread.start()
    yield loop
    asyncio.run_coroutine_threadsafe(PTY_REGISTRY.close_all(), loop).result(30)
    PTY_REGISTRY.reopen()
    loop.call_soon_threadsafe(loop.stop)
    thread.join(10)
    loop.close()


def _retire_once(tmp_path, fence, *, prepare_hook=None):
    from types import SimpleNamespace

    from hermes_cli.web_server_generation_exit import GenerationObserver, start_generation_watchdog

    if prepare_hook is not None:
        prepare = fence.prepare

        def hooked_prepare():
            prepare_hook()
            return prepare()
        fence.prepare = hooked_prepare
    server = SimpleNamespace(should_exit=False)
    observer = GenerationObserver(tmp_path, reason=lambda root: "superseded", collect=lambda root: None)
    try:
        start_generation_watchdog(server, project_root=tmp_path, observe=observer, fence=fence, poll_s=0,
                                  max_polls=2).join(30)
    finally:
        vars(fence).pop("prepare", None)
    return server.should_exit


@pytest.mark.platforms("posix")
def test_a_terminal_opened_just_before_the_exit_cancels_it_or_is_refused(tmp_path, fence, serving_loop):
    """No terminal starts between the last session check and the exit: one that registers before
    admission freezes cancels the retirement; one that tries to start while it is frozen is refused."""
    import asyncio

    from hermes_cli import web_server_idle_proof
    from hermes_cli.pty_bridge import PtyBridge
    from hermes_cli.pty_session import RegistryFull
    from hermes_cli.web_server_chat import PTY_REGISTRY

    def open_terminal(key):
        return asyncio.run_coroutine_threadsafe(PTY_REGISTRY.attach_or_spawn(
            key, spawn=lambda: PtyBridge.spawn(["sleep", "600"])), serving_loop).result(30)

    # Registered after the observer's check, before the fence freezes admission: the frozen re-check sees it.
    assert _retire_once(tmp_path, fence, prepare_hook=lambda: open_terminal("late-tab")) is False
    assert PTY_REGISTRY.open_count() == 1
    assert fence.acquire(), "a cancelled retirement reopens admission"
    fence.release()
    asyncio.run_coroutine_threadsafe(PTY_REGISTRY.close_all(), serving_loop).result(30)
    PTY_REGISTRY.reopen()

    # Started while the fence is proving the backend idle: refused, and the retirement kills nothing.
    refused = []
    real_proof = web_server_idle_proof.idle_proof

    def proof_racing_a_terminal(*args, **kwargs):
        try:
            open_terminal("racing-tab")
        except RegistryFull as exc:
            refused.append(str(exc))
        return real_proof(*args, **kwargs)

    web_server_idle_proof.idle_proof = proof_racing_a_terminal
    try:
        assert _retire_once(tmp_path, fence) is True
    finally:
        web_server_idle_proof.idle_proof = real_proof
    assert refused and "restarting" in refused[0]
    assert PTY_REGISTRY.open_count() == 0


def test_a_running_console_command_holds_the_dashboard_and_a_new_one_is_refused(tmp_path, fence, monkeypatch):
    import threading

    from starlette.testclient import TestClient

    from hermes_cli import web_server
    from hermes_cli.console_engine import ConsoleResult, HermesConsoleEngine

    started, release = threading.Event(), threading.Event()

    def execute(self, line, *, confirmed=False):
        started.set()
        assert release.wait(30)
        return ConsoleResult("ok", output="finished", command=line)

    monkeypatch.setattr(HermesConsoleEngine, "execute", execute)
    monkeypatch.setattr(web_server.app.state, "auth_required", False, raising=False)
    monkeypatch.setattr(web_server.app.state, "bound_host", None, raising=False)
    client = TestClient(web_server.app)
    try:
        with client.websocket_connect("/api/console?token=" + web_server._SESSION_TOKEN) as ws:
            assert ws.receive_json()["type"] == "ready"
            ws.send_json({"type": "input", "line": "status"})
            assert started.wait(10)
            assert _retire_once(tmp_path, fence) is False, "a command mid-run is work"
            release.set()
            wait_until(lambda: fence.active_count() == 0, timeout=30, what="the command to finish")
        assert _retire_once(tmp_path, fence) is True
        with client.websocket_connect("/api/console?token=" + web_server._SESSION_TOKEN) as ws:
            assert ws.receive_json()["type"] == "ready"
            ws.send_json({"type": "input", "line": "status"})
            frames = [ws.receive_json() for _ in range(2)]
        assert any("restarting" in str(frame) for frame in frames), frames
    finally:
        release.set()
        client.close()


def test_an_open_browser_connection_holds_the_dashboard(tmp_path, fence, monkeypatch):
    from hermes_cli import web_server
    from hermes_cli.web_server_generation_exit import user_session_open
    from hermes_cli.web_server_idle_exit import IdleClientTracker

    sockets = IdleClientTracker()
    monkeypatch.setattr(web_server.app.state, "live_sockets", sockets, raising=False)
    sockets.on_open()
    assert user_session_open() == "browser connection"
    assert _retire_once(tmp_path, fence) is False
    sockets.on_close()
    assert user_session_open() == ""


def test_a_console_command_outliving_its_timeout_still_holds_the_dashboard(tmp_path, fence, monkeypatch):
    """The console gives up waiting on a command after its timeout, but the command's thread may run
    on: that thread, not the abandoned wait, decides when the dashboard may retire."""
    import threading

    from starlette.testclient import TestClient

    from hermes_cli import web_server
    from hermes_cli.console_engine import ConsoleResult, HermesConsoleEngine
    from hermes_cli.web_routers import chat_ws

    monkeypatch.setattr(chat_ws, "_CONSOLE_COMMAND_TIMEOUT_SECONDS", 0.03)
    monkeypatch.setattr(chat_ws, "_CONSOLE_UNWIND_TIMEOUT_SECONDS", 0.03)
    monkeypatch.setattr(web_server.app.state, "auth_required", False, raising=False)
    monkeypatch.setattr(web_server.app.state, "bound_host", None, raising=False)
    started, release, finished = threading.Event(), threading.Event(), threading.Event()

    def execute(self, line, *, confirmed=False):  # ignores the interrupt, like a blocking install
        started.set()
        try:
            assert release.wait(30)
            return ConsoleResult("ok", command=line)
        finally:
            finished.set()

    monkeypatch.setattr(HermesConsoleEngine, "execute", execute)
    client = TestClient(web_server.app)
    try:
        with client.websocket_connect("/api/console?token=" + web_server._SESSION_TOKEN) as ws:
            assert ws.receive_json()["type"] == "ready"
            ws.send_json({"type": "input", "line": "status"})
            assert started.wait(10)
            assert ws.receive_json()["type"] == "error"
            assert ws.receive_json()["status"] == "timeout"
        assert not finished.is_set()
        assert _retire_once(tmp_path, fence) is False, f"live console thread lost admission: {fence.active_count()}"
        release.set()
        wait_until(lambda: fence.active_count() == 0, timeout=30, what="the thread's admission to be released")
        assert _retire_once(tmp_path, fence) is True
    finally:
        release.set()
        client.close()


def test_an_mcp_sign_in_or_a_lifted_pin_holds_the_dashboard(tmp_path, fence, monkeypatch):
    """An MCP OAuth flow's callback state lives only in this process, so a restart mid-sign-in sends
    the user to "OAuth flow expired"; and a pin that lifted (an update or publication started) by the
    frozen re-check cancels the exit instead of committing it on the earlier reading."""
    from types import SimpleNamespace

    from hermes_cli import web_server_mcp
    from hermes_cli.web_server_generation_exit import GenerationObserver, start_generation_watchdog, user_session_open

    monkeypatch.setitem(web_server_mcp._mcp_oauth_flows, "f", SimpleNamespace(worker_done=False))
    assert user_session_open() == "MCP sign-in"
    assert _retire_once(tmp_path, fence) is False
    web_server_mcp._mcp_oauth_flows["f"].worker_done = True
    assert user_session_open() == ""

    readings = iter(["superseded", "superseded"])  # the two confirmations, then the install is owned
    server = SimpleNamespace(should_exit=False)
    observer = GenerationObserver(tmp_path, reason=lambda root: next(readings, None), collect=lambda root: None)
    start_generation_watchdog(server, project_root=tmp_path, observe=observer, fence=fence, poll_s=0,
                              max_polls=2).join(30)
    assert server.should_exit is False
    assert fence.prepare().get("ok"), "a cancelled retirement reopens admission"
