import asyncio
import os
import subprocess
import sys
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

import gateway.run as gateway_run
from gateway.config import HomeChannel, Platform
from gateway.platforms.event import MessageEvent
from gateway.restart import DEFAULT_GATEWAY_POST_INTERRUPT_GRACE_TIMEOUT, GATEWAY_SERVICE_RESTART_EXIT_CODE
from gateway.session import build_session_key
from tests.gateway.restart_test_helpers import make_restart_runner, make_restart_source
from browser import session_lifecycle as bt_lifecycle


@pytest.mark.asyncio
async def test_cancel_background_tasks_cancels_inflight_message_processing():
    _runner, adapter = make_restart_runner()
    release = asyncio.Event()

    async def block_forever(_event):
        await release.wait()

    adapter.set_message_handler(block_forever)
    event = MessageEvent(text="work", source=make_restart_source(), message_id="1")

    await adapter.handle_message(event)
    await asyncio.sleep(0)

    session_key = build_session_key(event.source)
    assert session_key in adapter._active_sessions
    assert adapter._background_tasks

    await adapter.cancel_background_tasks()

    assert adapter._background_tasks == set()
    assert adapter._active_sessions == {}
    assert adapter._pending_messages == {}




def test_cron_provider_stop_cannot_override_gateway_exit_code():
    provider = MagicMock()
    provider.stop.side_effect = SystemExit(GATEWAY_SERVICE_RESTART_EXIT_CODE)

    gateway_run._stop_cron_provider(provider)

    provider.stop.assert_called_once_with()


@pytest.mark.asyncio
async def test_gateway_stop_interrupts_running_agents_and_cancels_adapter_tasks():
    runner, adapter = make_restart_runner()
    runner._pending_messages = {"session": "pending text"}
    runner._session_state("session").persistent.approvals = {"command": "rm -rf /tmp/x"}
    runner._restart_drain_timeout = 0.0

    release = asyncio.Event()

    async def block_forever(_event):
        await release.wait()

    adapter.set_message_handler(block_forever)
    event = MessageEvent(text="work", source=make_restart_source(), message_id="1")
    await adapter.handle_message(event)
    await asyncio.sleep(0)

    disconnect_mock = AsyncMock()
    adapter.disconnect = disconnect_mock

    session_key = build_session_key(event.source)
    running_agent = MagicMock()
    runner._running_agents = {session_key: running_agent}
    # Simulate the agent exiting once interrupted so stop()'s 5s
    # interrupt-deadline poll loop returns immediately.
    running_agent.interrupt.side_effect = lambda *a, **k: runner._running_agents.clear()

    with (
        patch("gateway.status.remove_pid_file"),
        patch("gateway.status.publish_runtime_status"),
        patch("agent.auxiliary_client.shutdown_cached_clients") as shutdown_cached_clients,
    ):
        await runner.stop()

    running_agent.interrupt.assert_called_once_with("Gateway shutting down", tool_reason="gateway shutdown")
    disconnect_mock.assert_awaited_once()
    shutdown_cached_clients.assert_called_once()
    assert runner.adapters == {}
    assert runner._running_agents == {}
    assert runner._pending_messages == {}
    assert all(state.persistent.approvals is None for state in runner._sessions_map().values())
    assert runner._shutdown_event.is_set() is True


@pytest.mark.asyncio
async def test_gateway_stop_settles_completion_batch_before_adapter_disconnect():
    runner, adapter = make_restart_runner()
    runner._completion_notification_batch_window = 3600
    event = {
        "session_id": "shutdown-batch",
        "started_at": 1.0,
        "session_key": "telegram:dm:123456:u1",
        "platform": "telegram",
        "chat_type": "dm",
        "chat_id": "123456",
        "user_id": "u1",
        "exit_code": 0,
        "output": "done",
    }
    call_order: list[str] = []
    original_cancel = runner._cancel_process_completion_batch_tasks

    async def _tracked_cancel():
        call_order.append("batch_cancel_start")
        await original_cancel()
        call_order.append("batch_cancel_done")

    async def _disconnect():
        call_order.append("disconnect")

    runner._cancel_process_completion_batch_tasks = _tracked_cancel
    adapter.disconnect = _disconnect
    pending = asyncio.create_task(
        runner._enqueue_process_completion_notification("completion", event)
    )
    await asyncio.sleep(0)
    await asyncio.sleep(0)
    assert runner._completion_notification_batch_flush_tasks

    with patch("gateway.status.remove_pid_file"), patch("gateway.status.publish_runtime_status"):
        await runner.stop()

    assert await asyncio.wait_for(pending, timeout=1.0) is False
    assert call_order == ["batch_cancel_start", "batch_cancel_done", "disconnect"]
    assert runner._completion_notification_batch_flush_tasks == set()


@pytest.mark.asyncio
async def test_planned_service_exit_issues_no_restart_of_its_own(monkeypatch):
    runner, adapter = make_restart_runner()
    adapter.disconnect = AsyncMock()
    runner._restart_requested = True
    runner._restart_via_service = True
    monkeypatch.setattr(
        subprocess,
        "Popen",
        lambda *args, **kwargs: pytest.fail(
            f"planned service exit must not spawn a restart helper: {args}"
        ),
    )

    with patch("gateway.status.remove_pid_file"), patch("gateway.status.publish_runtime_status"):
        await runner.stop()

    assert runner._exit_code == GATEWAY_SERVICE_RESTART_EXIT_CODE




@pytest.mark.parametrize(
    ("signal_initiated", "restart_requested", "expected"),
    [
        (True, False, 0.25),
        (False, False, DEFAULT_GATEWAY_POST_INTERRUPT_GRACE_TIMEOUT),
        (True, True, DEFAULT_GATEWAY_POST_INTERRUPT_GRACE_TIMEOUT),
    ],
)
def test_post_interrupt_grace_only_shortens_unexpected_signal_shutdown(
    signal_initiated, restart_requested, expected
):
    runner, _adapter = make_restart_runner()
    runner._signal_initiated_shutdown = signal_initiated
    runner._restart_requested = restart_requested
    runner._signal_interrupt_grace_timeout = 0.25

    assert runner._post_interrupt_grace_timeout() == expected



@pytest.mark.asyncio
async def test_in_chat_restart_skips_home_shutdown_even_with_active_session():
    runner, adapter = make_restart_runner()
    source = make_restart_source(thread_id="42")
    session_key = build_session_key(source)
    runner._running_agents = {session_key: MagicMock()}
    runner._cache_session_source(session_key, source)
    restart_source = make_restart_source(thread_id="42")
    restart_source.message_id = "restart-command"
    runner._restart_requested = True
    runner._restart_command_source = restart_source
    runner.config.platforms[Platform.TELEGRAM].home_channel = HomeChannel(
        platform=Platform.TELEGRAM,
        chat_id="home-chat",
        name="Telegram Home",
    )

    await runner._notify_active_sessions_of_shutdown()

    assert len(adapter.sent_calls) == 1
    chat_id, message, metadata = adapter.sent_calls[0]
    assert chat_id == source.chat_id
    assert "Hermes is restarting" in message
    assert metadata["telegram_reply_to_message_id"] == "restart-command"


@pytest.mark.asyncio
async def test_gateway_stop_kills_tool_subprocesses_before_adapter_disconnect_on_timeout(monkeypatch):
    """On drain timeout, tool subprocesses must be killed BEFORE adapter
    disconnect so systemd's TimeoutStopSec doesn't SIGKILL the cgroup with
    bash/sleep children still attached (#8202)."""
    runner, adapter = make_restart_runner()
    runner._restart_drain_timeout = 0.01  # force timeout path

    call_order: list[str] = []

    def _fake_kill_all(task_id=None, **kwargs):
        # kwargs carry kill_all's keyword-only args (source, consume_output);
        # the shutdown sweep passes source="gateway_shutdown" so a
        # persist_on_release job (#41225) is still killed on host exit.
        assert kwargs.get("source") == "gateway_shutdown", kwargs
        call_order.append("kill_all")
        return 2

    def _fake_cleanup_envs():
        call_order.append("cleanup_environments")

    def _fake_cleanup_browsers():
        call_order.append("cleanup_browsers")

    async def _disconnect():
        call_order.append("disconnect")

    # Patch the module-level names the stop() helper imports lazily.
    import terminal_backends.process_registry as _pr
    import tools.terminal_tool as _tt
    from terminal_backends import lifecycle as terminal_tool_lifecycle
    monkeypatch.setattr(_pr.process_registry, "kill_all", _fake_kill_all)
    monkeypatch.setattr(_tt, "cleanup_all_environments", _fake_cleanup_envs)
    monkeypatch.setattr(terminal_tool_lifecycle, "cleanup_all_environments", _fake_cleanup_envs)
    monkeypatch.setattr(bt_lifecycle, "cleanup_all_browsers", _fake_cleanup_browsers)

    adapter.disconnect = _disconnect

    runner._running_agents = {"session": MagicMock()}
    runner._running_agents["session"].interrupt.side_effect = (
        lambda *a, **k: runner._running_agents.clear()
    )

    with patch("gateway.status.remove_pid_file"), patch("gateway.status.publish_runtime_status"):
        await runner.stop()

    # First kill_all must precede the first disconnect.  (Both the eager
    # post-interrupt cleanup and the final catch-all call _kill_tool_
    # subprocesses, so we expect kill_all to appear twice total.)
    assert "kill_all" in call_order
    assert "disconnect" in call_order
    first_kill = call_order.index("kill_all")
    first_disconnect = call_order.index("disconnect")
    assert first_kill < first_disconnect, (
        f"Tool subprocesses must be killed before adapter disconnect on "
        f"drain timeout, got order: {call_order}"
    )
    # Defense-in-depth final cleanup still runs.
    assert call_order.count("kill_all") >= 2


# ---------------------------------------------------------------------------
# gateway_state persistence on shutdown (issue #42675)
#
# On Docker/s6, container_boot.py only auto-starts gateways whose last
# persisted gateway_state was "running". An unexpected external signal
# (the SIGTERM s6/Docker sends on `docker compose up --force-recreate`,
# OOM, bare kill) must NOT persist "stopped" — otherwise the gateway
# stays down after every container restart. An operator-initiated stop
# writes a planned-stop marker first, so it is NOT signal-initiated and
# DOES persist "stopped", respecting the explicit intent.
# ---------------------------------------------------------------------------


def _persisted_states(runner) -> list:
    """All gateway_state values passed to _update_runtime_status, in order."""
    states = []
    for call in runner._update_runtime_status.call_args_list:
        args, kwargs = call
        state = kwargs.get("gateway_state", args[0] if args else None)
        states.append(state)
    return states


def _stopped_state_persisted(runner) -> bool:
    """True iff _update_runtime_status was called with gateway_state='stopped'."""
    return "stopped" in _persisted_states(runner)


@pytest.mark.asyncio
async def test_signal_initiated_shutdown_persists_running_not_stopped(tmp_path, monkeypatch):
    """Unexpected SIGTERM (container restart / OOM / kill) must persist
    gateway_state=running — NOT stopped, and NOT leave the mid-shutdown
    'draining' marker — so container_boot auto-starts on next boot (#42675)."""
    monkeypatch.setattr(gateway_run, "_hermes_home", tmp_path)
    runner, adapter = make_restart_runner()
    adapter.disconnect = AsyncMock()
    runner._signal_initiated_shutdown = True  # set by handler on unmarked signal

    with patch("gateway.status.remove_pid_file"), patch("gateway.status.publish_runtime_status"):
        await runner.stop()

    assert not _stopped_state_persisted(runner), (
        "signal-initiated shutdown must NOT persist gateway_state=stopped"
    )
    # The FINAL terminal write must be 'running' so container_boot's
    # _AUTOSTART_STATES check passes (it only auto-starts 'running').
    assert _persisted_states(runner)[-1] == "running", (
        f"final state must be 'running', got: {_persisted_states(runner)}"
    )


# ── #42126: zombie PID must be treated as dead in _pid_exists ────────────────
# Under systemd Restart=always, the old gateway becomes a zombie (still in the
# process table, not yet reaped) when the replacement starts. _pid_exists must
# report it dead so --replace proceeds instead of waiting on it and aborting
# with exit 1 (a silent crash loop).


def test_pid_exists_zombie_via_psutil_returns_false(monkeypatch):
    """The live path is psutil. psutil.pid_exists() returns True for a zombie,
    so _pid_exists must additionally check Process.status() == STATUS_ZOMBIE."""
    import sys
    import types

    from gateway import status

    fake_psutil = types.SimpleNamespace()
    fake_psutil.STATUS_ZOMBIE = "zombie"

    class NoSuchProcess(Exception):
        pass

    class PsutilError(Exception):
        pass

    fake_psutil.NoSuchProcess = NoSuchProcess
    fake_psutil.Error = PsutilError

    class _Proc:
        def __init__(self, pid):
            self.pid = pid

        def status(self):
            return "zombie"

    fake_psutil.Process = _Proc
    # Without the zombie guard, this True would make the caller treat the
    # zombie as a live gateway.
    fake_psutil.pid_exists = lambda pid: True

    monkeypatch.setitem(sys.modules, "psutil", fake_psutil)

    assert status._pid_exists(4242) is False




@pytest.mark.asyncio
async def test_shutdown_mcp_servers_nonblocking_keeps_loop_responsive():
    """A wedged MCP shutdown must not freeze the gateway event loop (#82874)."""
    started = asyncio.Event()
    loop = asyncio.get_running_loop()

    def wedged_shutdown(**_kwargs):  # the caller divides its budget across per-profile passes
        loop.call_soon_threadsafe(started.set)
        import time as _time

        _time.sleep(30)

    heartbeats = 0

    async def heartbeat():
        nonlocal heartbeats
        while True:
            heartbeats += 1
            await asyncio.sleep(0.05)

    hb = asyncio.create_task(heartbeat())
    try:
        with patch("tools.mcp.runtime.shutdown_mcp_servers", wedged_shutdown):
            done = await asyncio.wait_for(
                gateway_run._shutdown_mcp_servers_nonblocking(timeout=0.5),
                timeout=5,
            )
    finally:
        hb.cancel()

    assert started.is_set()
    assert done is False  # wedged shutdown exceeded the budget
    # The loop kept running while the shutdown thread was wedged.
    assert heartbeats >= 5


@pytest.mark.asyncio
async def test_shutdown_mcp_servers_nonblocking_completes_fast_path():
    calls = []
    with patch("tools.mcp.runtime.shutdown_mcp_servers", lambda **_kw: calls.append(1)):
        done = await gateway_run._shutdown_mcp_servers_nonblocking(timeout=5)
    assert done is True
    assert calls == [1]


# A real stop in a disposable process, so the watchdog's real os._exit ends only that process. The
# watchdog stop() arms is started only once the stop has unwound, on a short leash: its expiry then
# follows whatever the stop did, on any runner. The child is outside pytest's fences, so it gets a
# seeded home, an empty managed dir (without PYTEST_CURRENT_TEST nothing else skips /etc/hermes) and
# loads no .env (a checkout .env overrides the shell when the home has none), and it bounds itself: on
# a Windows venv the parent's timeout reaches only the launcher shim.
_STOP_WATCHDOG_CHILD = '''
import asyncio, logging, os, sys, threading
deadline = threading.Timer(60.0, os._exit, args=(97,))
deadline.daemon = True
deadline.start()
repo_root, ending = sys.argv[1:3]
sys.path.insert(0, repo_root)

import hermes_cli.env_loader as env_loader
env_loader.load_hermes_dotenv = lambda **_kwargs: []

from unittest.mock import AsyncMock

from gateway import run_runtime, run_shutdown
from tests.gateway.restart_test_helpers import make_restart_runner

logging.basicConfig(level=logging.WARNING, stream=sys.stderr, force=True)
armed, real_arm = [], run_shutdown.arm_shutdown_watchdog
run_shutdown.arm_shutdown_watchdog = lambda _delay_s, *, done_event=None, **kw: armed.append((done_event, kw))


async def main():
    settling = asyncio.Event()

    async def settle(*_args, **_kwargs):
        settling.set()
        if ending == "phase_raises":
            raise RuntimeError("settle failed")
        await asyncio.Event().wait()

    def quiesce_fails(*_args, **_kwargs):
        raise RuntimeError("quiesce failed")

    if ending == "late_phase_raises":
        run_shutdown.GatewayShutdownMixin._stop_quiesce_and_close_session_dbs = quiesce_fails
    elif ending != "completes":
        run_runtime.settle_gateway_runtime = settle
    runner, adapter = make_restart_runner()
    adapter.disconnect = AsyncMock()
    stopping = asyncio.create_task(runner.stop())
    if ending == "stop_cancelled":
        await asyncio.wait_for(settling.wait(), 30)
        stopping.cancel()
    try:
        await stopping
    except (Exception, asyncio.CancelledError) as exc:
        print("stop ended:", type(exc).__name__, flush=True)
    print("shutdown_event set:", runner._shutdown_event.is_set(), "armed:", len(armed), flush=True)
    for done_event, kwargs in armed:
        real_arm(0.2, done_event=done_event, **kwargs)
    for thread in [t for t in threading.enumerate() if t.name == "gateway-shutdown-watchdog"]:
        await asyncio.to_thread(thread.join)
    print("watchdog stood down", flush=True)


asyncio.run(main())
'''


def _run_stop_child(tmp_path, ending):
    child = tmp_path / "stop_child.py"
    repo_root = str(Path(__file__).resolve().parents[2])
    child.write_text(_STOP_WATCHDOG_CHILD, encoding="utf-8")
    home = tmp_path / "home"
    home.mkdir()
    (home / "config.yaml").write_text("terminal:\n  backend: local\n", encoding="utf-8")
    env = {key: value for key, value in os.environ.items() if key != "PYTEST_CURRENT_TEST"}  # arms it
    managed = tmp_path / "managed"
    managed.mkdir()
    env.update(HERMES_HOME=str(home), HERMES_MANAGED_DIR=str(managed), HERMES_GATEWAY_LOCK_DIR=str(tmp_path / "locks"),
               PYTHONIOENCODING="utf-8")
    return subprocess.run([sys.executable, str(child), repo_root, ending], cwd=tmp_path, env=env,
                          stdin=subprocess.DEVNULL, capture_output=True, encoding="utf-8", errors="replace",
                          timeout=120, check=False)


@pytest.mark.parametrize("ending", ["phase_raises", "stop_cancelled"])
def test_stop_that_does_not_complete_is_still_ended_by_the_watchdog(tmp_path, ending):
    """A stop that raises or is cancelled midway leaves teardown as unfinished as one that hangs:
    nothing releases ``wait_for_shutdown()``, so the thread watchdog must stay armed and force the
    exit (#158360). Cancelling a task that awaits ``_stop_task`` tunnels into it (#12875)."""
    proc = _run_stop_child(tmp_path, ending)

    output = f"{proc.stdout}\n{proc.stderr[-3000:]}"
    assert "shutdown_event set: False armed: 1" in proc.stdout, output
    assert "watchdog stood down" not in proc.stdout, output
    assert proc.returncode == 1, output
    assert "Gateway shutdown watchdog fired" in proc.stderr, output  # the watchdog's exit, not a crash
    if ending == "phase_raises":
        assert "Gateway stop failed" in proc.stderr, output
        assert "RuntimeError: settle failed" in proc.stderr, output


def test_stop_that_completes_disarms_the_watchdog(tmp_path):
    """The exit after a completed stop keeps its own exit code: the watchdog stands down."""
    proc = _run_stop_child(tmp_path, "completes")

    output = f"{proc.stdout}\n{proc.stderr[-3000:]}"
    assert "shutdown_event set: True armed: 1" in proc.stdout, output
    assert "watchdog stood down" in proc.stdout, output
    assert proc.returncode == 0, output
    assert "Gateway shutdown watchdog fired" not in proc.stderr, output


def test_stop_that_fails_after_shutdown_began_disarms_the_watchdog(tmp_path):
    """Once the shutdown event is set, the caller runs the shutdown tail and exits on its own, as
    after a completed stop. A phase that raises after that point leaves the watchdog disarmed, so
    it cannot cut the tail (cron drain, housekeeping, MCP shutdown) short."""
    proc = _run_stop_child(tmp_path, "late_phase_raises")

    output = f"{proc.stdout}\n{proc.stderr[-3000:]}"
    assert "stop ended: RuntimeError" in proc.stdout, output
    assert "shutdown_event set: True armed: 1" in proc.stdout, output
    assert "watchdog stood down" in proc.stdout, output
    assert proc.returncode == 0, output
    assert "Gateway shutdown watchdog fired" not in proc.stderr, output
    assert "RuntimeError: quiesce failed" in proc.stderr, output  # still logged


@pytest.mark.asyncio
@pytest.mark.parametrize("service_restart, code", [(False, 1), (True, 75)], ids=["stop", "service_restart"])
async def test_start_gateway_turns_a_failed_stop_into_an_exit_verdict(monkeypatch, service_restart, code):
    """A stop that failed after the shutdown began reaches start_gateway()'s caller as a SystemExit, which
    the entry points send to their hard exit, never as the raw exception: that one would reach interpreter
    finalization, which joins live non-daemon workers for as long as they run. An exit code the shutdown
    tail already chose (75 for a service restart) is kept; otherwise it is 1."""
    import threading

    from gateway import run_bootstrap, run_runtime, run_shutdown
    from gateway.config import GatewayConfig
    from hermes_constants import get_hermes_home

    get_hermes_home().chmod(0o700)
    stopped, threads = threading.Event(), []

    def start_owned_threads(runner):
        threads.extend(threading.Thread(target=stopped.wait, daemon=True) for _ in range(2))
        for thread in threads:
            thread.start()
        return stopped, None, *threads

    async def serve_until_stop(runner):
        if service_restart:
            runner._restart_requested = runner._restart_via_service = True

    def quiesce_fails(*_args, **_kwargs):
        raise RuntimeError("quiesce failed")

    monkeypatch.setattr(run_bootstrap, "_start_gateway_start_cron_and_housekeeping", start_owned_threads)
    monkeypatch.setattr(run_runtime, "wait_gateway_runtime", serve_until_stop)
    monkeypatch.setattr(run_shutdown.GatewayShutdownMixin, "_stop_quiesce_and_close_session_dbs", quiesce_fails)
    try:
        with pytest.raises(SystemExit) as exc_info:
            await asyncio.wait_for(run_bootstrap.start_gateway(GatewayConfig()), 30)
        assert exc_info.value.code == code
        assert stopped.is_set() and all(not thread.is_alive() for thread in threads)  # the tail ran
    finally:
        stopped.set()


@pytest.mark.asyncio
async def test_gateway_restart_uses_restart_sweep_and_marks_agents(monkeypatch):
    """A planned restart passes source='gateway_restart' to both kill_all sweeps
    and marks agents so agent_close preserves systemd-scoped jobs (#178927)."""
    import terminal_backends.process_registry as _pr
    import tools.terminal_tool as _tt
    from terminal_backends import lifecycle as terminal_tool_lifecycle

    runner, adapter = make_restart_runner()
    runner._restart_drain_timeout = 0.01
    adapter.disconnect = AsyncMock()
    seen_sources: list[str] = []

    def _fake_kill_all(task_id=None, **kwargs):
        seen_sources.append(kwargs.get("source"))
        return 0

    monkeypatch.setattr(_pr.process_registry, "kill_all", _fake_kill_all)
    monkeypatch.setattr(_tt, "cleanup_all_environments", lambda: None)
    monkeypatch.setattr(terminal_tool_lifecycle, "cleanup_all_environments", lambda: None)
    monkeypatch.setattr(bt_lifecycle, "cleanup_all_browsers", lambda: None)

    agent = MagicMock()
    agent._keep_scoped_processes_on_close = False
    agent.interrupt.side_effect = lambda *a, **k: runner._running_agents.clear()
    runner._running_agents = {"session": agent}

    with patch("gateway.status.remove_pid_file"), patch("gateway.status.publish_runtime_status"):
        await runner.stop(restart=True)

    assert len(seen_sources) >= 2
    assert all(src == "gateway_restart" for src in seen_sources), seen_sources
    assert agent._keep_scoped_processes_on_close is True


@pytest.mark.asyncio
async def test_gateway_stop_without_restart_does_not_mark_agents_for_keep(monkeypatch):
    """A non-restart stop keeps source='gateway_shutdown' and leaves scoped
    processes killable on agent close (#41225/#46778)."""
    import terminal_backends.process_registry as _pr
    import tools.terminal_tool as _tt
    from terminal_backends import lifecycle as terminal_tool_lifecycle

    runner, adapter = make_restart_runner()
    runner._restart_drain_timeout = 0.01
    adapter.disconnect = AsyncMock()
    seen_sources: list[str] = []

    def _fake_kill_all(task_id=None, **kwargs):
        seen_sources.append(kwargs.get("source"))
        return 0

    monkeypatch.setattr(_pr.process_registry, "kill_all", _fake_kill_all)
    monkeypatch.setattr(_tt, "cleanup_all_environments", lambda: None)
    monkeypatch.setattr(terminal_tool_lifecycle, "cleanup_all_environments", lambda: None)
    monkeypatch.setattr(bt_lifecycle, "cleanup_all_browsers", lambda: None)

    agent = MagicMock()
    agent._keep_scoped_processes_on_close = False
    agent.interrupt.side_effect = lambda *a, **k: runner._running_agents.clear()
    runner._running_agents = {"session": agent}

    with patch("gateway.status.remove_pid_file"), patch("gateway.status.publish_runtime_status"):
        await runner.stop()

    assert len(seen_sources) >= 2
    assert all(src == "gateway_shutdown" for src in seen_sources), seen_sources
    assert agent._keep_scoped_processes_on_close is False
