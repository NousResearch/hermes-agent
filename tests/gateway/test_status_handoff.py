"""A retiring gateway may not publish runtime status across ownership handoff."""

import asyncio
import os
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest

from gateway import run_bootstrap, shutdown_watchdog, status
from gateway.run import GatewayRunner

_LIMIT = 5


@pytest.fixture
def owned_home(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    assert status.acquire_gateway_runtime_lock()
    status.write_pid_file()
    try:
        yield tmp_path
    finally:
        status.release_gateway_runtime_lock()
        status.remove_pid_file()


def _successor_can_reserve():
    child = subprocess.run(
        [sys.executable, "-c", """
from gateway.status import acquire_gateway_runtime_lock, release_gateway_runtime_lock
if not acquire_gateway_runtime_lock():
    raise SystemExit(17)
release_gateway_runtime_lock()
"""],
        env={**os.environ, "HERMES_DISABLE_LAZY_INSTALLS": "1"},
        capture_output=True, timeout=_LIMIT, check=False,
    )
    assert child.returncode in {0, 17}, child.stderr.decode()
    return child.returncode == 0


def test_timed_out_writer_releases_ownership_on_recovery(owned_home, monkeypatch):
    entered, finish = threading.Event(), threading.Event()
    write_json = status._write_json_file

    def held_write(path, payload):
        entered.set()
        assert finish.wait(_LIMIT * 2)
        write_json(path, payload)

    monkeypatch.setattr(status, "_write_json_file", held_write)
    try:
        status.publish_runtime_status(gateway_state="stopped")
        assert entered.wait(_LIMIT)
        assert not status.flush_runtime_status(timeout=0)
        status.release_gateway_runtime_lock()
        assert (owned_home / "gateway.pid").exists()
        assert not _successor_can_reserve(), "successor acquired while the former writer could still commit"
    finally:
        finish.set()
        assert status.flush_runtime_status(timeout=_LIMIT)
    assert not (owned_home / "gateway.pid").exists()
    assert _successor_can_reserve(), "writer recovered but ownership remained stranded"
    assert status.publish_runtime_status(gateway_state="running") == 0
    assert not status.write_runtime_status(gateway_state="degraded", final=True)
    snapshot = status.read_runtime_status()
    assert snapshot is not None and snapshot["gateway_state"] == "stopped"

    # The first real reserve + PID claim after recovery opens a fresh epoch.
    monkeypatch.setattr("gateway.run._claim_host_gateway_role", lambda **_: None)
    monkeypatch.setattr("atexit.register", lambda fn: fn)
    assert run_bootstrap._start_gateway_reserve_profiles([])
    assert run_bootstrap._start_gateway_claim_pid_file()
    assert status.write_runtime_status(gateway_state="starting")


def test_repeated_release_does_not_strand_retirement(owned_home, monkeypatch):
    entered, finish_write = threading.Event(), threading.Event()
    released, finish_callback = threading.Event(), threading.Event()
    write_json = status._write_json_file
    when_idle = status._RuntimeStatusWriter.when_idle

    def held_write(path, payload):
        entered.set()
        assert finish_write.wait(_LIMIT * 2)
        write_json(path, payload)

    def wrapped_when_idle(writer, callback):
        if released.is_set():
            return when_idle(writer, callback)

        def after_release():
            callback()
            released.set()
            assert finish_callback.wait(_LIMIT * 2)
        when_idle(writer, after_release)

    monkeypatch.setattr(status, "_write_json_file", held_write)
    monkeypatch.setattr(status._RuntimeStatusWriter, "when_idle", wrapped_when_idle)
    status.publish_runtime_status(gateway_state="stopped")
    try:
        assert entered.wait(_LIMIT)
        status.release_gateway_runtime_lock()
        finish_write.set()
        assert released.wait(_LIMIT)
        assert not status.owns_gateway_runtime_lock()
        assert not (owned_home / "gateway.pid").exists()
        status.release_gateway_runtime_lock()
    finally:
        finish_write.set()
        finish_callback.set()
        assert status.flush_runtime_status(timeout=_LIMIT)
    assert status.acquire_gateway_runtime_lock()


def test_multiplex_preflight_reports_failure_after_retirement(owned_home, monkeypatch):
    from gateway.restart import GATEWAY_FATAL_CONFIG_EXIT_CODE

    assert status.write_runtime_status(gateway_state="stopped")
    status.release_gateway_runtime_lock()
    monkeypatch.setattr("hermes_constants.profile_name_for_home", lambda _: "named")
    late_generations = []

    # Submit at the last point of the temporary reservation, before it is retired.
    # Capture the real release so the injected status cannot affect fixture cleanup.
    with monkeypatch.context() as preflight:
        release = status.release_gateway_runtime_lock

        def release_after_preflight():
            try:
                late_generations.append(status.publish_runtime_status(gateway_state="degraded", final=True))
            finally:
                release()

        preflight.setattr(status, "release_gateway_runtime_lock", release_after_preflight)
        with pytest.raises(SystemExit) as exc:
            run_bootstrap._launch_home_may_multiplex()
    assert exc.value.code == GATEWAY_FATAL_CONFIG_EXIT_CODE
    assert status.flush_runtime_status(timeout=_LIMIT)
    assert late_generations == [0]
    snapshot = status.read_runtime_status()
    assert snapshot is not None
    assert snapshot["gateway_state"] == "startup_failed"
    assert snapshot["exit_reason"] == "multiplex_requires_default_profile"
    assert status.publish_runtime_status(gateway_state="running") == 0
    assert not status.owns_gateway_runtime_lock()


@pytest.mark.asyncio
async def test_terminal_snapshot_rejects_late_status_during_flush(owned_home, monkeypatch):
    entered, finish = threading.Event(), threading.Event()
    write_json = status._write_json_file

    def held_terminal_write(path, payload):
        if payload.get("gateway_state") == "stopped":
            entered.set()
            assert finish.wait(_LIMIT * 2)
        write_json(path, payload)

    monkeypatch.setattr(status, "_write_json_file", held_terminal_write)
    monkeypatch.setattr("gateway.run._hermes_home", owned_home)
    monkeypatch.setattr("gateway.run._shutdown_gateway_health_export", lambda _: None)
    monkeypatch.setattr("gateway.run_shutdown.settle_home_online_notice_debt", lambda _: None)
    runner = SimpleNamespace(_restart_requested=False, _exit_reason=None, _active_work_count=lambda: 0)
    runner._update_runtime_status = GatewayRunner._update_runtime_status.__get__(runner)
    stop = asyncio.create_task(GatewayRunner._stop_persist_exit_state(
        runner, SimpleNamespace(timed_out=False, active_agents={}, elapsed=lambda: 0),
    ))
    try:
        assert await asyncio.to_thread(entered.wait, _LIMIT)
        status.publish_runtime_status(gateway_state="running")  # synthetic late producer
    finally:
        finish.set()
        await asyncio.wait_for(stop, _LIMIT)
        assert await status.flush_runtime_status_async(timeout=_LIMIT)
    snapshot = status.read_runtime_status()
    assert snapshot is not None and snapshot["gateway_state"] == "stopped"


@pytest.fixture
def watchdog_exit(monkeypatch):
    from gateway import lifecycle_ledger
    from hermes_cli.observability import shared_metrics_process

    exited = threading.Event()
    monkeypatch.setattr(lifecycle_ledger, "mark_exited", lambda *a, **kw: None)
    monkeypatch.setattr(shared_metrics_process, "stamp_exit", lambda *_: None)
    monkeypatch.setattr(shutdown_watchdog, "_write_watchdog_dump", lambda *a, **kw: None)
    monkeypatch.setattr(shutdown_watchdog, "_drain_log_queue_quietly", lambda: None)
    monkeypatch.setattr(shutdown_watchdog, "_hard_exit", lambda _: exited.set())
    return exited


def test_shutdown_watchdog_stamps_before_handoff(owned_home, monkeypatch, watchdog_exit):
    stamp_owned = []
    write_json = status._write_json_file

    def observe(path, payload):
        if payload.get("exit_reason") == "shutdown_watchdog":
            stamp_owned.append(status.owns_gateway_runtime_lock())
        write_json(path, payload)

    monkeypatch.setattr(status, "_write_json_file", observe)
    shutdown_watchdog.arm_shutdown_watchdog(0.001)
    assert watchdog_exit.wait(_LIMIT)
    assert stamp_owned == [True]
    assert _successor_can_reserve()


def test_shutdown_watchdog_reaches_exit_while_reload_is_blocked(owned_home, monkeypatch, watchdog_exit):
    entered, finish = threading.Event(), threading.Event()
    read_json = status._read_json_file

    def hold_reload(path):
        if path == owned_home / "gateway_state.json" and threading.current_thread().name.startswith("reload"):
            entered.set()
            assert finish.wait(_LIMIT * 2)
        return read_json(path)

    stamp_threads = []
    mark_exited = shutdown_watchdog._mark_exited_quietly

    def capture_stamp_thread(*args, **kwargs):
        stamp_threads.append(threading.current_thread())
        mark_exited(*args, **kwargs)

    monkeypatch.setattr(shutdown_watchdog, "_mark_exited_quietly", capture_stamp_thread)
    monkeypatch.setattr(status, "_read_json_file", hold_reload)
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="reload") as pool:
        reload = pool.submit(status.write_runtime_status, reload_existing=True, gateway_state="running")
        try:
            assert entered.wait(_LIMIT)
            shutdown_watchdog.arm_shutdown_watchdog(0.001)
            assert watchdog_exit.wait(_LIMIT), "hard exit blocked behind status reload"
            # The spy leaves the process alive: the real hard exit drops the lock in the kernel.
            assert (owned_home / "gateway.pid").exists()
            assert not _successor_can_reserve()
        finally:
            finish.set()
            reload.result(timeout=_LIMIT)
            if stamp_threads:
                stamp_threads[0].join(_LIMIT)
                assert not stamp_threads[0].is_alive()
