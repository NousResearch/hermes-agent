import asyncio
import os
import signal
import threading
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

import gateway.run as gateway_run


class _ExitCalled(Exception):
    def __init__(self, code: int):
        super().__init__(code)
        self.code = code


def _raise_exit(code: int) -> None:
    raise _ExitCalled(code)


def test_main_terminates_via_os_exit_not_systemexit(monkeypatch):
    """The terminating call must be os._exit, NOT sys.exit — SystemExit is
    exactly what triggers the Py_FinalizeEx non-daemon-thread join hang this
    fixes (#53107). If main() ever regresses to sys.exit(), SystemExit would
    propagate instead of our os._exit sentinel and this test would fail.

    Test contributed by @AgenticSpark (PR #53122, duplicate of #53121)."""
    async def fake_start_gateway(config=None):
        return False

    stdout = SimpleNamespace(flush=Mock())
    stderr = SimpleNamespace(flush=Mock())

    monkeypatch.setattr(gateway_run, "start_gateway", fake_start_gateway)
    monkeypatch.setattr(gateway_run.os, "_exit", _raise_exit)
    monkeypatch.setattr(gateway_run.sys, "argv", ["gateway.run"])
    monkeypatch.setattr(gateway_run.sys, "stdout", stdout)
    monkeypatch.setattr(gateway_run.sys, "stderr", stderr)

    # Our os._exit sentinel must be what terminates main() — not SystemExit.
    with pytest.raises(_ExitCalled):
        gateway_run.main()


def test_main_routes_systemexit_through_os_exit(monkeypatch):
    """start_gateway raises SystemExit on the clean-fatal-config (#51228),
    planned-restart, and service-restart paths. main() must catch it and route
    the carried code through os._exit too, so those paths are equally wedge-proof
    (#53107) — a SystemExit propagating to interpreter finalization would join a
    stuck non-daemon worker and hang. Verifies the explicit code (e.g. 78) is
    preserved through the os._exit backstop."""
    async def fake_start_gateway(config=None):
        raise SystemExit(78)

    stdout = SimpleNamespace(flush=Mock())
    stderr = SimpleNamespace(flush=Mock())

    monkeypatch.setattr(gateway_run, "start_gateway", fake_start_gateway)
    monkeypatch.setattr(gateway_run.os, "_exit", _raise_exit)
    monkeypatch.setattr(gateway_run.sys, "argv", ["gateway.run"])
    monkeypatch.setattr(gateway_run.sys, "stdout", stdout)
    monkeypatch.setattr(gateway_run.sys, "stderr", stderr)

    with pytest.raises(_ExitCalled) as exc_info:
        gateway_run.main()

    # The SystemExit(78) must be converted to os._exit(78), not propagated.
    assert exc_info.value.code == 78
    stdout.flush.assert_called_once_with()
    stderr.flush.assert_called_once_with()


def test_exit_backstop_releases_pid_file_and_runtime_lock(monkeypatch):
    """os._exit bypasses atexit, and the early SystemExit exit paths never run
    _stop_impl — so the force-exit backstop itself must release the PID file and
    runtime lock, or those early paths (#51228 fatal-config) would leak them.
    Both releases are idempotent, so this is safe on every exit path."""
    from gateway import status as gateway_status

    remove_pid = Mock()
    release_lock = Mock()
    monkeypatch.setattr(gateway_status, "remove_pid_file", remove_pid)
    monkeypatch.setattr(gateway_status, "release_gateway_runtime_lock", release_lock)
    monkeypatch.setattr(gateway_run.os, "_exit", _raise_exit)
    monkeypatch.setattr(gateway_run.sys, "stdout", SimpleNamespace(flush=Mock()))
    monkeypatch.setattr(gateway_run.sys, "stderr", SimpleNamespace(flush=Mock()))

    with pytest.raises(_ExitCalled) as exc_info:
        gateway_run._exit_after_graceful_shutdown(78)

    assert exc_info.value.code == 78
    remove_pid.assert_called_once_with()
    release_lock.assert_called_once_with()


def _lingering_lifecycle(release):
    """A finished start_gateway() that leaves a platform read blocked on the default executor (#165416)."""
    async def start(*args, **kwargs):
        asyncio.get_running_loop().run_in_executor(None, release.wait)
        return True
    return start


def test_main_exits_when_a_worker_outlives_teardown(monkeypatch):
    """asyncio.run joins the default executor after start_gateway() returns, so a blocked worker
    kept the old gateway (and its host lock) alive past teardown: the exit must be bounded."""
    import gateway.run_exit_backstop as backstop

    release, codes = threading.Event(), []
    monkeypatch.setattr(backstop, "POST_TEARDOWN_EXIT_GRACE_S", 0.0)
    monkeypatch.setattr(gateway_run, "start_gateway", _lingering_lifecycle(release))
    monkeypatch.setattr(gateway_run, "_exit_after_graceful_shutdown", lambda code: (codes.append(code), release.set()))
    monkeypatch.setattr(gateway_run.sys, "argv", ["gateway.run"])
    main = threading.Thread(target=gateway_run.main, daemon=True)
    main.start()
    main.join(timeout=10)

    assert not main.is_alive()
    assert codes[0] == 0


@pytest.mark.platforms("posix")
def test_sigterm_after_teardown_forces_the_exit_now():
    """A SIGTERM landing after teardown used to only re-run the finished stop: it must exit now."""
    from gateway.run_exit_backstop import exit_after_teardown
    from tests.waiting import wait_until

    release, codes, default = threading.Event(), [], signal.getsignal(signal.SIGTERM)

    def _signal_once_armed():
        wait_until(lambda: signal.getsignal(signal.SIGTERM) is not default, timeout=10)
        os.kill(os.getpid(), signal.SIGTERM)

    threading.Thread(target=_signal_once_armed, daemon=True).start()
    asyncio.run(exit_after_teardown(_lingering_lifecycle(release), grace_s=3600,
                                    hard_exit=lambda code: (codes.append(code), release.set())))
    assert codes == [0]


def test_normal_shutdown_does_not_fire_backstop_after_loop_closes(monkeypatch):
    """Once asyncio.run closes the loop cleanly, waking the armed timer must exit without calling hard_exit."""
    import gateway.run_exit_backstop as backstop

    fired, armed_events = [], []
    real_arm = backstop.arm_post_teardown_exit

    def _capture_arm(*args, **kwargs):
        ev = real_arm(*args, **kwargs)
        armed_events.append(ev)
        return ev

    async def fast_start():
        return True

    monkeypatch.setattr(backstop, "arm_post_teardown_exit", _capture_arm)
    before = set(threading.enumerate())
    asyncio.run(backstop.exit_after_teardown(fast_start, grace_s=60.0, hard_exit=fired.append))
    assert len(armed_events) == 1
    armed_events[0].set()
    for t in set(threading.enumerate()) - before:
        if t.name == "gateway-post-teardown-exit":
            t.join(timeout=5)
            assert not t.is_alive()
    assert fired == []


@pytest.mark.parametrize("block_target", ["cleanup", "logger"])
def test_post_teardown_backstop_calls_force_exit_when_cleanup_blocks(monkeypatch, block_target):
    """If warning logging or graceful cleanup blocks (e.g. full pipe / lock), force_exit still fires."""
    import gateway.run_exit_backstop as backstop

    stuck, forced = threading.Event(), threading.Event()
    forced_codes, cleanup_calls = [], []

    def _block(*_args, **_kwargs):
        stuck.wait(timeout=30)

    if block_target == "cleanup":
        monkeypatch.setattr(backstop, "_graceful_exit", _block)
    else:
        monkeypatch.setattr(backstop.logger, "warning", _block)
        monkeypatch.setattr(backstop, "_graceful_exit", cleanup_calls.append)

    def _record_force_exit(code: int) -> None:
        forced_codes.append(code)
        forced.set()

    before = set(threading.enumerate())
    try:
        backstop.arm_post_teardown_exit(
            75,
            grace_s=0.0,
            cleanup_timeout_s=0.05,
            force_exit=_record_force_exit,
        )
        assert forced.wait(timeout=5)
        assert forced_codes == [75]
        if block_target == "logger":
            assert cleanup_calls == []
    finally:
        stuck.set()
        for t in set(threading.enumerate()) - before:
            if t.name in {"gateway-post-teardown-exit", "gateway-post-teardown-cleanup"}:
                t.join(timeout=5)


@pytest.mark.parametrize(
    ("outcome", "expected_code"),
    [
        (False, 1),
        (SystemExit(75), 75),
        (SystemExit("fatal"), 1),
        (RuntimeError("boom"), 1),
    ],
)
def test_exit_after_teardown_preserves_exit_code_when_backstop_fires(outcome, expected_code):
    """Non-zero outcomes and exceptions must carry their exit code to the forced backstop."""
    from gateway.run_exit_backstop import exit_after_teardown

    release, codes = threading.Event(), []

    async def start():
        asyncio.get_running_loop().run_in_executor(None, release.wait, 10)
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome

    def _record_exit(code: int) -> None:
        codes.append(code)
        release.set()

    coro = exit_after_teardown(start, grace_s=0.0, hard_exit=_record_exit)
    if isinstance(outcome, BaseException):
        with pytest.raises(type(outcome)):
            asyncio.run(coro)
    else:
        assert asyncio.run(coro) is outcome
    assert codes == [expected_code]


def test_legacy_cli_gateway_entry_bounds_exit_when_a_worker_outlives_teardown(monkeypatch):
    """Legacy `cli.py --gateway` must also wrap start_gateway with exit_after_teardown (#165416)."""
    import cli as root_cli
    import gateway.run_exit_backstop as backstop
    import hermes_startup_watchdog as startup_watchdog

    release, codes = threading.Event(), []
    monkeypatch.setattr(backstop, "POST_TEARDOWN_EXIT_GRACE_S", 0.0)
    monkeypatch.setattr(startup_watchdog, "arm_startup_watchdog", lambda *a, **kw: None)
    monkeypatch.setattr(gateway_run, "start_gateway", _lingering_lifecycle(release))
    monkeypatch.setattr(gateway_run, "_exit_after_graceful_shutdown", lambda code: (codes.append(code), release.set()))

    worker = threading.Thread(target=root_cli._run_legacy_gateway, daemon=True)
    worker.start()
    worker.join(timeout=10)

    assert not worker.is_alive()
    assert codes[0] == 0
