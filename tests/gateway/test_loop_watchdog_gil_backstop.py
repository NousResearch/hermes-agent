"""GIL-independent C backstop and diagnostic logging for the gateway loop liveness watchdog (#176729).

Behaviour contracts:
* ``resolve_gil_backstop_timeout`` stays strictly past the Python watchdog's full strike window,
  forensics budget, decision lock, and one floor-timer interval across valid configs so non-GIL
  stalls still exit 75 through the Python watchdog first;
* in real child processes: a GIL hold exits non-zero via C ``faulthandler.dump_traceback_later``,
  a healthy loop survives past multiple backstop windows, a non-GIL loop stall still exits 75,
  ending the loop without ``stop()`` disarms the C timer cleanly, and a non-regular/unwritable
  dump path falls back to ``os.devnull`` (never stderr) so the C thread never blocks on a pipe;
* ``_LoopFloorTimerHandle.cancel()`` is idempotent and closes the dump file after disarming;
* ``gateway.loop_watchdog: false`` arms neither guard;
* ``GatewayRunner.start()`` disarms liveness guards when startup fails, returns False, or exits
  early with ``_running=False``;
* sub-threshold missed probes log WARNING (1/3, 2/3), ``RuntimeError`` on a closed loop stays
  quiet and triggers ``on_loop_closed``, and unexpected schedule exceptions log ERROR.
"""
from __future__ import annotations

import asyncio
import logging
import os
import subprocess
import sys
import textwrap
import threading
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from gateway import shutdown_watchdog as sw
from gateway.run_startup import GatewayStartupMixin
from gateway.run_startup_liveness import start_loop_liveness_guards

REPO_ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize(
    ("probe_interval", "probe_timeout", "max_strikes"),
    [
        (30.0, 10.0, 3),
        (30.0, 10.0, 8),
        (10.0, 5.0, 2),
        (5.0, 2.0, 1),
        (1.0, 1.0, 3),
        (1.0, 1.0, 1),
    ],
)
def test_resolve_gil_backstop_timeout_covers_full_forensics_across_config_grid(
    probe_interval: float, probe_timeout: float, max_strikes: int,
) -> None:
    floor_iv = sw.DEFAULT_LOOP_FLOOR_TIMER_INTERVAL_S
    timeout = sw.resolve_gil_backstop_timeout(
        probe_interval=probe_interval,
        probe_timeout=probe_timeout,
        max_strikes=max_strikes,
        floor_interval=floor_iv,
    )
    python_worst = max_strikes * (probe_interval + probe_timeout) + sw._FIRE_FORENSICS_BUDGET_S + sw._DECISION_LOCK_S
    earliest_c_fire = timeout - floor_iv
    assert earliest_c_fire >= python_worst + 2.0, (
        f"config {probe_interval}/{probe_timeout}/{max_strikes}: earliest C fire {earliest_c_fire:.2f}s "
        f"does not clear Python worst-case {python_worst:.2f}s by >= 2s"
    )


def _run_child_case(tmp_path: Path, case: str) -> tuple[int, str, str]:
    home = tmp_path / f"home-{case}"
    home.mkdir()
    script = textwrap.dedent(f"""
        import asyncio, ctypes, os, sys, time
        from pathlib import Path
        from types import SimpleNamespace
        sys.path.insert(0, {str(REPO_ROOT)!r})
        from gateway import shutdown_watchdog as sw
        from gateway.run_startup_liveness import start_loop_liveness_guards

        case = {case!r}
        sw._FIRE_FORENSICS_BUDGET_S = 1.0 if case == "plain_stall" else 0.2
        sw.DEFAULT_LOOP_FLOOR_TIMER_INTERVAL_S = 0.4 if case == "plain_stall" else 0.25
        if case == "fifo_dump":
            log_path = Path(os.environ["HERMES_HOME"]) / "logs" / "gateway-shutdown-watchdog.log"
            log_path.parent.mkdir(parents=True, exist_ok=True)
            if hasattr(os, "mkfifo"):
                os.mkfifo(log_path)
            else:
                log_path.mkdir()

        class _Runner:
            config = SimpleNamespace(
                loop_watchdog=True,
                loop_watchdog_probe_interval_s=0.2,
                loop_watchdog_probe_timeout_s=0.1,
                loop_watchdog_max_strikes=2,
            )
            _loop_floor_timer_handle = None
            _loop_liveness_watchdog = None

        async def _main():
            loop = asyncio.get_running_loop()
            runner = _Runner()
            start_loop_liveness_guards(runner, loop)
            if case == "healthy":
                await asyncio.sleep(3.2)
            elif case in ("gil_hold", "fifo_dump"):
                await asyncio.sleep(0.4)
                libc = ctypes.PyDLL(None)
                libc.usleep.argtypes = [ctypes.c_uint]
                libc.usleep(4_000_000)
            elif case == "plain_stall":
                await asyncio.sleep(0.4)
                time.sleep(5.0)
            elif case == "loop_ends":
                await asyncio.sleep(0.4)
                return  # intentionally exit loop without calling stop()/cancel()
            if runner._loop_liveness_watchdog is not None:
                runner._loop_liveness_watchdog.stop()
            if runner._loop_floor_timer_handle is not None:
                runner._loop_floor_timer_handle.cancel()

        asyncio.run(_main())
        if case == "loop_ends":
            time.sleep(2.8)
        print("SURVIVED_CLEANLY")
    """)
    env = {k: v for k, v in os.environ.items() if k != "PYTEST_CURRENT_TEST"}
    env["HERMES_HOME"] = str(home)
    env["HERMES_RUNTIME_DIR"] = str(home / "runtime")
    proc = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True, text=True, env=env, timeout=15, check=False,
    )
    dump_path = home / "logs" / "gateway-shutdown-watchdog.log"
    dump = dump_path.read_text(encoding="utf-8", errors="replace") if dump_path.is_file() else ""
    return proc.returncode, proc.stdout + proc.stderr, dump


@pytest.mark.platforms("linux")
def test_gil_backstop_child_process_matrix(tmp_path: Path) -> None:
    rc, out, _ = _run_child_case(tmp_path, "healthy")
    assert rc == 0 and "SURVIVED_CLEANLY" in out, out

    rc, out, dump = _run_child_case(tmp_path, "gil_hold")
    assert rc == 1 and "SURVIVED_CLEANLY" not in out
    assert "Timeout" in dump and "Thread 0x" in dump

    rc, out, _ = _run_child_case(tmp_path, "plain_stall")
    assert rc == 75 and "SURVIVED_CLEANLY" not in out

    rc, out, _ = _run_child_case(tmp_path, "loop_ends")
    assert rc == 0 and "SURVIVED_CLEANLY" in out, out

    rc, out, _ = _run_child_case(tmp_path, "fifo_dump")
    assert rc == 1 and "SURVIVED_CLEANLY" not in out


def test_floor_timer_cancel_is_idempotent_and_closes_regular_file(tmp_path: Path) -> None:
    dump_path = tmp_path / "logs" / "watchdog.log"
    loop = MagicMock(spec=asyncio.AbstractEventLoop)
    timer = MagicMock()
    loop.call_later.return_value = timer

    with (
        patch.object(sw.faulthandler, "dump_traceback_later") as arm,
        patch.object(sw.faulthandler, "cancel_dump_traceback_later") as disarm,
    ):
        handle = sw._arm_loop_floor_timer(loop, interval=5.0, gil_backstop_timeout=60.0, dump_path=dump_path)
        fh = handle._dump_fh
        assert fh is not None and not fh.closed
        arm.assert_called_once()
        assert arm.call_args.kwargs["exit"] is True
        assert arm.call_args.kwargs["file"] is fh

        handle.cancel()
        handle.cancel()  # idempotent

    timer.cancel.assert_called_once()
    disarm.assert_called_once()
    assert fh.closed


def test_unwritable_dump_path_falls_back_to_devnull_never_stderr(tmp_path: Path) -> None:
    blocker = tmp_path / "not-a-dir"
    blocker.write_text("file", encoding="utf-8")
    unwritable = blocker / "watchdog.log"

    fh = sw._open_gil_backstop_file(unwritable)
    try:
        assert fh is not None
        assert fh is not sys.stderr and fh is not sys.__stderr__
        assert fh.name == os.devnull
    finally:
        if fh is not None:
            fh.close()


@pytest.mark.platforms("linux")
def test_fifo_with_open_reader_is_rejected_by_s_isreg_and_writes_nothing_to_fifo(tmp_path: Path) -> None:
    """With a reader open, ``os.open(..., O_WRONLY | O_NONBLOCK)`` succeeds on a FIFO; only the
    ``stat.S_ISREG`` check catches it and redirects to ``os.devnull``."""
    fifo = tmp_path / "logs" / "watchdog.log"
    fifo.parent.mkdir(parents=True, exist_ok=True)
    os.mkfifo(fifo)
    reader_fd = os.open(fifo, os.O_RDONLY | os.O_NONBLOCK)
    fh = None
    try:
        fh = sw._open_gil_backstop_file(fifo)
        assert fh is not None
        assert fh.name == os.devnull
        fh.write(b"probe-bytes")
        fh.flush()
        try:
            data = os.read(reader_fd, 64)
        except BlockingIOError:
            data = b""
        assert data == b""
    finally:
        if fh is not None:
            fh.close()
        os.close(reader_fd)


def test_loop_watchdog_false_arms_neither_guard(monkeypatch) -> None:
    monkeypatch.setattr("gateway.run._load_gateway_config", dict)
    monkeypatch.setattr("hermes_state_loop_guard.install_from_config", lambda _cfg: None)
    runner = SimpleNamespace(
        config=SimpleNamespace(loop_watchdog=False),
        _loop_floor_timer_handle=None,
        _loop_liveness_watchdog=None,
    )
    loop = MagicMock(spec=asyncio.AbstractEventLoop)
    with patch.object(sw.faulthandler, "dump_traceback_later") as arm:
        start_loop_liveness_guards(runner, loop)
    assert runner._loop_floor_timer_handle is None
    assert runner._loop_liveness_watchdog is None
    arm.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("outcome", ["raises", "returns_false", "early_abort", "healthy_start"])
async def test_runner_start_disarms_guards_only_when_not_running(outcome: str) -> None:
    stopped: list[str] = []
    flushed: list[str] = []

    class _FakeRunner(GatewayStartupMixin):
        def __init__(self) -> None:
            self._running = False

        async def _start_impl(self) -> bool:
            if outcome == "raises":
                raise RuntimeError("startup exploded")
            if outcome == "returns_false":
                return False
            if outcome == "healthy_start":
                self._running = True
                return True
            # Early abort (e.g. fatal config exit 78): returns True with _running=False.
            return True

        def _stop_loop_liveness_guards(self) -> None:
            stopped.append("stopped")

        async def _start_flush_runtime_status(self) -> None:
            flushed.append("flushed")

    runner = _FakeRunner()
    if outcome == "raises":
        with pytest.raises(RuntimeError, match="startup exploded"):
            await runner.start()
    else:
        await runner.start()

    assert stopped == ([] if outcome == "healthy_start" else ["stopped"])
    assert flushed == ["flushed"]


def test_sub_threshold_strikes_warn_and_unexpected_schedule_error_logs_error(caplog) -> None:
    caplog.set_level(logging.DEBUG, logger="gateway.shutdown_watchdog")

    # 1) Miss twice out of max_strikes=3, then succeed on 3rd probe -> WARNING for 1/3 and 2/3.
    loop1 = MagicMock(spec=asyncio.AbstractEventLoop)
    recovered = threading.Event()
    calls = 0

    def miss_twice_then_hit(cb) -> None:
        nonlocal calls
        calls += 1
        if calls >= 3:
            cb()
            recovered.set()

    loop1.call_soon_threadsafe.side_effect = miss_twice_then_hit
    h1 = sw.start_loop_liveness_watchdog(loop1, probe_interval=0.02, probe_timeout=0.05, max_strikes=3)
    assert h1 is not None
    assert recovered.wait(3.0)
    h1.stop()
    h1.join(3.0)
    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert any("1/3" in msg for msg in warnings), warnings
    assert any("2/3" in msg for msg in warnings), warnings

    # 2) RuntimeError (closed loop) stays quiet and triggers on_loop_closed.
    caplog.clear()
    closed_calls: list[str] = []
    loop2 = MagicMock(spec=asyncio.AbstractEventLoop)
    loop2.call_soon_threadsafe.side_effect = RuntimeError("Event loop is closed")
    h2 = sw.start_loop_liveness_watchdog(
        loop2, probe_interval=0.01, probe_timeout=0.01, max_strikes=3,
        on_loop_closed=lambda: closed_calls.append("closed"),
    )
    assert h2 is not None
    h2.join(3.0)
    assert closed_calls == ["closed"]
    assert not [r for r in caplog.records if r.levelno >= logging.ERROR]

    # 3) Non-RuntimeError logs at ERROR.
    caplog.clear()
    loop3 = MagicMock(spec=asyncio.AbstractEventLoop)
    loop3.call_soon_threadsafe.side_effect = ValueError("unexpected failure")
    h3 = sw.start_loop_liveness_watchdog(loop3, probe_interval=0.01, probe_timeout=0.01, max_strikes=3)
    assert h3 is not None
    h3.join(3.0)
    assert any(r.levelno == logging.ERROR for r in caplog.records)
