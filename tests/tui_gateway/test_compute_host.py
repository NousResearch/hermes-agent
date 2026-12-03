import contextlib
import io
import json
import pytest
import os
import queue
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

from hermes_cli.observability import shared_metrics_process
from terminal_backends import environment as base
from terminal_backends.local import LocalEnvironment
from tests.waiting import wait_until
from tui_gateway import compute_host


def _stdout_queue(proc: subprocess.Popen) -> queue.Queue[dict]:
    out: queue.Queue[dict] = queue.Queue()
    assert proc.stdout is not None

    def drain() -> None:
        for line in proc.stdout or []:
            out.put(json.loads(line))

    threading.Thread(target=drain, daemon=True).start()
    return out


def _read_json_line(out: queue.Queue[dict], timeout: float = 2.0) -> dict:
    try:
        return out.get(timeout=timeout)
    except queue.Empty as exc:
        raise AssertionError("timed out waiting for compute host JSON") from exc


@pytest.mark.platforms("linux")
def test_compute_host_line_json_hello_and_shutdown():
    repo = Path(__file__).resolve().parents[2]
    env = dict(os.environ)
    env["PYTHONPATH"] = str(repo) + os.pathsep + env.get("PYTHONPATH", "")
    proc = subprocess.Popen(
        [sys.executable, "-m", "tui_gateway.compute_host"],
        cwd=str(repo),
        env=env,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        bufsize=1,
    )
    assert proc.stdin is not None
    out = _stdout_queue(proc)
    try:
        # The hello waits behind the child's cold imports: hold it to the supervisor's own
        # budget, not a tighter one that only a quiet machine meets (~1.3s idle, 5s+ loaded).
        from tui_gateway.host_supervisor import _HELLO_TIMEOUT_SECS

        hello = _read_json_line(out, timeout=_HELLO_TIMEOUT_SECS)
        assert hello["type"] == "hello"
        assert hello["host_pid"] == proc.pid

        proc.stdin.write(json.dumps({"type": "bogus", "request_id": "b"}) + "\n")
        proc.stdin.flush()
        error = _read_json_line(out)
        assert error["type"] == "error"
        assert error["message"] == "unknown frame type: bogus"

        proc.stdin.write(json.dumps({"type": "shutdown", "request_id": "stop"}) + "\n")
        proc.stdin.flush()
        assert _read_json_line(out)["type"] == "shutdown.ack"
        proc.wait(timeout=2)
    finally:
        if proc.poll() is None:
            proc.kill()


def _group_alive(pgid: int) -> bool:
    try:
        os.killpg(pgid, 0)
    except ProcessLookupError:
        return False
    return True


@pytest.mark.platforms("linux")
def test_close_kills_a_sigterm_ignoring_command_inside_the_flush_reserve(monkeypatch, tmp_path):
    """Every close() caller exits next and shutdown() withholds only ``_FLUSH_RESERVE_SECS`` for
    close: a SIGTERM-ignoring command must die without its TERM grace eating the metrics flush."""
    flushed_at: list[float] = []
    monkeypatch.setattr(shared_metrics_process, "flush_before_hard_exit",
                        lambda: flushed_at.append(time.monotonic()) or True)
    env = LocalEnvironment(cwd=str(tmp_path))
    marker = 'trap "" TERM; sleep 3541'
    t = threading.Thread(target=lambda: env.execute(marker, timeout=600), daemon=True)
    t.start()

    def registered():
        with base._live_foreground_cond:
            return [p for _, p in base._live_foreground.values() if marker in " ".join(map(str, p.args))]

    pgid = os.getpgid(wait_until(registered, timeout=20.0, what="the command registering")[0].pid)
    host = compute_host.ComputeHost(stdout=io.StringIO(), heartbeat_secs=0)
    try:
        t0 = time.monotonic()
        host.close()
        assert flushed_at and flushed_at[0] - t0 < compute_host._FLUSH_RESERVE_SECS, (
            f"metrics flush started {flushed_at[0] - t0:.2f}s into close()")
        wait_until(lambda: not _group_alive(pgid), timeout=5.0, what="the SIGTERM-ignoring command dying")
    finally:
        with contextlib.suppress(OSError):
            os.killpg(pgid, signal.SIGKILL)
        t.join(15.0)
        env.cleanup()
