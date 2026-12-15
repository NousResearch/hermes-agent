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
from terminal_backends import environment_foreground as fg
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


def test_compute_host_profile_is_set_before_notification_poller(monkeypatch, tmp_path):
    """Real session initialization exposes the routed home before services start."""
    from types import SimpleNamespace
    from tui_gateway import server
    from tui_gateway.compute_host import ComputeHost

    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    launch_home = tmp_path / "launch"
    launch_home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(launch_home))
    agent = SimpleNamespace()
    seen = []
    def make_agent(*_args, **kwargs):
        agent._session_db = kwargs["session_db"]
        return agent

    monkeypatch.setattr(server, "_make_agent", make_agent)
    monkeypatch.setattr(server, "_hydrate_session_cwd", lambda *_args: None)
    monkeypatch.setattr(server, "_register_session_cwd", lambda *_args: None)
    monkeypatch.setattr(server, "_wire_session_agent", lambda *_args: None)
    monkeypatch.setattr(server, "_session_info", lambda *_args: {})
    monkeypatch.setattr(server, "_emit", lambda *_args: None)
    monkeypatch.setattr(server, "_schedule_mcp_late_refresh", lambda *_args: None)
    monkeypatch.setattr(server, "_start_session_services",
                        lambda _sid, _key, session: seen.append(session.get("profile_home")))
    host = ComputeHost(stdout=io.StringIO(), heartbeat_secs=0, max_workers=1)
    sid = "profile-before-poller"
    try:
        expected = []
        for profile in ("a", "b", "a"):
            profile_home = tmp_path / profile
            profile_home.mkdir(exist_ok=True)
            try:
                session = host._ensure_server_session(server, {
                    "sid": sid, "session_key": sid, "profile_home": str(profile_home)})
                expected.append(str(profile_home))
                assert seen == expected
                assert session["profile_home"] == str(profile_home)
            finally:
                server._sessions.pop(sid, None)
                if getattr(agent, "_owns_session_db", False):
                    agent._session_db.close()
                    agent._owns_session_db = False
    finally:
        # No tasks were submitted; avoid closing unrelated process-registry fixtures.
        host._executor.shutdown(wait=True)


def _group_alive(pgid: int) -> bool:
    try:
        os.killpg(pgid, 0)
    except ProcessLookupError:
        return False
    return True


@pytest.mark.platforms("linux")
def test_close_kills_a_sigterm_ignoring_command_inside_the_flush_reserve(monkeypatch, tmp_path):
    """Every close() caller exits next and shutdown() withholds only ``_FLUSH_RESERVE_SECS`` for
    close: a SIGTERM-ignoring command must be hard-killed before metrics flush without TERM grace."""
    events: list[tuple[str, float]] = []
    real_kill = LocalEnvironment._kill_process
    real_force_kill = LocalEnvironment._force_kill_process
    real_start_graceful = LocalEnvironment._start_graceful_kill

    def _spy_graceful(self, proc):
        events.append(("graceful", time.monotonic()))
        return real_kill(self, proc)

    def _spy_start_graceful(self, proc):
        events.append(("graceful", time.monotonic()))
        return real_start_graceful(self, proc)

    def _spy_force(self, proc):
        events.append(("force", time.monotonic()))
        return real_force_kill(self, proc)

    monkeypatch.setattr(LocalEnvironment, "_kill_process", _spy_graceful)
    monkeypatch.setattr(LocalEnvironment, "_start_graceful_kill", _spy_start_graceful)
    monkeypatch.setattr(LocalEnvironment, "_force_kill_process", _spy_force)
    monkeypatch.setattr(shared_metrics_process, "flush_before_hard_exit",
                        lambda: events.append(("flush", time.monotonic())) or True)

    env = LocalEnvironment(cwd=str(tmp_path))
    marker = 'trap "" TERM; sleep 3541'
    t = threading.Thread(target=lambda: env.execute(marker, timeout=600), daemon=True)
    pgid: int | None = None
    try:
        t.start()

        def registered():
            with fg._live_foreground_cond:
                return [p for _, p in fg._live_foreground.values() if marker in " ".join(map(str, p.args))]

        pgid = os.getpgid(wait_until(registered, timeout=20.0, what="the command registering")[0].pid)
        host = compute_host.ComputeHost(stdout=io.StringIO(), heartbeat_secs=0)
        t0 = time.monotonic()
        host.close()
        elapsed = time.monotonic() - t0
        kinds = [kind for kind, _ in events]
        assert "graceful" not in kinds, f"close() used graceful TERM wait instead of hard kill: {kinds}"
        assert "force" in kinds and "flush" in kinds, events
        assert kinds.index("force") < kinds.index("flush"), events
        assert elapsed < 2.0, f"close() took {elapsed:.2f}s"
        wait_until(lambda: not _group_alive(pgid), timeout=5.0, what="the SIGTERM-ignoring command dying")
    finally:
        if pgid is not None:
            with contextlib.suppress(OSError):
                os.killpg(pgid, signal.SIGKILL)
        if t.is_alive():
            t.join(15.0)
        env.cleanup()
