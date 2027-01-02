"""Tests for process wait timeout-result clarity (not-an-error semantics)."""

import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from terminal_backends.process_registry import ProcessRegistry

ROOT = Path(__file__).resolve().parents[2]

@pytest.fixture
def registry(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / ".hermes"))
    return ProcessRegistry()

def _spawn_sleeper(registry, notify=False):
    session = registry.spawn_local("sleep 30", cwd="/tmp", task_id="t-waitclar")
    session.notify_on_complete = notify
    return session.id

class TestWaitTimeoutClarity:
    def test_wait_timeout_marks_process_running(self, registry):
        sid = _spawn_sleeper(registry)
        try:
            r = registry.wait(sid, timeout=1)
            assert r["status"] == "timeout"
            assert r["process_running"] is True
        finally:
            registry.kill_process(sid)

    def test_clamped_wait_keeps_clamp_note_and_running_semantics(self, registry, monkeypatch):
        monkeypatch.setenv("TERMINAL_TIMEOUT", "1")
        sid = _spawn_sleeper(registry)
        try:
            r = registry.wait(sid, timeout=600)
            assert r["status"] == "timeout"
            assert r["process_running"] is True
        finally:
            registry.kill_process(sid)

    def test_exited_process_unaffected(self, registry):
        session = registry.spawn_local("true", cwd="/tmp", task_id="t-waitclar")
        r = registry.wait(session.id, timeout=10)
        assert r["status"] == "exited"
        assert "process_running" not in r

class TestWaitYieldRelease:
    """A mid-turn steer/redirect (request_yield on the tool-worker tid) releases a
    process wait instead of parking the user's message behind it (kimi-code#3697 class)."""

    def test_yield_releases_wait_and_keeps_process_running(self, registry):
        import threading
        import time

        from tools.context import request_yield

        sid = _spawn_sleeper(registry)
        try:
            result = {}

            def waiter():
                result["r"] = registry.wait(sid, timeout=15)

            t = threading.Thread(target=waiter)
            t.start()
            time.sleep(0.3)
            request_yield(t.ident)
            t.join(5)
            assert not t.is_alive(), "wait did not release within 5s of the yield request"
            r = result["r"]
            assert r["status"] == "interrupted"
            assert r["process_running"] is True
            # The process was not killed and the yield bit was consumed.
            assert registry.poll(sid)["status"] == "running"
            from tools.context import consume_yield
            assert not consume_yield(t.ident)
        finally:
            registry.kill_process(sid)

    def test_redirect_during_an_earlier_tool_releases_a_later_wait(self, registry):
        """The redirect's yield fans out to the tids running at that moment; a tool that ignores
        it (execute_code) exits and drops the bit, so the batch's next tool (a process wait) used
        to park the user's message for its whole window. The pending steer
        now carries the yield to later workers until it is drained."""
        import threading
        import time

        from agent.interrupt_control import InterruptControlMixin
        from agent.tool_executor import _registered_tool_worker
        from tests.waiting import wait_until

        class _Agent(InterruptControlMixin):
            _executing_tools = True
            _interrupt_requested = False
            _pending_steer = None
            _pending_redirect = None
            api_mode = "chat_completions"

            def __init__(self):
                self._pending_steer_lock = threading.Lock()
                self._pending_redirect_lock = threading.Lock()
                self._tool_worker_threads = set()
                self._tool_worker_threads_lock = threading.Lock()
                self._execution_thread_id = None

        agent = _Agent()
        sid = _spawn_sleeper(registry)

        def run_worker(body):
            out = {}

            def target():
                with _registered_tool_worker(agent):
                    out["r"] = body()

            t = threading.Thread(target=target)
            t.start()
            return t, out

        try:
            redirected = threading.Event()
            earlier, _ = run_worker(lambda: redirected.wait(5))  # a tool that never consumes yields
            wait_until(lambda: agent._tool_worker_threads, timeout=5)
            assert agent.redirect("stop waiting, answer me") is True
            redirected.set()
            earlier.join(5)

            t0 = time.monotonic()
            later, out = run_worker(lambda: registry.wait(sid, timeout=15))
            later.join(5)
            assert not later.is_alive(), "later wait parked the redirect"
            assert out["r"]["status"] == "interrupted" and time.monotonic() - t0 < 5

            # Once the steer is drained, the next batch's waits are not released by it.
            assert agent._drain_pending_steer() == "stop waiting, answer me"
            after, out = run_worker(lambda: registry.wait(sid, timeout=1))
            after.join(5)
            assert out["r"]["status"] == "timeout"
        finally:
            registry.kill_process(sid)


class TestWaitUntil:
    """``wait(until=...)`` ends when the awaited text is printed; each match uses up the output before it."""

    def test_returns_while_the_process_runs_and_each_print_matches_once(self, registry, tmp_path, monkeypatch):
        session = registry.spawn_local(
            r"printf '\033[38;2;80;250;123mlist\033[0mening\nlistening\n'; sleep 30", cwd=str(tmp_path), task_id="t-until")
        try:
            results = [registry.wait(session.id, timeout=t, until="listening") for t in (20, 20, 1)]
            assert [r["status"] for r in results] == ["matched", "matched", "timeout"]
            assert results[0]["process_running"] is True and not session.exited
            # Logs after the match push it out of the tail: the shown part starts at the matched line, and its
            # end goes through neither a secret nor a colour code.
            for edge in ("ghp_" + "A1b2" * 9, "\033[38;2;80;250;123m"):
                line = "\033[32mready on :4321\033[0m\n"
                session.append_output(line + "log " * ((990 - len(line)) // 4) + edge + " more" * 600 + "\n")
                shown = registry.wait(session.id, timeout=5, until="ready on")["output"]
                assert shown.startswith("ready on :4321\nlog ") and len(shown) > 900
                assert not any(part in shown for part in ("ghp_", "38;2", "\033"))
        finally:
            registry.kill_process(session.id)
        # Exited, its reader still draining: the exit is the answer, not a match.
        session.append_output("ready on :4321\n")
        draining = iter((True, False))
        monkeypatch.setattr(registry, "_reader_finalizing", lambda _session: next(draining))
        assert registry.wait(session.id, timeout=5, until="ready on")["status"] == "exited"

    def test_matches_output_of_a_sandbox_process(self, registry, tmp_path):
        from terminal_backends.local import LocalEnvironment

        session = registry.spawn_via_env(
            LocalEnvironment(cwd=str(tmp_path)), "echo listening; sleep 30", cwd=str(tmp_path), task_id="t-until-env")
        try:
            assert registry.wait(session.id, timeout=20, until="listening")["status"] == "matched"
        finally:
            registry.kill_process(session.id)

    @pytest.mark.platforms("posix")
    def test_the_next_turns_worker_does_not_match_the_same_line_again(self, tmp_path):
        """Each managed turn is a new process that reads the output log from the start."""
        home, rebuild = tmp_path / "home", tmp_path / "rebuild"
        home.mkdir()
        env = {k: v for k, v in os.environ.items() if k not in ("HERMES_HOME", "PYTHONPATH")}
        env.update(HERMES_HOME=str(home), PYTHONPATH=str(ROOT))

        def turn(body):
            code = ("import json, os, pathlib\nfrom agent import runtime_session_store\n"
                    "runtime_session_store._worker_process = True\n"
                    f"from terminal_backends.process_registry import process_registry as r\n{body}\nos._exit(0)\n")
            out = subprocess.run([sys.executable, "-c", code], env=env, cwd=ROOT, capture_output=True, text=True,
                                 encoding="utf-8", timeout=90, check=False)
            return json.loads(out.stdout.strip().splitlines()[-1])

        command = f"echo Compiled; until [ -e {rebuild} ]; do sleep 0.1; done; echo Compiled; sleep 60"
        sid, first = turn(f"s = r.spawn_local({command!r}, cwd={str(tmp_path)!r})\n"
                          "print(json.dumps([s.id, r.wait(s.id, timeout=30, until='Compiled')['status']]), flush=True)")
        again, rebuilt = turn(
            f"r.recover_from_checkpoint()\nold = r.wait({sid!r}, timeout=3, until='Compiled')['status']\n"
            f"pathlib.Path({str(rebuild)!r}).touch()\nnew = r.wait({sid!r}, timeout=30, until='Compiled')['status']\n"
            f"r.kill_process({sid!r})\nprint(json.dumps([old, new]), flush=True)")
        assert (first, again, rebuilt) == ("matched", "timeout", "matched")
