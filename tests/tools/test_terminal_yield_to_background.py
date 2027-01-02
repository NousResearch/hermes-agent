"""A user message sent while a foreground terminal command runs must not wait for the command.

``AIAgent.redirect()`` during tool execution degrades to ``steer()``, whose delivery rides
the tool result — so a long foreground command (a 5-minute ``sleep`` poller, a build) parked
the user's message until it exited. Now redirect() also asks the tool workers to YIELD: the
local terminal backend hands the still-running process to the process registry as a
notify-on-complete background session and returns immediately, without killing it.
"""
import json
import os
import threading
import time
from pathlib import Path

import pytest

from agent.interrupt_control import InterruptControlMixin
from tools import context as interrupt_mod
from terminal_backends.process_registry import process_registry
from tests.waiting import wait_until
from tools.builtin.files.tracking import programmatic_file_read
from tools.terminal_tool import terminal_tool
from tools.terminal_tool_background import foreground_yield_kwargs

pytestmark = pytest.mark.platforms("linux")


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


@pytest.mark.live_system_guard_bypass
def test_redirect_mid_command_yields_it_to_background_without_killing_it(tmp_path, monkeypatch):
    """Real signal delivery is required: the registry SIGTERMs the shell first, so its
    ``sleep`` child is reparented to init before the registry reaps it from the descendant
    snapshot — the conftest guard's parent-chain walk can no longer see it under the test PID."""
    import psutil

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    agent = _Agent()
    res = {}

    def worker():
        with agent._tool_worker_threads_lock:
            agent._tool_worker_threads.add(threading.current_thread().ident)
        t0 = time.monotonic()
        res["result"] = json.loads(terminal_tool("echo started; sleep 60; echo done", task_id="yield-test", timeout=90))
        res["elapsed"] = time.monotonic() - t0

    t = threading.Thread(target=worker, daemon=True)
    t.start()
    time.sleep(1.5)
    assert agent.redirect("also, check the session ids") is True
    assert agent._pending_steer == "also, check the session ids"  # still delivered as a steer

    t.join(timeout=15)
    assert not t.is_alive(), "terminal tool still blocked on the command after redirect()"
    r = res["result"]
    try:
        assert r["status"] == "yielded_to_background"
        assert r["exit_code"] is None and "started" in r["output"]
        assert r["notify_on_complete"] is True
        # The process is alive and tracked: poll/wait/kill and the completion notification work.
        assert os.path.exists(f"/proc/{r['pid']}")
        assert process_registry.poll(r["session_id"])["status"] == "running"
        assert not interrupt_mod.consume_yield(t.ident)
        descendants = psutil.Process(r["pid"]).children(recursive=True)
        assert descendants, "the yielded shell should still own its sleep child"
    finally:
        killed = process_registry.kill_process(r["session_id"])
    assert killed["status"] == "killed", killed
    # The shell exits on SIGTERM before its child does; the orphaned child must still be reaped.
    assert not any(process_registry._proc_alive(p) for p in descendants), "orphaned descendant survived kill"
    evt = process_registry.completion_queue.get(timeout=5)
    assert evt["session_id"] == r["session_id"]


@pytest.mark.live_system_guard_bypass
def test_yielded_output_gets_the_completed_result_processing(tmp_path, monkeypatch):
    """Output printed before the yield reaches the model ANSI-stripped and redacted, exactly as
    in a completed result: the early return used to hand back the raw capture (#160036)."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr("agent.redact._REDACT_ENABLED", True)
    from terminal_backends import environment_output

    secret = "sk-proj-" + "Zq8xR2vT9mW4nB7kL1pS6dF3hJ0cY5gA"
    captured = threading.Event()
    real_append = environment_output._BoundedOutputCollector.append

    def append(self, text):  # the real collector, plus a signal once the secret is in its buffer
        real_append(self, text)
        if secret in text:
            captured.set()

    monkeypatch.setattr(environment_output._BoundedOutputCollector, "append", append)
    res = {}

    def worker():
        res["result"] = json.loads(terminal_tool(
            f"printf '\\033[31mkey {secret}\\033[0m\\n'; sleep 60", task_id="yield-redact", timeout=90))

    t = threading.Thread(target=worker, daemon=True)
    t.start()
    assert captured.wait(timeout=15), "the output collector never received the secret"
    interrupt_mod.request_yield(t.ident)
    t.join(timeout=15)
    assert not t.is_alive(), "terminal tool still blocked on the command after the yield request"
    r = res["result"]
    try:
        assert r["status"] == "yielded_to_background"
        assert r["output"].startswith("key ") and secret not in r["output"], r["output"]
        assert "\x1b" not in r["output"], r["output"]
    finally:
        assert process_registry.kill_process(r["session_id"])["status"] == "killed"
    process_registry.completion_queue.get(timeout=5)


def test_yield_request_without_steer_leaves_foreground_wait_alone():
    """No yield handler (internal env.execute consumers) -> the request is ignored and the
    command runs to completion; an unrelated stale yield bit must not leak into it either."""
    from terminal_backends.local import LocalEnvironment

    env = LocalEnvironment()
    try:
        interrupt_mod.request_yield(threading.current_thread().ident)
        result = env.execute("echo alpha; sleep 0.3; echo omega", timeout=10)
        assert result["returncode"] == 0
        assert "omega" in result["output"]
    finally:
        interrupt_mod.consume_yield(threading.current_thread().ident)
        env.cleanup()


def test_carried_over_yield_lets_a_quick_command_finish(tmp_path, monkeypatch):
    """A redirect's yield now carries to later tools in the batch, so it is already pending when a
    command starts. A sub-second command must still return its output, not a background handle."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    res = {}

    def worker():
        interrupt_mod.request_yield(threading.current_thread().ident)
        try:
            res["result"] = json.loads(terminal_tool("sleep 0.3; echo quick", task_id="yield-grace", timeout=30))
        finally:
            interrupt_mod.consume_yield(threading.current_thread().ident)

    t = threading.Thread(target=worker, daemon=True)
    t.start()
    t.join(timeout=30)
    assert res["result"].get("status") != "yielded_to_background", res["result"]
    assert res["result"]["exit_code"] == 0 and "quick" in res["result"]["output"]


@pytest.mark.live_system_guard_bypass
@pytest.mark.parametrize("enabled", [True, False])
def test_background_on_timeout_moves_a_late_command_instead_of_killing_it(tmp_path, monkeypatch, enabled):
    """terminal.background_on_timeout: a command still running at its timeout keeps running as a
    notify-on-complete background session; with the setting off the timeout still kills it (124)."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setenv("TERMINAL_BACKGROUND_ON_TIMEOUT", "true" if enabled else "false")
    r = json.loads(terminal_tool("echo started; sleep 30; echo done", task_id=f"timeout-bg-{enabled}", timeout=2))
    if not enabled:
        assert r["exit_code"] == 124 and "timed out" in r["output"]
        return
    try:
        assert r["status"] == "yielded_to_background", r
        assert "started" in r["output"] and "timeout" in r["note"]
        assert process_registry.poll(r["session_id"])["status"] == "running"
    finally:
        assert process_registry.kill_process(r["session_id"])["status"] == "killed"


def test_timeout_handoff_takes_a_redirect_that_raced_the_deadline():
    """A user message landing as the deadline passes is spent on this handover: the thread's next
    command must not be moved to the background by it, and the note is the one about the message."""
    from terminal_backends.local import LocalEnvironment

    env = LocalEnvironment()
    tid = threading.current_thread().ident
    proc = env._run_bash("sleep 30")
    try:
        interrupt_mod.request_yield(tid)
        result = env._wait_for_process(
            proc, timeout=-1, watch_interrupt_tid=tid, background_on_timeout=True,
            yield_handler=lambda _proc, output, _held_back: {"yielded_session_id": "p", "output": output})
        assert result["yielded_session_id"] == "p" and "timed_out" not in result
        assert not interrupt_mod.consume_yield(tid)
    finally:
        interrupt_mod.consume_yield(tid)
        env._kill_process(proc)
        env.cleanup()


@pytest.mark.live_system_guard_bypass
def test_a_handed_over_command_is_masked_and_never_rewrites_the_session_shell_state(tmp_path, monkeypatch):
    """The partial output gets the same masking as a finished command's (spill file included), and when
    the command ends it leaves the exports the agent made meanwhile alone."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setenv("TERMINAL_BACKGROUND_ON_TIMEOUT", "true")
    secret = "sk-proj-abcdefghijklmnopqrstuvwxyz123456"
    gate = tmp_path / "gate"

    def run(command, **kw):
        return json.loads(terminal_tool(command, task_id="handover-state", **kw))

    run("export PROBE_COLOR=old")
    r = run(f"echo OPENAI_API_KEY={secret}; seq 1 40000; while [ ! -e {gate} ]; do sleep 0.05; done", timeout=2)
    try:
        assert r["status"] == "yielded_to_background", r
        assert "OPENAI_API_KEY" in r["output"] and secret not in r["output"]
        spilled = Path(r["full_output_path"]).read_text(encoding="utf-8")
        assert "\n20000\n" in spilled and secret not in spilled
        run("export PROBE_COLOR=new")
    finally:
        gate.touch()
    wait_until(lambda: process_registry.poll(r["session_id"])["status"] == "exited", timeout=20,
               what="the handed-over command to end")
    assert run("echo color=$PROBE_COLOR")["output"] == "color=new"
    assert "__HERMES_" not in json.dumps(process_registry.read_log(r["session_id"]))


def test_timeout_handover_is_off_where_nobody_waits_for_the_result(monkeypatch):
    """An execute_code script reads the result as final and a Kanban turn ends too soon: both keep the
    kill. An ordinary session is the control."""
    monkeypatch.setenv("TERMINAL_BACKGROUND_ON_TIMEOUT", "true")

    def hands_over():
        return foreground_yield_kwargs("sleep 9", env_type="local", cwd=None, effective_task_id="t", task_id="t",
                                       session_key="").get("background_on_timeout", False)

    assert hands_over()
    with programmatic_file_read():
        assert not hands_over()
    monkeypatch.setattr("gateway.session_finite.is_finite_turn", lambda: True)
    assert hands_over()
    monkeypatch.setenv("HERMES_KANBAN_TASK", "t_1")
    assert not hands_over()
