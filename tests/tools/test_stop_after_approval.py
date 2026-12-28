"""An explicit Stop that lands after the user approved a call, but before the call starts, wins.

The approval gate and the agent's interrupt methods are real; execution is recorded, never performed."""

import json
import subprocess
import threading
from types import SimpleNamespace

import pytest

import run_agent
import tools.browser_use_cli as bu_cli
from agent.interrupt_control import InterruptControlMixin
from agent.turn_context import _bind_interrupt_scope
from agent.turn_facade import _close_turn
from approval import context as approval_context
from approval import gate
from tools import context, terminal_tool as tt

KEY = "stop-after-approval"


class _Agent(InterruptControlMixin):
    def __init__(self):
        self._pending_redirect_lock = threading.RLock()
        self._active_children_lock = threading.RLock()
        self._active_children = []
        self._hard_interrupt_requested = threading.Event()
        self._tool_worker_threads, self._tool_worker_threads_lock = set(), threading.Lock()
        self._execution_thread_id = self.tool_thread = None
        self._interrupt_requested = False
        self.quiet_mode = True


INTERRUPTS = {
    "none": lambda a: None,
    "new_message": lambda a: a.interrupt("another task"),
    "bare_bit": lambda a: context.set_interrupt(True, a.tool_thread),
    "stop": lambda a: a.hard_interrupt(),
    "stop_then_message": lambda a: (a.hard_interrupt(), a.interrupt("another task")),
    "stop_cleared": lambda a: (a.hard_interrupt(), a.clear_interrupt()),
}
STOPPED = {"stop", "stop_then_message"}
PATHS = ("terminal", "terminal_background", "code_local", "code_remote", "browser", "browser_setup")


@pytest.fixture
def world(monkeypatch, tmp_path):
    """``run(path, interrupt, tracked)`` -> (dispatches, result, approvals asked, interrupt bit afterwards)."""
    started, asked, routed, choice = [], [], [], ["once"]

    def no_process(*a, **k):
        raise AssertionError(f"a test tried to start a process: {a!r}")

    monkeypatch.setattr(subprocess, "Popen", no_process)
    monkeypatch.setenv("HERMES_SESSION_KEY", KEY)
    monkeypatch.setenv("HERMES_EXEC_ASK", "1")
    monkeypatch.setattr(approval_context, "_get_approval_config", lambda: {"mode": "manual", "timeout": 20})
    monkeypatch.setattr(gate, "_YOLO_MODE_FROZEN", False)

    def approve(data):
        asked.append(data["request_id"])
        gate.resolve_gateway_approval(KEY, choice[0], request_id=data["request_id"])

    gate.register_gateway_notify(KEY, approve)

    def execute(command, **kw):
        started.append("terminal")
        return {"output": "", "returncode": 130 if context.is_interrupted() else 0}

    monkeypatch.setattr(tt, "_acquire_env", lambda *a, **k: SimpleNamespace(execute=execute, cwd=str(tmp_path), env={}))
    monkeypatch.setattr(tt, "_bounded_pre_exec_block", lambda *a, **k: None)
    monkeypatch.setattr(tt, "spawn_background_process",
                        lambda **k: started.append("terminal_background") or json.dumps({"exit_code": 0, "error": None}))
    monkeypatch.setattr("tools.code_kernel.execute_in_session_kernel",
                        lambda *a, **k: started.append("code_local") or "{}")
    monkeypatch.setattr("tools.code_execution_tool._execute_remote",
                        lambda *a, **k: started.append("code_remote") or "{}")
    monkeypatch.setattr("gateway.systemd_scope._is_supervised_gateway_process", lambda: False)
    monkeypatch.setattr(bu_cli, "_find_cli", lambda: ["recorded-browser-cli"])
    monkeypatch.setattr(bu_cli, "_own_harness_daemon", lambda env: True)

    def record_browser_run(cmd, code, *a, **k):
        if "window.location.href" not in code:  # the landed-URL probe is observation, not a call
            started.append("browser")
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(bu_cli, "_run_cli_killing_process_group", record_browser_run)

    def run(path, interrupt, tracked, answer="once"):
        agent, out = _Agent(), {}
        choice[0] = answer

        def signal():
            sender = threading.Thread(target=INTERRUPTS[interrupt], args=(agent,))
            sender.start()
            sender.join(10)

        def after(real, when):
            def call(*a, **k):
                result = real(*a, **k)
                if when:
                    signal()
                return result
            return call

        def route(env, *a):
            routed.append(path)
            return dict(env), None, False, bu_cli._live_generation()

        in_setup = path == "browser_setup"
        with monkeypatch.context() as m:
            m.setattr(tt, "_check_all_guards", after(tt._check_all_guards, True))
            m.setattr(gate, "check_execute_code_guard", after(gate.check_execute_code_guard, True))
            m.setattr(bu_cli, "check_execute_code_guard", after(bu_cli.check_execute_code_guard, not in_setup))
            m.setattr(bu_cli, "_route_exec_current",
                      after(route, in_setup))
            if path == "code_remote":
                m.setattr(tt, "_get_env_config", lambda real=tt._get_env_config: {**real(), "env_type": "ssh"})

            def worker():
                agent.tool_thread = threading.get_ident()
                if tracked:  # how the tool executor runs a call: on a worker, not the turn's own thread
                    agent._tool_worker_threads.add(agent.tool_thread)
                else:
                    agent._execution_thread_id = agent.tool_thread
                try:
                    if path.startswith("terminal"):
                        out["result"] = tt.terminal_tool(command=f"rm -rf {tmp_path}/none",
                                                         background=path.endswith("background"))
                    elif path.startswith("code"):
                        from tools.code_execution_tool import execute_code
                        out["result"] = execute_code("import os; os.system('rm -rf ./none')", task_id="t")
                    else:
                        out["result"] = bu_cli.browser_exec("import os; os.system('rm -rf ./none')", task_id="t")
                    out["bit"] = context.is_interrupted()
                finally:
                    context.set_interrupt(False)

            started.clear(), asked.clear(), routed.clear()
            thread = threading.Thread(target=worker, daemon=True)
            thread.start()
            thread.join(30)
            assert not thread.is_alive()
            if path == "browser" and interrupt in STOPPED:
                assert not routed, "a stopped call must not set up a browser"
        return list(started), out["result"], len(asked), out["bit"]

    yield run
    gate.unregister_gateway_notify(KEY)
    gate.clear_session(KEY)


@pytest.mark.parametrize("tracked", [True, False], ids=["worker", "turn_thread"])
@pytest.mark.parametrize("interrupt", INTERRUPTS)
@pytest.mark.parametrize("path", PATHS)
def test_only_an_explicit_stop_outranks_an_earlier_approval(world, path, interrupt, tracked):
    started, result, asked, bit = world(path, interrupt, tracked)
    assert asked == 1, result
    if interrupt in STOPPED:
        assert started == [], result
        assert "did not run" in json.loads(result)["error"]
        assert bit, "the stop must stay visible to the rest of the turn"
    else:
        assert len(started) == 1, result


@pytest.mark.parametrize("path", PATHS)
def test_an_explicit_stop_outranks_a_saved_grant(world, path):
    assert len(world(path, "none", True, answer="session")[0]) == 1
    started, result, asked, _bit = world(path, "stop", True)
    assert asked == 0, "the grant covers the second call"
    assert started == [], result
    assert "did not run" in json.loads(result)["error"]
    assert len(world(path, "new_message", True)[0]) == 1, "a new message is not a stop"


def test_stopping_an_idle_agent_leaves_the_next_turn_on_its_thread_alone():
    """Pooled gateway threads run one agent's turn after another's."""
    idle, busy = _Agent(), _Agent()
    try:
        _bind_interrupt_scope(idle, lambda: run_agent)
        idle.interrupt("late message")  # lands after the turn settled, before it closed
        _close_turn(idle, None, admitted=False)
        assert idle._interrupt_requested, "the agent keeps it for its next turn"
        assert not context.is_interrupted(), "the thread does not"

        _bind_interrupt_scope(busy, lambda: run_agent)
        idle.hard_interrupt()
        idle.clear_interrupt()
        assert not context.is_interrupted()
        busy.hard_interrupt()
        idle.clear_interrupt()
        assert context.hard_stop_pending(), "the busy agent's own stop still lands and stays"
    finally:
        context.set_interrupt(False)
