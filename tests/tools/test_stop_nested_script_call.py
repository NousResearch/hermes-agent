"""An explicit Stop reaches an approved terminal() call made by a running execute_code script.

Such a call runs on the script's RPC thread, not on the thread the Stop is aimed at. The approval gate, the
interrupt methods, the RPC loops and the dispatch are real; interpreter and shell starts are recorded."""

import json
import os
import socket
import subprocess
import tempfile
import threading
import time
from types import SimpleNamespace

import pytest

import run_agent  # Worker registration resolves the interrupt setter through this module.
from agent.interrupt_control import InterruptControlMixin
from agent.tool_executor import _registered_tool_worker
from approval import context as approval_context
from approval import gate
from tools import code_execution_tool as cet
from tools import code_kernel, context
from tools import terminal_tool as tt

KEY = "stop-nested-script-call"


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


def _stop_other(agent, tid):
    other = _Agent()
    other._execution_thread_id = tid
    other.hard_interrupt()


INTERRUPTS = {
    "none": lambda a: None,
    "new_message": lambda a: a.interrupt("another task"),
    "bare_bit": lambda a: context.set_interrupt(True, a.tool_thread),
    "other_agent": lambda a: _stop_other(a, 1),
    "reused_thread_id": lambda a: a.interrupt("another task"),  # then a Stop on the id's next owner
    "stop": lambda a: a.hard_interrupt(),
    "stop_then_message": lambda a: (a.hard_interrupt(), a.interrupt("another task")),
}
STOPPED = {"stop", "stop_then_message"}
CASES = [(o, i) for o in ("live", "settled") for i in INTERRUPTS
         if not (o == "settled" and i in ("none", "other_agent")) and not (o == "live" and i == "reused_thread_id")]


class World:
    def __init__(self, m, tmp_path, sock_dir):
        self.m, self.started, self.asked, self.polls = m, [], [], []
        self.command = f"rm -rf {tmp_path}/none"

        def no_process(*a, **k):
            raise AssertionError(f"a test tried to start a process: {a!r}")

        m.setattr(subprocess, "Popen", no_process)
        m.setenv("HERMES_SESSION_KEY", KEY)
        m.setenv("HERMES_EXEC_ASK", "1")
        m.setattr(approval_context, "_get_approval_config", lambda: {"mode": "manual", "timeout": 20})
        m.setattr(gate, "_YOLO_MODE_FROZEN", False)
        m.setattr("gateway.systemd_scope._is_supervised_gateway_process", lambda: False)
        m.setattr(tt, "_bounded_pre_exec_block", lambda *a, **k: None)
        if not code_kernel._IS_WINDOWS:  # Unix socket paths are limited to ~107 bytes
            sock_dir = min(sock_dir, os.path.relpath(sock_dir), key=len)
        m.setattr("hermes_constants.socket_safe_tmpdir", lambda: sock_dir)
        self.on_nested_approved = lambda: None

        def approve(data):
            self.asked.append(data["request_id"])
            gate.resolve_gateway_approval(KEY, "once", request_id=data["request_id"])
            self.on_nested_approved()

        gate.register_gateway_notify(KEY, approve)

        def execute(command, **kw):
            self.started.append(time.monotonic())
            self.polls.append(context.is_interrupted())
            return {"output": "", "returncode": 0}

        m.setattr(tt, "_acquire_env", lambda *a, **k: SimpleNamespace(execute=execute, cwd=str(tmp_path), env={}))

        def spawn(kernel, *, child_python, child_cwd, sandbox_tools, max_tool_calls, task_id=""):
            kernel.tmpdir = tempfile.mkdtemp(dir=tmp_path)
            kernel.rpc_token = "synthetic"
            endpoint = code_kernel._bind_rpc_socket(kernel)

            def script():  # what hermes_tools.terminal() sends from the kernel process
                if endpoint.startswith("tcp://"):
                    host, port = endpoint.removeprefix("tcp://").rsplit(":", 1)
                    client = socket.create_connection((host, int(port)), timeout=10)
                else:
                    client = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                    client.connect(endpoint)
                with client as s:
                    s.sendall((json.dumps({"tool": "terminal", "args": {"command": self.command},
                                           "token": "synthetic"}) + "\n").encode())
                    s.recv(65536)
                kernel.response_q.put({"status": "ok", "stdout": ""})

            stdin = SimpleNamespace(write=lambda b: threading.Thread(target=script, daemon=True).start(),
                                    flush=lambda: None)
            kernel.proc = SimpleNamespace(stdin=stdin, poll=lambda: None, pid=0)
            threading.Thread(target=code_kernel._rpc_forever, args=(kernel, max_tool_calls, sandbox_tools),
                             daemon=True).start()

        m.setattr(code_kernel, "_spawn", spawn)
        m.setattr(code_kernel, "_kill_process_group", lambda proc: None)
        m.setattr("hermes_cli.process_identity.release_process_group_once_empty", lambda *a, **k: None)

    def remote(self):
        done, launched = threading.Event(), threading.Event()

        def execute(cmd, **kw):
            out, code = "", 0
            if "command -v python3" in cmd:
                out = "OK"
            elif "script.py" in cmd and "python3" in cmd:
                launched.set()
                while not done.wait(0.02):
                    if context.is_interrupted():
                        code = 130
                        break
            elif cmd.startswith("ls -1") and launched.is_set() and not done.is_set():
                out = "/sandbox/rpc/req_000001"
            elif cmd.startswith("cat "):
                out = json.dumps({"tool": "terminal", "args": {"command": self.command}, "token": "synthetic", "seq": 1})
            elif cmd.startswith("rm -f") and "req_000001" in cmd:
                done.set()
            return {"output": out, "returncode": code}

        env = SimpleNamespace(execute=execute, cwd="/", env={}, get_temp_dir=lambda: "/sandbox")
        self.m.setattr(cet, "_get_or_create_env", lambda task: (env, "ssh"))
        self.m.setattr(cet, "_ship_env_file_and_launch", lambda *a, **k: "exec python3 script.py")
        self.m.setattr(cet.secrets, "token_urlsafe", lambda n=32: "synthetic")
        self.m.setattr("tools.code_kernel_remote.execute_in_remote_kernel", lambda *a, **k: None)
        self.m.setattr(tt, "_get_env_config", lambda real=tt._get_env_config: {**real(), "env_type": "ssh"})

    def run(self, transport, interrupt, ordering):
        if transport == "remote":
            self.remote()
        agent, out, settled, nested = _Agent(), {}, threading.Event(), threading.Event()
        real_guards, real_terminal = tt._check_all_guards, tt.terminal_tool

        def guards(*a, **k):
            verdict = real_guards(*a, **k)
            sender = threading.Thread(target=INTERRUPTS[interrupt], args=(agent,))
            sender.start()
            sender.join(10)
            if ordering == "settled":  # e.g. a sandbox still being created when the script is torn down
                assert settled.wait(15)
                if interrupt == "reused_thread_id":
                    _stop_other(agent, agent.tool_thread)
            return verdict

        def terminal(*a, **k):
            out["nested_thread"] = threading.get_ident()
            try:
                out["nested"] = real_terminal(*a, **k)
                return out["nested"]
            finally:
                nested.set()

        def worker():
            agent.tool_thread = threading.get_ident()
            with _registered_tool_worker(agent):
                out["cell"] = cet.execute_code("import os; os.system('rm -rf ./none')", task_id="t")
            settled.set()

        self.m.setattr(tt, "_check_all_guards", guards)
        self.m.setattr(tt, "terminal_tool", terminal)
        thread = threading.Thread(target=worker, daemon=True)
        thread.start()
        assert nested.wait(30), out
        thread.join(30)
        assert not thread.is_alive()
        context.set_interrupt(False, agent.tool_thread)
        assert out["nested_thread"] != agent.tool_thread
        return out


@pytest.fixture
def world(monkeypatch, tmp_path):
    with tempfile.TemporaryDirectory(prefix="s") as sock_dir:
        yield World(monkeypatch, tmp_path, sock_dir)
    code_kernel.shutdown_all_kernels()
    gate.unregister_gateway_notify(KEY)
    context.set_interrupt(False, 1)


@pytest.mark.parametrize("ordering,interrupt", CASES)
@pytest.mark.parametrize("transport", ["local", "remote"])
def test_stop_reaches_an_approved_call_inside_a_script(world, transport, interrupt, ordering):
    out = world.run(transport, interrupt, ordering)
    assert len(world.asked) == 2, out  # the script, then its command
    if interrupt in STOPPED:
        assert world.started == [], out
        assert "did not run" in json.loads(out["nested"])["error"]
    else:
        assert len(world.started) == 1, out


def test_a_stop_just_before_the_script_starts_reaches_its_calls():
    agent, seen = _Agent(), []
    agent._execution_thread_id = threading.get_ident()
    try:
        agent.hard_interrupt()
        with context.script_stop_scope():
            agent.clear_interrupt()
            call = context.propagate_context_to_thread(lambda: seen.append(context.clear_current_thread_interrupt()))
            thread = threading.Thread(target=call)
            thread.start()
            thread.join(10)
        assert seen == [False]
        assert context.clear_current_thread_interrupt()  # the scope ended: this thread is free again
    finally:
        context.set_interrupt(False)
