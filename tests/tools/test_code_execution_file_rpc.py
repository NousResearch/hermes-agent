"""Generated stubs and the production file poller over real shell/filesystem I/O."""
import concurrent.futures
import json
import os
from pathlib import Path
import subprocess
import threading
import time

import pytest

from tools.code_execution_tool import generate_hermes_tools_module
from tools.code_execution_rpc import _rpc_poll_loop


CALLS = {
    "web_search": {"query": "fixture", "limit": 3},
    "web_extract": {"urls": ["https://example.test"], "char_limit": 3000},
    "read_file": {"path": "reference", "offset": 2, "limit": 4},
    "write_file": {"path": "output", "content": "café", "cross_profile": False},
    "search_files": {"pattern": "x", "target": "files", "path": ".", "file_glob": "*.py",
                     "limit": 4, "offset": 2, "output_mode": "count", "context": 3, "order": "modified"},
    "patch": {"path": "output", "old_string": "old", "new_string": "new", "replace_all": True,
              "mode": "replace", "patch": None, "cross_profile": False},
    "terminal": {"command": "echo fixture", "timeout": 3, "workdir": "/tmp",
                 "approval_purpose": "inspect", "approval_effect": "prints", "approval_risk": "none"},
}


@pytest.mark.platforms("posix")
def test_generated_file_rpc_kwargs_correlation_and_authority(tmp_path, monkeypatch):
    from pm.shell import bash
    from tools.registry import registry
    import tools.builtin.files.tool
    import tools.web_tools
    import tools.terminal_tool

    shell = bash()
    assert shell
    rpc = tmp_path / "rpc with spaces"
    rpc.mkdir()
    monkeypatch.delenv("HERMES_RPC_DIR", raising=False)
    monkeypatch.setattr("tempfile.gettempdir", lambda: str(tmp_path))
    namespace = {}
    exec(generate_hermes_tools_module([], transport="file"), namespace)
    assert namespace["_RPC_DIR"] == str(tmp_path / "hermes_rpc")
    assert "terminal" not in namespace
    monkeypatch.setenv("HERMES_RPC_DIR", str(rpc))
    monkeypatch.setenv("HERMES_RPC_TOKEN", "right-token")
    exec(generate_hermes_tools_module(list(CALLS), transport="file"), namespace)
    seen, log, counter = [], [], [0]

    def dispatch(name, args, **kwargs):
        seen.append((name, args.copy()))
        return json.dumps({"name": name, "args": args})

    monkeypatch.setattr("tools.calls.handle_function_call", dispatch)

    class Shell:
        def execute(self, command, cwd=None, timeout=None, stdin_data=None):
            result = subprocess.run([shell, "-c", command], cwd=cwd, timeout=timeout,
                                    env=dict(os.environ), input=stdin_data or "", capture_output=True, text=True, check=False)
            assert result.returncode == 0, result.stderr
            return {"output": result.stdout}

    stop = threading.Event()
    budget = len(CALLS) + 8
    poller = threading.Thread(target=_rpc_poll_loop, args=(Shell(), str(rpc), "owner", log, counter,
                               budget, frozenset(CALLS), stop, "right-token"), daemon=True)
    poller.start()
    try:
        # Raw clients bypass stub visibility; neither missing nor wrong token may dispatch.
        for seq, token in [(9001, None), (9002, "wrong-token")]:
            request = {"seq": seq, "tool": "terminal", "args": {"command": "forbidden"}}
            if token is not None:
                request["token"] = token
            path = rpc / f"req_{seq}"
            path.write_text(json.dumps(request), encoding="utf-8")
            deadline = time.monotonic() + 5
            while path.exists() and time.monotonic() < deadline:
                stop.wait(.01)
            assert not path.exists()
            assert not (rpc / f"res_{seq:06d}").exists()
        assert seen == [] and counter == [0]
        for name, args in CALLS.items():
            blocked = {"background", "heartbeat", "pty", "notify", "notify_on_complete", "watch_patterns", "persist_on_release"} if name == "terminal" else set()
            schema_keys = set(registry.get_entry(name).schema["parameters"]["properties"]) - blocked
            assert schema_keys <= set(args), (name, schema_keys - set(args))
            assert namespace[name](**args) == {"name": name, "args": args}
        assert seen == list(CALLS.items())
        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
            results = list(pool.map(lambda i: namespace["terminal"](f"tag-{i}", 3, "/tmp"), range(8)))
        assert [r["args"]["command"] for r in results] == [f"tag-{i}" for i in range(8)]
        assert "not available" in namespace["_call"]("unauthorized-tool", {})["error"]
        assert "limit reached" in namespace["terminal"]("over-budget")["error"]
        assert counter == [budget] and len(seen) == len(log) == budget
    finally:
        stop.set()
        poller.join(timeout=10)
        assert not poller.is_alive()


@pytest.mark.platforms("posix")
def test_file_rpc_surrogate_result_is_answered_once(tmp_path, monkeypatch):
    """A lone-surrogate tool result must still reach the caller, with no replay."""
    from pm.shell import bash

    shell = bash()
    assert shell
    rpc = tmp_path / "rpc"
    rpc.mkdir()

    class Shell:
        def execute(self, command, cwd=None, timeout=None, stdin_data=None):
            result = subprocess.run([shell, "-c", command], cwd=cwd, timeout=timeout,
                                    input=stdin_data or "", capture_output=True, text=True, check=False)
            return {"output": result.stdout}

    calls = []

    def dispatch(name, args):
        calls.append(name)
        return json.dumps({"output": "\udcff"}, ensure_ascii=False)

    stop = threading.Event()
    monkeypatch.setattr("tools.code_execution_rpc._default_dispatch", lambda *a, **k: dispatch)
    poller = threading.Thread(target=_rpc_poll_loop, args=(Shell(), str(rpc), "owner", [], [0],
                               10, frozenset({"terminal"}), stop, "tok"), daemon=True)
    (rpc / "req_000001").write_text(json.dumps({"seq": 1, "token": "tok", "tool": "terminal", "args": {}}))
    poller.start()
    try:
        res = rpc / "res_000001"
        # Until the request file is gone too: a request left in place would be dispatched again.
        deadline = time.monotonic() + 15
        while sorted(p.name for p in rpc.iterdir()) != ["res_000001"] and time.monotonic() < deadline:
            stop.wait(.05)
        assert sorted(p.name for p in rpc.iterdir()) == ["res_000001"]
        assert json.loads(res.read_text())["output"] == "\udcff"
        assert calls == ["terminal"]
    finally:
        stop.set()
        poller.join(timeout=10)


@pytest.mark.platforms("posix")
def test_file_rpc_request_that_cannot_carry_the_token_is_removed_and_later_requests_are_served(tmp_path, monkeypatch):
    """A request the token check cannot read is dropped like any unauthorized one; it must not stay
    in place and keep every later request from being answered."""
    from pm.shell import bash

    shell = bash()
    assert shell
    rpc = tmp_path / "rpc"
    rpc.mkdir()

    class Shell:
        def execute(self, command, cwd=None, timeout=None, stdin_data=None):
            result = subprocess.run([shell, "-c", command], cwd=cwd, timeout=timeout,
                                    input=stdin_data or "", capture_output=True, text=True, check=False)
            return {"output": result.stdout}

    calls = []

    def dispatch(name, args):
        calls.append(name)
        return json.dumps({"output": "served"})

    stop = threading.Event()
    monkeypatch.setattr("tools.code_execution_rpc._default_dispatch", lambda *a, **k: dispatch)
    # Not an object, a token no UTF-8 text encodes, a non-text token, JSON the parser gives up on (a number
    # too long to convert, nesting too deep to parse or to print): each sorts before the real request.
    unreadable = {"req_000001": "[1]", "req_000002": '{"seq": 2, "token": "\\ud800", "tool": "terminal", "args": {}}',
                  "req_000003": '{"seq": 3, "token": ["tok"], "tool": "terminal", "args": {}}', "req_000004": "null",
                  "req_000005": "1" * 5000, "req_000006": "[" * 200_000 + "]" * 200_000,
                  "req_000007": '{"seq": 7, "token": ' + "[" * 60_000 + "]" * 60_000 + "}"}
    for name, body in unreadable.items():
        (rpc / name).write_text(body)
    (rpc / "req_000009").write_text(json.dumps({"seq": 9, "token": "tok", "tool": "terminal", "args": {}}))
    poller = threading.Thread(target=_rpc_poll_loop, args=(Shell(), str(rpc), "owner", [], [0],
                               10, frozenset({"terminal"}), stop, "tok"), daemon=True)
    poller.start()
    try:
        deadline = time.monotonic() + 15
        while sorted(p.name for p in rpc.iterdir()) != ["res_000009"] and time.monotonic() < deadline:
            stop.wait(.05)
        assert sorted(p.name for p in rpc.iterdir()) == ["res_000009"]
        assert json.loads((rpc / "res_000009").read_text()) == {"output": "served"}
        assert calls == ["terminal"]
    finally:
        stop.set()
        poller.join(timeout=10)


@pytest.mark.platforms("posix")
def test_a_stopped_script_gets_its_reply_and_no_request_runs_twice(tmp_path, monkeypatch):
    """Stop ends the script's tool calls, not the bridge's own file commands: a lost reply or a request
    left on disk would send the same tool call again."""
    from terminal_backends.local import LocalEnvironment
    from tools import context

    rpc, calls, stop = tmp_path / "rpc", [], threading.Event()
    rpc.mkdir()
    owner = threading.get_ident()

    def dispatch(name, args):
        calls.append((name, args, context.hard_stop_pending()))
        context.set_interrupt(True, owner, hard=True)  # the user presses Stop while the call runs
        calls.append(("seen inside the call", context.hard_stop_pending(), context.is_interrupted()))
        return json.dumps({"output": "done"})

    monkeypatch.setattr("tools.code_execution_rpc._default_dispatch", lambda *a, **k: dispatch)
    (rpc / "req_000001").write_text(json.dumps(
        {"tool": "write_file", "args": {"path": "a"}, "seq": 1, "token": "t"}), encoding="utf-8")
    env = LocalEnvironment(cwd=str(tmp_path))
    try:
        with context.script_stop_scope():
            poller = threading.Thread(target=context.propagate_context_to_thread(_rpc_poll_loop), daemon=True, args=(
                env, str(rpc), "owner", [], [0], 10, frozenset({"write_file"}), stop, "t"))
            poller.start()
            try:
                deadline = time.monotonic() + 10
                while (rpc / "req_000001").exists() and time.monotonic() < deadline:
                    stop.wait(.02)
                # A second request after the Stop is answered too, by a call that sees the Stop.
                (rpc / "req_000002").write_text(json.dumps(
                    {"tool": "write_file", "args": {"path": "b"}, "seq": 2, "token": "t"}), encoding="utf-8")
                while (rpc / "req_000002").exists() and time.monotonic() < deadline:
                    stop.wait(.02)
            finally:
                stop.set()
                poller.join(timeout=10)
        assert not poller.is_alive()
        seen = ("seen inside the call", True, True)
        assert calls == [("write_file", {"path": "a"}, False), seen, ("write_file", {"path": "b"}, True), seen]
        assert sorted(p.name for p in rpc.iterdir()) == ["res_000001", "res_000002"]
        assert json.loads((rpc / "res_000001").read_text(encoding="utf-8")) == {"output": "done"}
    finally:
        context.set_interrupt(False)
        env.cleanup()


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("raises", [False, True])
def test_a_reply_the_sandbox_cannot_take_answers_once_with_an_error(tmp_path, monkeypatch, raises):
    """No reply file leaves the script waiting out its RPC timeout; a request left behind runs the call again."""
    from pm.shell import bash
    ran = []
    monkeypatch.setattr("tools.calls.handle_function_call",
                        lambda name, args, **_: ran.append(name) or json.dumps({"output": "x" * 200_000}))

    class SmallUploads:
        def execute(self, command, cwd=None, timeout=None, stdin_data=None):
            if len(stdin_data or "") > 100_000:
                if raises:
                    raise OSError(7, "Argument list too long")
                return {"output": "413", "returncode": 1}
            done = subprocess.run([bash(), "-c", command], cwd=cwd, timeout=timeout, input=stdin_data or "",
                                  capture_output=True, text=True, check=False)
            return {"output": done.stdout, "returncode": done.returncode}

    log = []
    request, reply, stop = tmp_path / "req_000001", tmp_path / "res_000001", threading.Event()
    request.write_text(json.dumps({"seq": 1, "tool": "terminal", "args": {"command": "x"}, "token": "t"}), encoding="utf-8")
    poller = threading.Thread(target=_rpc_poll_loop, daemon=True, args=(
        SmallUploads(), str(tmp_path), "owner", log, [0], 5, frozenset({"terminal"}), stop, "t"))
    poller.start()
    try:
        deadline = time.monotonic() + 10
        while (request.exists() or not reply.exists()) and time.monotonic() < deadline:
            stop.wait(.02)
        assert "could not be sent back" in json.loads(reply.read_text(encoding="utf-8"))["error"]
        assert not request.exists() and ran == ["terminal"]
        assert "could not be sent back" in log[0]["error"]  # shown to the agent when the script ignores it
    finally:
        stop.set()
        poller.join(timeout=10)
