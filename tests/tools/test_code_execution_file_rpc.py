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
    "terminal": {"command": "echo fixture", "timeout": 3, "workdir": "/tmp"},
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


def _local_shell():
    """An env.execute double backed by a real local bash, matching the real contract:
    takes stdin_data and returns {"output", "returncode"} without raising on nonzero exit."""
    from pm.shell import bash

    shell = bash()
    assert shell

    class Shell:
        def execute(self, command, cwd=None, timeout=None, stdin_data=None):
            result = subprocess.run([shell, "-c", command], cwd=cwd, timeout=timeout,
                                    env=dict(os.environ), input=stdin_data or "",
                                    capture_output=True, text=True, check=False)
            return {"output": result.stdout, "returncode": result.returncode}

    return Shell()


def _start_poller(env, rpc, allowed, token="right-token"):
    log, counter, stop = [], [0], threading.Event()
    poller = threading.Thread(target=_rpc_poll_loop, args=(env, str(rpc), "owner", log, counter,
                              10, frozenset(allowed), stop, token), daemon=True)
    poller.start()
    return poller, stop


def _publish_req(rpc, name, request):
    """Atomic publish, matching the shipped stub's tmp+rename so the poller can
    never read a half-written request."""
    tmp = rpc / (name + ".tmp")
    tmp.write_text(json.dumps(request))
    os.rename(tmp, rpc / name)


@pytest.mark.platforms("posix")
def test_poll_loop_dispatches_once_when_response_write_fails(tmp_path, monkeypatch):
    """A req file whose response cannot be written must not be re-dispatched on
    the next poll cycle: side-effecting calls are at-most-once. The dir is made
    unwritable before the poller starts, so the consume-rm fails (rc!=0, counted)
    and every delivery attempt fails."""
    rpc = tmp_path / "rpc"
    rpc.mkdir()
    seen = []

    def dispatch(name, args, **kwargs):
        seen.append(name)
        return json.dumps({"ok": True})

    monkeypatch.setattr("tools.calls.handle_function_call", dispatch)
    _publish_req(rpc, "req_000001", {"seq": 1, "token": "right-token",
                                   "tool": "terminal", "args": {"command": "x"}})
    req = rpc / "req_000001"
    os.chmod(rpc, 0o555)                      # reads/listings work, rm and res writes fail
    poller, stop = _start_poller(_local_shell(), rpc, {"terminal"})
    try:
        deadline = time.monotonic() + 5
        while not seen and time.monotonic() < deadline:
            stop.wait(.01)
        assert seen == ["terminal"]           # dispatched exactly once
        stop.wait(.6)                         # several more poll cycles
        assert seen == ["terminal"]           # no re-dispatch despite the surviving req
        assert req.exists()                   # rm could not run; suppressed, not re-dispatched
        assert not (rpc / "res_000001").exists()
    finally:
        os.chmod(rpc, 0o755)
        stop.set()
        poller.join(timeout=10)
        assert not poller.is_alive()


@pytest.mark.platforms("posix")
def test_poll_loop_answers_by_filename_seq_not_body_seq(tmp_path, monkeypatch):
    """The requester polls res_<file seq>, so the response name must come from the
    req filename, not the forgeable/malformed seq field in the body. A non-integer
    body seq used to raise after dispatch and leave the req file to re-dispatch."""
    rpc = tmp_path / "rpc"
    rpc.mkdir()
    # A planted res_<digits> DIRECTORY must be swept, not swallow the response via mv.
    (rpc / "res_000007").mkdir()
    seen = []

    def dispatch(name, args, **kwargs):
        seen.append(name)
        return json.dumps({"ok": True})

    monkeypatch.setattr("tools.calls.handle_function_call", dispatch)
    poller, stop = _start_poller(_local_shell(), rpc, {"terminal"})
    try:
        req = rpc / "req_000007"
        _publish_req(rpc, "req_000007", {"seq": "abc", "token": "right-token",
                                       "tool": "terminal", "args": {"command": "x"}})
        res = rpc / "res_000007"
        deadline = time.monotonic() + 5
        while not res.is_file() and time.monotonic() < deadline:
            stop.wait(.01)
        assert res.is_file(), "res_000007 missing (planted dir not swept or write failed)"
        assert json.loads(res.read_text()) == {"ok": True}
        assert seen == ["terminal"]           # answered once, named for the file seq
        assert not req.exists()
        # A name outside req_<digits> can never be answered: removed, never dispatched.
        bad = rpc / "req_evil"
        _publish_req(rpc, "req_evil", {"seq": 1, "token": "right-token",
                                     "tool": "terminal", "args": {"command": "x"}})
        deadline = time.monotonic() + 5
        while bad.exists() and time.monotonic() < deadline:
            stop.wait(.01)
        assert not bad.exists()
        assert seen == ["terminal"]
    finally:
        stop.set()
        poller.join(timeout=10)
        assert not poller.is_alive()


@pytest.mark.platforms("posix")
def test_poll_loop_never_redispatches_when_rm_silently_fails(tmp_path, monkeypatch):
    """If the consume-rm reports success but the file persists (weird fs, raced
    recreate), the dispatched map must still keep dispatch at-most-once."""
    rpc = tmp_path / "rpc"
    rpc.mkdir()
    seen = []

    def dispatch(name, args, **kwargs):
        seen.append(name)
        return json.dumps({"ok": True})

    monkeypatch.setattr("tools.calls.handle_function_call", dispatch)
    shell = _local_shell()

    class Shell:
        def execute(self, command, cwd=None, timeout=None, stdin_data=None):
            # Simulate a silent rm failure on the req file: report success, keep the file.
            if "rm -rf" in command and "req_000003" in command:
                return {"output": "", "returncode": 0}
            return shell.execute(command, cwd=cwd, timeout=timeout, stdin_data=stdin_data)

    poller, stop = _start_poller(Shell(), rpc, {"terminal"})
    try:
        _publish_req(rpc, "req_000003", {"seq": 3, "token": "right-token",
                                       "tool": "terminal", "args": {"command": "x"}})
        deadline = time.monotonic() + 5
        while not seen and time.monotonic() < deadline:
            stop.wait(.01)
        assert seen == ["terminal"]
        stop.wait(.6)                         # req_000003 keeps listing; must not re-dispatch
        assert seen == ["terminal"]
    finally:
        stop.set()
        poller.join(timeout=10)
        assert not poller.is_alive()


@pytest.mark.platforms("posix")
def test_poll_loop_keeps_dispatched_identity_across_one_missing_listing(tmp_path, monkeypatch):
    """One truncated/empty listing must not forget that req_000003 already ran: if the
    consume-rm silently failed and the file is listed again next cycle, it is not
    dispatched a second time. After two consecutive misses the identity is released."""
    rpc = tmp_path / "rpc"
    rpc.mkdir()
    seen = []
    shell = _local_shell()

    class Shell:
        def __init__(self):
            self.dispatched = threading.Event()
            self.empty_listings = 0

        def execute(self, command, cwd=None, timeout=None, stdin_data=None):
            # The one empty listing happens AFTER the dispatch, never before the request
            # is published (an earlier empty listing would prove nothing).
            if "find " in command and "-name 'req_*'" in command and self.dispatched.is_set():
                if self.empty_listings == 0:
                    self.empty_listings += 1
                    return {"output": "", "returncode": 0}   # one truncated listing
            if "rm -rf" in command and "req_000003" in command:
                return {"output": "", "returncode": 0}       # silent rm failure; file survives
            return shell.execute(command, cwd=cwd, timeout=timeout)

    fake = Shell()

    def dispatch(name, args, **kwargs):
        seen.append(name)
        fake.dispatched.set()
        return json.dumps({"ok": True})

    monkeypatch.setattr("tools.calls.handle_function_call", dispatch)
    poller, stop = _start_poller(fake, rpc, {"terminal"})
    try:
        _publish_req(rpc, "req_000003", {"seq": 3, "token": "right-token",
                                       "tool": "terminal", "args": {"command": "x"}})
        deadline = time.monotonic() + 5
        while not seen and time.monotonic() < deadline:
            stop.wait(.01)
        assert seen == ["terminal"]           # dispatched once
        stop.wait(.6)                         # covers the empty listing and the sightings after
        assert fake.empty_listings == 1
        assert seen == ["terminal"]           # one missing listing did not clear the identity
        assert (rpc / "req_000003").exists()
    finally:
        stop.set()
        poller.join(timeout=10)
        assert not poller.is_alive()


@pytest.mark.platforms("posix")
def test_poll_loop_retries_undispatched_request_after_rm_transport_error(tmp_path, monkeypatch):
    """An rm that raises (transport failure) leaves the request undispatched; the
    next cycle retries it, and it must still dispatch exactly once."""
    rpc = tmp_path / "rpc"
    rpc.mkdir()
    seen, rm_attempts = [], [0]

    def dispatch(name, args, **kwargs):
        seen.append(name)
        return json.dumps({"ok": True})

    monkeypatch.setattr("tools.calls.handle_function_call", dispatch)
    shell = _local_shell()

    class Shell:
        def execute(self, command, cwd=None, timeout=None, stdin_data=None):
            if "rm -rf" in command and "req_000005" in command:
                rm_attempts[0] += 1
                if rm_attempts[0] == 1:
                    raise RuntimeError("transport drop")   # rm ack lost before it ran
            return shell.execute(command, cwd=cwd, timeout=timeout, stdin_data=stdin_data)

    poller, stop = _start_poller(Shell(), rpc, {"terminal"})
    try:
        req = rpc / "req_000005"
        _publish_req(rpc, "req_000005", {"seq": 5, "token": "right-token",
                                       "tool": "terminal", "args": {"command": "x"}})
        res = rpc / "res_000005"
        deadline = time.monotonic() + 5
        while not res.exists() and time.monotonic() < deadline:
            stop.wait(.01)
        assert res.exists(), "res_000005 never written after rm retry"
        assert seen == ["terminal"]           # retried once, dispatched once
        assert not req.exists()
    finally:
        stop.set()
        poller.join(timeout=10)
        assert not poller.is_alive()


@pytest.mark.platforms("posix")
def test_poll_loop_sweeps_non_dict_and_newline_named_reqs(tmp_path, monkeypatch):
    """JSON that parses to a non-dict (null) must not wedge the loop on
    request.get; a name containing a newline must be removed byte-exact, not
    mint a phantom req_<digits> spelling that survives forever. A later legit
    request still dispatches."""
    rpc = tmp_path / "rpc"
    rpc.mkdir()
    seen = []

    def dispatch(name, args, **kwargs):
        seen.append(name)
        return json.dumps({"ok": True})

    monkeypatch.setattr("tools.calls.handle_function_call", dispatch)
    poller, stop = _start_poller(_local_shell(), rpc, {"terminal"})
    try:
        weird = rpc / "req_0000\nphantom"
        weird.write_text("null")
        nodict = rpc / "req_000004"
        nodict.write_text("null")
        _publish_req(rpc, "req_000006", {"seq": 6, "token": "right-token",
                                       "tool": "terminal", "args": {"command": "x"}})
        res = rpc / "res_000006"
        deadline = time.monotonic() + 5
        while not res.exists() and time.monotonic() < deadline:
            stop.wait(.01)
        assert res.exists(), "legit req starved behind a wedged non-dict file"
        assert seen == ["terminal"]
        deadline = time.monotonic() + 5
        while (nodict.exists() or weird.exists()) and time.monotonic() < deadline:
            stop.wait(.01)
        assert not nodict.exists() and not weird.exists()
    finally:
        stop.set()
        poller.join(timeout=10)
        assert not poller.is_alive()


@pytest.mark.platforms("posix")
def test_poll_loop_keeps_dispatched_identity_across_failed_listings(tmp_path, monkeypatch):
    """A failed find (nonzero exit) is not an empty directory: it must keep the
    dispatched identity, never prune it, and back off; once listings work again the
    surviving request is still not dispatched twice."""
    from pm.shell import bash

    rpc = tmp_path / "rpc"
    rpc.mkdir()
    seen = []
    dispatch_done = threading.Event()
    fail_listings = threading.Event()

    def dispatch(name, args, **kwargs):
        seen.append(name)
        dispatch_done.set()
        return json.dumps({"ok": True})

    monkeypatch.setattr("tools.calls.handle_function_call", dispatch)
    shell = _local_shell()
    fakebin = tmp_path / "fakebin"
    fakebin.mkdir()
    fake_find = fakebin / "find"
    fake_find.write_text("#!/bin/sh\nexit 1\n")
    fake_find.chmod(0o755)

    class Shell:
        def execute(self, command, cwd=None, timeout=None, stdin_data=None):
            if "rm -rf" in command and "req_000003" in command:
                return {"output": "", "returncode": 0}       # silent rm failure; file survives
            if "find " in command and fail_listings.is_set():
                env = dict(os.environ)
                env["PATH"] = str(fakebin) + os.pathsep + env.get("PATH", "")
                result = subprocess.run([bash(), "-c", command], cwd=cwd, timeout=timeout,
                                         env=env, input=stdin_data or "",
                                         capture_output=True, text=True, check=False)
                return {"output": result.stdout, "returncode": result.returncode}
            return shell.execute(command, cwd=cwd, timeout=timeout, stdin_data=stdin_data)

    poller, stop = _start_poller(Shell(), rpc, {"terminal"})
    try:
        _publish_req(rpc, "req_000003", {"seq": 3, "token": "right-token",
                                       "tool": "terminal", "args": {"command": "x"}})
        assert dispatch_done.wait(5)
        fail_listings.set()
        stop.wait(1.0)                        # several failed listings in a row
        fail_listings.clear()
        stop.wait(0.6)                        # recovery: the surviving req is listed again
        assert seen == ["terminal"]
        assert (rpc / "req_000003").exists()
    finally:
        stop.set()
        poller.join(timeout=10)
        assert not poller.is_alive()


@pytest.mark.platforms("posix")
def test_poll_loop_backs_off_across_recurring_per_item_errors(tmp_path, monkeypatch):
    """A read/remove exception on one request must grow error_streak across cycles even
    though every listing succeeded: the reset belongs after the whole cycle completes."""
    from tools.code_execution_rpc import _rpc_poll_loop

    rpc = tmp_path / "rpc"
    rpc.mkdir()
    (rpc / "req_000001").write_text(json.dumps(
        {"seq": 1, "token": "tok", "tool": "terminal", "args": {}}), encoding="utf-8")
    shell = _local_shell()

    class FailingRemoveShell:
        def execute(self, command, cwd=None, timeout=None, stdin_data=None):
            if "rm -rf" in command and "req_000001" in command:
                raise RuntimeError("transport drop")
            return shell.execute(command, cwd=cwd, timeout=timeout, stdin_data=stdin_data)

    class FakeStop:
        def __init__(self):
            self.calls = 0

        def is_set(self):
            return self.calls >= 4

        def wait(self, seconds=None):
            waits.append(seconds)
            self.calls += 1
            return False

    waits = []
    _rpc_poll_loop(FailingRemoveShell(), str(rpc), "owner", [], [0], 5,
                   frozenset({"terminal"}), FakeStop(), "tok")
    assert waits == [0.2, 0.4, 0.8, 1.6]


@pytest.mark.platforms("posix")
def test_poll_loop_answers_oversized_request_with_a_size_error(tmp_path, monkeypatch):
    """A valid request over the read cap must be answered by filename with a size error,
    not truncated into malformed JSON and dropped silently (the caller would wait 300s)."""
    from tools.code_execution_rpc import MAX_FILE_RPC_REQUEST_BYTES

    rpc = tmp_path / "rpc"
    rpc.mkdir()
    seen = []

    def dispatch(name, args, **kwargs):
        seen.append(name)
        return json.dumps({"ok": True})

    monkeypatch.setattr("tools.calls.handle_function_call", dispatch)
    poller, stop = _start_poller(_local_shell(), rpc, {"terminal"})
    try:
        _publish_req(rpc, "req_000010", {
            "seq": 10, "token": "right-token", "tool": "terminal",
            "args": {"command": "x" * (MAX_FILE_RPC_REQUEST_BYTES + 1024)},
        })
        res = rpc / "res_000010"
        deadline = time.monotonic() + 10
        while not res.exists() and time.monotonic() < deadline:
            stop.wait(.02)
        assert res.exists(), "oversized request was never answered"
        assert "too large" in json.loads(res.read_text(encoding="utf-8"))["error"]
        assert seen == []
        deadline = time.monotonic() + 5
        while (rpc / "req_000010").exists() and time.monotonic() < deadline:
            stop.wait(.02)
        assert not (rpc / "req_000010").exists()
    finally:
        stop.set()
        poller.join(timeout=10)
        assert not poller.is_alive()


@pytest.mark.platforms("posix")
def test_generated_file_rpc_refuses_an_oversized_request_before_writing(tmp_path, monkeypatch):
    """The generated sender refuses a payload over the poller's read cap up front, so the
    caller gets an immediate error instead of waiting out the reply timeout."""
    from tools.code_execution_rpc import MAX_FILE_RPC_REQUEST_BYTES

    rpc = tmp_path / "rpc"
    rpc.mkdir()
    monkeypatch.setenv("HERMES_RPC_DIR", str(rpc))
    monkeypatch.setenv("HERMES_RPC_TOKEN", "tok")
    namespace = {}
    exec(generate_hermes_tools_module(["write_file"], transport="file"), namespace)
    with pytest.raises(RuntimeError, match="file-RPC limit"):
        namespace["write_file"](path="big.txt", content="x" * (MAX_FILE_RPC_REQUEST_BYTES + 1))
    assert list(rpc.iterdir()) == []


def _stub_call(namespace, tool, *args):
    """Run one generated-stub call in a thread (the stub waits for its reply file)."""
    box = {}

    def run():
        try:
            box["result"] = namespace[tool](*args)
        except BaseException as exc:  # surfaced by the test
            box["error"] = exc

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    return thread, box


@pytest.mark.platforms("posix")
def test_identical_call_from_a_fresh_stub_process_is_dispatched(tmp_path, monkeypatch):
    """A restarted stub process restarts _seq at 1, so its first call shares req_000001's
    filename and payload with the previous process's completed call. The per-publication
    request_id must make it a new request even while the old identity is still remembered
    across one missing listing."""
    rpc = tmp_path / "rpc"
    rpc.mkdir()
    monkeypatch.setenv("HERMES_RPC_DIR", str(rpc))
    monkeypatch.setenv("HERMES_RPC_TOKEN", "right-token")
    seen = []
    call_started = threading.Event()
    held = threading.Event()
    release = threading.Event()

    def dispatch(name, args, **kwargs):
        seen.append(name)
        call_started.set()
        return json.dumps({"ok": True})

    monkeypatch.setattr("tools.calls.handle_function_call", dispatch)
    shell = _local_shell()

    class Shell:
        def __init__(self):
            self.blocked = False

        def execute(self, command, cwd=None, timeout=None, stdin_data=None):
            # Hold the first listing after dispatch and report the old request gone (one
            # missing listing) while the test publishes the fresh process's call.
            if "find " in command and "-name 'req_*'" in command and call_started.is_set() and not self.blocked:
                self.blocked = True
                held.set()
                release.wait(5)
                return {"output": "", "returncode": 0}
            return shell.execute(command, cwd=cwd, timeout=timeout, stdin_data=stdin_data)

    poller, stop = _start_poller(Shell(), rpc, {"terminal"})
    try:
        first_ns = {}
        exec(generate_hermes_tools_module(["terminal"], transport="file"), first_ns)
        first_thread, first_box = _stub_call(first_ns, "terminal", "x")
        first_thread.join(timeout=5)
        assert first_box.get("result") == {"ok": True}
        assert seen == ["terminal"]

        assert held.wait(5), "poller never reached the listing after dispatch"
        second_ns = {}
        exec(generate_hermes_tools_module(["terminal"], transport="file"), second_ns)
        second_thread, second_box = _stub_call(second_ns, "terminal", "x")
        deadline = time.monotonic() + 5
        while not (rpc / "req_000001").exists() and time.monotonic() < deadline:
            stop.wait(.01)
        release.set()
        second_thread.join(timeout=5)
        assert second_box.get("result") == {"ok": True}
        assert seen == ["terminal", "terminal"]
    finally:
        release.set()
        stop.set()
        poller.join(timeout=10)
        assert not poller.is_alive()


@pytest.mark.platforms("posix")
def test_atomic_remote_write_keeps_the_old_file_when_the_upload_cannot_decode(tmp_path):
    """Atomic replacement must not delete a working destination before the new content
    is ready: a failed decode leaves the old file in place."""
    from tools.code_execution_rpc import _remote_write

    shell = _local_shell()
    target = tmp_path / "res_000001"
    target.write_text("old", encoding="utf-8")

    class BrokenUpload:
        def execute(self, command, cwd=None, timeout=None, stdin_data=None):
            if stdin_data is not None:
                return shell.execute(command, cwd=cwd, timeout=timeout, stdin_data="not base64")
            return shell.execute(command, cwd=cwd, timeout=timeout)

    result = _remote_write(BrokenUpload(), str(target), "new", atomic=True)
    assert result["returncode"] != 0
    assert target.read_text(encoding="utf-8") == "old"


@pytest.mark.platforms("posix")
def test_atomic_remote_write_replaces_a_directory_at_the_target(tmp_path):
    """A planted directory at the target must still be swept so the rename lands on the
    name instead of moving the tmp file inside the directory."""
    from tools.code_execution_rpc import _remote_write

    target = tmp_path / "res_000001"
    (target / "planted").mkdir(parents=True)
    result = _remote_write(_local_shell(), str(target), '{"ok": true}', atomic=True)
    assert result["returncode"] == 0
    assert target.is_file()
    assert json.loads(target.read_text(encoding="utf-8")) == {"ok": True}
