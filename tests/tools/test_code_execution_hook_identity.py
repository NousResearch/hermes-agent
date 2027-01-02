"""Tool calls made from inside an execute_code cell fire pre_tool_call hooks under the calling
conversation's identity (#145870): without it a hook sees ``session_id=""`` and, in a
multiplexed gateway, can only fall back to the process-wide HERMES_SESSION_ID of whichever
conversation bound a turn last.

A detached fork's cell also hands ``detached=True`` to those hooks (#133603). A live turn and a fork of its
session share one kernel, so the flag belongs to the cell, never to the kernel."""

import json
from unittest.mock import patch

import pytest

from tools.calls import handle_function_call
from tools.code_execution_rpc import _default_dispatch
from tools.code_kernel import shutdown_all_kernels


@pytest.fixture(autouse=True)
def _local_kernel(monkeypatch):
    monkeypatch.setenv("TERMINAL_ENV", "local")
    shutdown_all_kernels()
    with patch("tools.code_execution_tool._load_config", return_value={"mode": "strict", "timeout": 30}):
        yield
    shutdown_all_kernels()


@pytest.fixture
def hook_calls():
    calls = []

    def _record(tool_name, args, **hook_kwargs):
        calls.append((tool_name, hook_kwargs))
        return None, None

    with patch("hermes_cli.plugins._dispatch_pre_tool_call_hooks", side_effect=_record):
        yield calls


def _nested(calls, tool):
    return [kw for name, kw in calls if name == tool]


# (extra kwargs of the outer call, the ``detached`` its nested hooks must show). The live rows pass nothing:
# a live turn's hooks carry no ``detached`` key at all, not ``False``.
CALLERS = pytest.mark.parametrize("caller,detached", [
    pytest.param({}, "absent", id="live"), pytest.param({"detached": True}, True, id="fork")])


@CALLERS
def test_nested_call_in_a_local_cell_carries_the_outer_session_and_turn(caller, detached, tmp_path, hook_calls):
    target = tmp_path / "note.txt"
    target.write_text("hello\n", encoding="utf-8")
    code = f"from hermes_tools import read_file\nprint(read_file({str(target)!r})['content'])"

    result = json.loads(handle_function_call(
        "execute_code", {"code": code}, task_id="task-A", session_id="sess-A", turn_id="turn-A",
        conversation_id="conv-A", enabled_tools=["execute_code", "read_file"], **caller))

    assert result["status"] == "success", result
    nested = _nested(hook_calls, "read_file")
    assert len(nested) == 1
    assert nested[0]["session_id"] == "sess-A"
    assert nested[0]["turn_id"] == "turn-A"
    assert nested[0]["conversation_id"] == "conv-A"
    assert nested[0].get("detached", "absent") == detached


@CALLERS
def test_nested_call_over_the_remote_rpc_dispatch_carries_the_outer_session_and_turn(
        caller, detached, tmp_path, hook_calls):
    target = tmp_path / "note.txt"
    target.write_text("hello\n", encoding="utf-8")

    dispatch = _default_dispatch("task-A", "sess-A", "turn-A", "conv-A", **caller)
    assert "hello" in json.loads(dispatch("read_file", {"path": str(target)}))["content"]

    nested = _nested(hook_calls, "read_file")
    assert len(nested) == 1
    assert nested[0]["session_id"] == "sess-A"
    assert nested[0]["turn_id"] == "turn-A"
    assert nested[0]["conversation_id"] == "conv-A"
    assert nested[0].get("detached", "absent") == detached


@CALLERS
@pytest.mark.parametrize("route", ["kernel", "per_call"])
def test_both_remote_routes_hand_the_outer_identity_to_the_rpc_dispatch(
        route, caller, detached, tmp_path, monkeypatch, hook_calls):
    import inspect
    from contextlib import ExitStack

    from tests.tools.test_code_kernel_remote import ScriptedEnv, _cell, _spawn_ok_handlers
    from tools import code_execution_rpc
    from tools.code_kernel_remote import shutdown_all_remote_kernels

    real, seen, dispatches = code_execution_rpc._default_dispatch, [], []

    def _recording(*args, **kwargs):
        seen.append(inspect.signature(real).bind(*args, **kwargs).arguments)
        dispatches.append(real(*args, **kwargs))
        return dispatches[-1]

    handlers = [("command -v python3", lambda c: {"output": "OK\n", "returncode": 0})]
    if route == "kernel":
        handlers += _spawn_ok_handlers([_cell(stdout="ran\n")])
    monkeypatch.setenv("TERMINAL_ENV", "ssh")
    with ExitStack() as stack:
        stack.callback(shutdown_all_remote_kernels)
        stack.enter_context(patch("tools.code_execution_tool._get_or_create_env",
                                  return_value=(ScriptedEnv(handlers), "ssh")))
        stack.enter_context(patch("tools.code_execution_tool._remote_write"))
        stack.enter_context(patch("tools.code_kernel_remote._remote_write"))
        stack.enter_context(patch.object(code_execution_rpc, "_default_dispatch", side_effect=_recording))
        if route == "per_call":
            stack.enter_context(patch("tools.code_kernel_remote.execute_in_remote_kernel", return_value=None))
        result = json.loads(handle_function_call(
            "execute_code", {"code": "print(1)"}, task_id="task-A", session_id="sess-A", turn_id="turn-A",
            conversation_id="conv-A", enabled_tools=["execute_code", "read_file"], **caller))

    assert result["status"] == "success", result
    assert [(a["session_id"], a["turn_id"], a["conversation_id"]) for a in seen] == [("sess-A", "turn-A", "conv-A")]

    # The scripted host never sends a request, so make the script's call through the dispatch the route built.
    target = tmp_path / "note.txt"
    target.write_text("hello\n", encoding="utf-8")
    monkeypatch.setenv("TERMINAL_ENV", "local")
    assert "hello" in json.loads(dispatches[0]("read_file", {"path": str(target)}))["content"]
    assert [kw.get("detached", "absent") for kw in _nested(hook_calls, "read_file")] == [detached]


def test_live_and_fork_cells_in_one_shared_kernel_keep_their_own_detached_flag(tmp_path, hook_calls):
    """live, fork, live, fork of one session in ONE kernel: each cell's four nested tool hooks
    answer for that cell's caller, so a fork's flag never sticks to the kernel the live turn reuses."""
    observed = []

    def _observe(hook, **kw):
        if kw.get("tool_name") == "read_file":
            observed.append((hook, kw.get("detached", "absent")))
        return []

    pids = set()
    with (patch("hermes_cli.lifecycle.has_hook", return_value=True),
          patch("hermes_cli.lifecycle.invoke_hook", side_effect=_observe)):
        for turn, caller in enumerate([{}, {"detached": True}] * 2):
            target = tmp_path / f"note-{turn}.txt"
            target.write_text("hello\n", encoding="utf-8")
            code = ("import os\nfrom hermes_tools import read_file\n"
                    f"assert 'hello' in read_file({str(target)!r})['content']\nprint(os.getpid())")
            result = json.loads(handle_function_call(
                "execute_code", {"code": code}, task_id="task-A", session_id="sess-A", turn_id=f"turn-{turn}",
                enabled_tools=["execute_code", "read_file"], **caller))
            assert result["status"] == "success", result
            pids.add(result["output"].strip())

    assert len(pids) == 1, pids  # one interpreter served all four cells
    nested = _nested(hook_calls, "read_file")
    assert [(kw["turn_id"], kw.get("detached", "absent")) for kw in nested] == [
        ("turn-0", "absent"), ("turn-1", True), ("turn-2", "absent"), ("turn-3", True)]
    assert observed == [(hook, flag) for flag in ("absent", True) * 2
                        for hook in ("on_tool_start", "post_tool_call", "transform_tool_result")]


@CALLERS
def test_only_the_execute_code_handler_of_a_fork_is_told_it_is_detached(caller, detached):
    """A live turn's handlers, and every other tool's handler in a fork, get no new kwarg."""
    seen = {}

    def _record(name, args, ids, kwargs):
        seen[name] = kwargs.get("detached", "absent")
        return json.dumps({"ok": True})

    with patch("tools.calls.dispatch_registry", side_effect=_record):
        handle_function_call("execute_code", {"code": "print(1)"}, task_id="task-A", **caller)
        handle_function_call("read_file", {"path": "note.txt"}, task_id="task-A", **caller)

    assert seen == {"execute_code": detached, "read_file": "absent"}
