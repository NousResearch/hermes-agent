"""``computer_use(device="user")`` input whose reply is lost says so, for single, batched and planned input.

Everything on this side is real: tool dispatch, approval, the session's device route, the device terminal
environment and the driver session over it. The Desktop app and its cua-driver are synthetic (no shell runs).
"""
import asyncio
import json

import pytest

from tests.gateway import test_user_device_bridge as bridge_harness
from tools.computer_use import program

device_chat = bridge_harness.device_chat

_INPUTS = ("click", "type_text", "press_key")
_WINDOW = {"app_name": "Synth", "pid": 41, "window_id": 7, "title": "Synth", "is_on_screen": True,
           "on_current_space": True, "z_index": 1, "bounds": {"x": 0, "y": 0, "width": 400, "height": 300}}
_ELEMENT = {"element_index": 0, "role": "AXButton", "label": "OK", "frame": {"x": 5, "y": 5, "w": 40, "h": 20}}
_SCHEMA = {"type": "object", "properties": {k: {} for k in (
    "pid", "window_id", "x", "y", "button", "element_index", "session", "delivery_mode", "text", "key")}}
_TOOLS = [{"name": n, "inputSchema": _SCHEMA} for n in (
    *_INPUTS, "list_windows", "get_window_state", "start_session", "end_session")]


def _ran(value="", code=0):
    output = value if isinstance(value, str) else json.dumps(value)
    return {"result": {"output": output, "exit_code": code, "truncated": False}}


def driver_reply(command):
    """What the synthetic driver prints for a command that is not an input."""
    if "cua-driver mcp" in command:
        return _ran({"jsonrpc": "2.0", "id": 2, "result": {"tools": _TOOLS}})
    if "call list_windows" in command:
        return _ran({"windows": [_WINDOW]})
    if "call get_window_state" in command:
        return _ran({"window_id": 7, "pid": 41, "element_count": 1, "elements": [_ELEMENT],
                     "tree_markdown": '- [0] AXButton "OK"'})
    return _ran({} if "cua-driver call" in command else "")


def input_tool(command):
    return next((name for name in _INPUTS if f"cua-driver call {name} " in command), None)


class _Desktop(bridge_harness._DesktopDevice):
    """Applies each input, then answers the one named *fault_on* the way *fault* says."""

    fault = fault_on = None

    def __init__(self, loop):
        super().__init__(loop, scope="session")
        self.applied = []

    def _answer(self, frame):
        if frame["method"] == "device.exec" and self._faulty(frame) and self.fault == "disconnect":
            self.applied.append(self.fault_on)
            self.closed = True  # the input landed; its answer never leaves the computer
            return
        super()._answer(frame)

    def _faulty(self, frame):
        return self.fault_on is not None and input_tool(frame["params"]["command"]) == self.fault_on

    def _exec(self, params):
        name = input_tool(params["command"])
        if name is None:
            return driver_reply(params["command"])
        if name == self.fault_on:
            if self.fault in (4403, 4500):
                return {"error": {"code": self.fault, "message": "refused"}}
            if self.fault == 127:
                return _ran("bash: cua-driver: command not found", 127)
            self.applied.append(name)
            return _ran("\n[Command timed out after 30s]", 124)
        self.applied.append(name)
        return _ran({"verified": True, "effect": "confirmed"})

    def _cancel(self, params):
        return {"result": {"cancelled": True}}


async def _run(device_chat, tmp_path, args, fault, fault_on):
    """Capture the window, arm *fault*, send *args*; ``(tool result, inputs that took effect)``."""
    from approval.context import reset_current_session_key, set_current_session_key
    from approval.gate import disable_session_yolo, enable_session_yolo
    from gateway import user_device_bridge
    from gateway.session_authorities import owner_scope
    from tools.calls import handle_function_call
    from tools.computer_use.tool import release_computer_use_session
    from tui_gateway.connection_capabilities import apply_client_capabilities

    client = _Desktop(asyncio.get_running_loop())
    chat = await device_chat(client)
    apply_client_capabilities(client, {"device": {**bridge_harness._descriptor(tmp_path, chat.work),
                                                  "computer_use": True}})
    key = f"agent:main:local:{chat.session_id}"

    def call(tool_args):
        token = set_current_session_key(key)
        try:
            with owner_scope(chat.authority):
                result = handle_function_call("computer_use", {**tool_args, "device": "user"},
                                              task_id=chat.session_id, session_id=chat.session_id)
        finally:
            reset_current_session_key(token)
        return json.JSONDecoder().raw_decode(result)[0]

    turn = user_device_bridge.bind_turn(bridge_harness._turn(chat))
    enable_session_yolo(key)
    try:
        captured = await asyncio.to_thread(call, {"action": "capture", "mode": "ax", "app": "Synth"})
        assert not captured.get("error"), captured
        client.fault, client.fault_on = fault, fault_on
        return await asyncio.to_thread(call, args), client.applied
    finally:
        client.fault_on = None
        # While the app still answers: a cached driver session closed later would wait on a consent card.
        with owner_scope(chat.authority):
            await asyncio.to_thread(release_computer_use_session, chat.session_id)
        disable_session_yolo(key)
        user_device_bridge.release_turn(turn)
        client.closed = True
        await bridge_harness._close(chat)


def _receipt(result):
    """The one input's receipt: the result itself, or the step the sequence stopped at."""
    return result["steps"][-1] if "steps" in result else result


_CLICK = {"action": "click", "coordinate": [20, 20]}
_STEPS = [{"action": "type", "text": "a"}, _CLICK, {"action": "key", "keys": "return"}]
_BATCH = {"action": "run_steps", "steps": _STEPS}
_PROGRAM = {"action": "program", "code": "type('a'); click(20, 20); key('return')", "capture_after": False}


@pytest.fixture(params=["single", "run_steps", "program", "program-engine"])
def sequence(request, monkeypatch):
    """``(tool args, inputs before the faulty click)``. ``program`` fixes only the plan the script would
    produce, so host delivery is covered where the optional JavaScript engine is not installed."""
    if request.param == "program-engine" and not program.available():
        pytest.skip("requires quickjs-ng")
    if request.param == "program":
        # Probe before replacing evaluate so availability is not cached from a scripted result.
        program.available()
        monkeypatch.setattr(program, "available", lambda: True)
        monkeypatch.setattr(program.Runtime, "evaluate", lambda self, *a, **k: (_STEPS, {}, []))
    return {"single": (_CLICK, []), "run_steps": (_BATCH, ["type_text"])}.get(
        request.param, (_PROGRAM, ["type_text"]))


@pytest.mark.asyncio
@pytest.mark.parametrize("fault", ["disconnect", "timeout"])
async def test_input_with_a_lost_reply_is_reported_as_possibly_delivered(device_chat, tmp_path, sequence, fault):
    args, before = sequence
    result, applied = await _run(device_chat, tmp_path, args, fault, "click")
    assert applied == [*before, "click"]  # sent once, and nothing after it
    assert _receipt(result)["code"] == "transport_outcome_unknown", result
    assert result["verdict"]["decision"] == "verify_fresh_state"
    assert result["ok"] is False and "did not run this" not in json.dumps(result)
    if before:
        assert (result["completed"], result["failed_step"]) == (1, 2)


@pytest.mark.asyncio
@pytest.mark.parametrize("fault, reason", [
    (4403, "did not run this"), (4500, "did not run this"), (127, "command not found")])
async def test_input_that_never_ran_is_not_reported_as_possibly_delivered(device_chat, tmp_path, sequence, fault, reason):
    args, before = sequence
    result, applied = await _run(device_chat, tmp_path, args, fault, "click")
    assert applied == before
    assert "code" not in _receipt(result), result
    assert result["verdict"]["decision"] != "verify_fresh_state"
    assert reason in json.dumps(result)
