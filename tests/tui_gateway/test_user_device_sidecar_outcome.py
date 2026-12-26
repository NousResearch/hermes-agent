"""The legacy sidecar route tells an input that may have run from one that was never sent or was refused."""
import json
import uuid

import pytest

from gateway.user_device_bridge import release_session_devices, session_route
from tests.gateway.test_user_device_bridge import _descriptor
from tests.gateway.test_user_device_input_outcome import driver_reply, input_tool
from tests.tui_gateway.test_user_device_sidecar import _DesktopSocket
from tui_gateway import server_requests, user_device_sidecar
from tui_gateway.connection_capabilities import apply_client_capabilities


class _Socket(_DesktopSocket):
    """A synthetic app and driver: no shell runs. *fault* decides what becomes of the click."""

    def __init__(self, fault):
        super().__init__()
        self.fault, self.applied, self.sid = fault, 0, None

    def _answer(self, frame):
        if frame["method"] != "device.exec":
            super()._answer(frame)
            return
        command, reply = frame["params"]["command"], None
        if input_tool(command) is None:
            reply = driver_reply(command)
        elif self.fault in (4403, 4500):
            reply = {"error": {"code": self.fault, "message": "refused"}}
        else:
            self.applied += 1
            server_requests.cancel(self.sid)  # the user stopped the turn after the input landed
            return
        server_requests.resolve_response({"jsonrpc": "2.0", "id": frame["id"], **reply}, self)


@pytest.fixture
def click(tmp_path, monkeypatch):
    """Capture through a declared sidecar device, then click with *fault*: ``(result, clicks applied)``."""
    from approval.context import reset_current_session_key, set_current_session_key
    from approval.gate import disable_session_yolo, enable_session_yolo
    from tools.calls import handle_function_call
    from tools.computer_use.tool import release_computer_use_session
    monkeypatch.setenv("TERMINAL_ENV", "local")
    sid = f"sc-{uuid.uuid4().hex}"

    def run(fault):
        socket = _Socket(fault)
        socket.sid = sid
        apply_client_capabilities(socket, {"device": {**_descriptor(tmp_path, tmp_path), "computer_use": True}})
        turn = user_device_sidecar.bind(sid, sid, socket)

        def call(args):
            return json.JSONDecoder().raw_decode(handle_function_call(
                "computer_use", {**args, "device": "user"}, task_id=sid, session_id=sid))[0]
        try:
            captured = call({"action": "capture", "mode": "ax", "app": "Synth"})
            assert not captured.get("error"), captured
            return call({"action": "click", "coordinate": [20, 20]}), socket.applied
        finally:
            socket.closed = True
            user_device_sidecar.release(turn)

    token = set_current_session_key(sid)
    enable_session_yolo(sid)
    yield run
    disable_session_yolo(sid)
    reset_current_session_key(token)
    release_computer_use_session(sid)
    release_session_devices(user_device_sidecar._OWNER, [sid])


def test_a_sidecar_click_with_no_answer_may_have_run(click):
    result, applied = click("unanswered")
    assert applied == 1
    assert result["code"] == "transport_outcome_unknown", result
    assert result["verdict"]["decision"] == "verify_fresh_state"


@pytest.mark.parametrize("fault", [4403, 4500])
def test_a_sidecar_click_the_app_refused_did_not_run(click, fault):
    result, applied = click(fault)
    assert applied == 0
    assert "code" not in result and "did not run this" in result["message"], result


def test_a_sidecar_request_that_was_never_sent_is_not_unknown(tmp_path):
    from tools.user_device.routes import DeviceRequestError
    socket, sid = _Socket(None), f"sc-{uuid.uuid4().hex}"
    apply_client_capabilities(socket, {"device": _descriptor(tmp_path, tmp_path)})
    user_device_sidecar.note(sid, socket)
    route = session_route(user_device_sidecar._OWNER, sid)
    try:
        for block in (lambda: setattr(socket, "closed", True), route.withdraw):
            block()
            with pytest.raises(DeviceRequestError) as refused:
                route.request("device.exec", {}, timeout=1)
            assert not refused.value.outcome_unknown
        assert socket.frames == []
    finally:
        release_session_devices(user_device_sidecar._OWNER, [sid])
