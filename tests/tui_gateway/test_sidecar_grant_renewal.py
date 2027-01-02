import json
import uuid

import pytest

from gateway.user_device_bridge import release_session_devices, session_route
from tests.gateway.test_user_device_bridge import _descriptor
from tests.tui_gateway.test_user_device_sidecar import _DesktopSocket
from tools.calls import handle_function_call
from tui_gateway import server_requests, user_device_sidecar
from tui_gateway.connection_capabilities import apply_client_capabilities


class RestartedDesktop(_DesktopSocket):
    def _answer(self, frame):
        if (
            frame["method"] == "device.exec"
            and frame["params"]["grant"] not in self.grants
        ):
            error = {"code": 4403, "message": "no such grant"}
            server_requests.resolve_response(
                {"jsonrpc": "2.0", "id": frame["id"], "error": error}, self
            )
            return
        super()._answer(frame)


@pytest.mark.platforms("posix")
def test_sidecar_renews_a_forgotten_session_grant_after_reconnect(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("TERMINAL_ENV", "local")
    sid = f"sc-{uuid.uuid4().hex}"
    original, restarted = _DesktopSocket(), RestartedDesktop()
    capabilities = {"device": _descriptor(tmp_path, tmp_path)}
    apply_client_capabilities(original, capabilities)
    user_device_sidecar.note(sid, original)
    route = session_route(user_device_sidecar._OWNER, sid)
    assert route is not None
    route.grants.keep_session("g-chat", None)
    original.closed = True
    apply_client_capabilities(restarted, capabilities)
    token = user_device_sidecar.bind(sid, sid, restarted)
    try:
        args = {"command": "printf renewed", "device": "user"}
        result = json.loads(handle_function_call("terminal", args, task_id=sid))
        assert result.get("output", "").strip() == "renewed", result
        assert len(restarted.requests("device.authorize")) == 1
    finally:
        user_device_sidecar.release(token)
        release_session_devices(user_device_sidecar._OWNER, [sid])
