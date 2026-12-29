"""The user's computer on the legacy sidecar (a Desktop remote connection to a backend with no session
authority): the same routes and tools, requests over the sidecar's server-request registry, pinned to the
declaring socket. The fake socket answers device.* by running bash (it stands in for the Desktop app)."""
import json
import subprocess
import threading
import uuid

import pytest

from tests.gateway.test_user_device_bridge import _descriptor


class _DesktopSocket:
    """A sidecar transport whose app answers device.* frames on its own thread."""

    def __init__(self):
        self.frames, self.grants, self.closed = [], set(), False
        self.auth_identity = None  # a WSTransport (the legacy path has no ticket identity)

    def write(self, frame):
        frame = json.loads(frame) if isinstance(frame, str) else frame
        self.frames.append(frame)
        if str(frame.get("method", "")).startswith("device."):
            threading.Thread(target=self._answer, args=(frame,), daemon=True).start()
        return True

    def _answer(self, frame):
        from tui_gateway import server_requests
        params, method = frame["params"], frame["method"]
        if method == "device.authorize":
            grant = f"g-{uuid.uuid4().hex}"
            self.grants.add(grant)
            result = {"grant": grant, "scope": "once"}
        elif method == "device.exec":
            assert params["grant"] in self.grants
            proc = subprocess.run(["bash", "-c", params["command"]], input=params.get("stdin"), cwd=params.get("cwd"),
                                  capture_output=True, text=True, timeout=params.get("timeout_s", 60), check=False)
            result = {"output": proc.stdout + proc.stderr, "exit_code": proc.returncode, "truncated": False}
        else:
            result = {"released": True}
        server_requests.resolve_response({"jsonrpc": "2.0", "id": frame["id"], "result": result}, self)

    def requests(self, method):
        return [f for f in self.frames if f.get("method") == method]


@pytest.mark.platforms("posix")  # the fake app runs real bash
def test_a_sidecar_session_runs_device_user_calls_on_the_declaring_socket(tmp_path, monkeypatch):
    import tools.terminal_tool  # registers the terminal tool
    from tools.calls import handle_function_call
    from tools.user_device.dispatch import WITHDRAWN_ERROR
    from tui_gateway import user_device_sidecar
    from tui_gateway.connection_capabilities import apply_client_capabilities
    monkeypatch.setenv("TERMINAL_ENV", "local")
    work = tmp_path / "userhome"
    work.mkdir()
    desktop = _DesktopSocket()
    assert apply_client_capabilities(desktop, {"device": _descriptor(tmp_path, work)})["device_bridge"] is True
    sid, task = f"sc-{uuid.uuid4().hex[:8]}", f"sidecar-task-{uuid.uuid4().hex[:8]}"
    assert user_device_sidecar.note(sid, desktop)["device_id"] == "testdevice01"
    assert user_device_sidecar.note(sid, object()) is not None  # a non-declaring viewer changes nothing

    token = user_device_sidecar.bind(sid, task, desktop)
    try:
        ran = json.loads(handle_function_call("terminal", {"command": "pwd", "device": "user"}, task_id=task))
    finally:
        user_device_sidecar.release(token)
    assert ran["output"].strip().splitlines()[-1] == str(work), ran
    assert [f["params"]["session_id"] for f in desktop.requests("device.authorize")] == [sid]
    assert desktop.requests("device.exec") and desktop.requests("device.release")

    apply_client_capabilities(desktop, {"device": None})  # Off
    sent = len(desktop.frames)
    token = user_device_sidecar.bind(sid, task, desktop)
    try:
        off = json.loads(handle_function_call("terminal", {"command": "pwd", "device": "user"}, task_id=task))
    finally:
        user_device_sidecar.release(token)
    assert off == {"success": False, "error": WITHDRAWN_ERROR}
    assert len(desktop.frames) == sent


def test_a_sidecar_chat_forgets_its_grant_when_the_app_redeclares(tmp_path):
    """The sidecar's requests cannot name their agent, so it cannot tell which agent's setting changed: a
    re-declaration from the same computer forgets the chat's grant, and the next action asks again instead of
    reusing one the app has revoked (session-authority routes keep theirs: test_user_device_bridge)."""
    from gateway.user_device_bridge import session_route
    from tui_gateway import user_device_sidecar
    from tui_gateway.connection_capabilities import apply_client_capabilities
    desktop = _DesktopSocket()
    apply_client_capabilities(desktop, {"device": _descriptor(tmp_path, tmp_path)})
    sid = f"sc-{uuid.uuid4().hex[:8]}"
    user_device_sidecar.note(sid, desktop)
    route = session_route(user_device_sidecar._OWNER, sid)
    route.grants.keep_session("g-chat", None)

    apply_client_capabilities(desktop, {"device": _descriptor(tmp_path, tmp_path)})  # another agent's change

    assert route.grants.session_grant() is None
    assert not route.withdrawn


def test_a_sidecar_chat_keeps_its_grant_when_the_app_declares_on_a_new_socket(tmp_path):
    """A new socket of the same computer declaring is a reconnect, not a setting change on the chat's own
    socket: the declaration leaves the sidecar chat alone, also when the socket used the chat before it
    declared, and the chat's next turn notes the new socket with the grant kept (one the app has since revoked
    is refused and asked for again)."""
    from gateway.user_device_bridge import release_session_devices, session_route
    from tui_gateway import user_device_sidecar
    from tui_gateway.connection_capabilities import apply_client_capabilities
    desktop, reborn = _DesktopSocket(), _DesktopSocket()
    device = _descriptor(tmp_path, tmp_path)
    apply_client_capabilities(desktop, {"device": device})
    sid = f"sc-{uuid.uuid4().hex[:8]}"
    user_device_sidecar.note(sid, desktop)
    route = session_route(user_device_sidecar._OWNER, sid)
    route.grants.keep_session("g-chat", None)
    desktop.closed = True  # the app's socket dropped

    user_device_sidecar.note(sid, reborn)  # it has not declared yet
    apply_client_capabilities(reborn, {"device": device})
    assert route.transport is desktop and route.grants.session_grant() == "g-chat"
    user_device_sidecar.note(sid, reborn)  # the chat's next turn
    assert route.transport is reborn and route.connected() and route.grants.session_grant() == "g-chat"
    release_session_devices(user_device_sidecar._OWNER, [sid])


def test_device_requests_are_never_replayed_to_a_resuming_client(tmp_path):
    """A resuming window (or a second window of the same app) must never get an open device.exec again: it would
    run the command a second time, and the params carry stdin (file content)."""
    from tui_gateway import server_requests

    class Silent:
        auth_identity, closed = None, False
        frames = []

        def write(self, frame):
            self.frames.append(frame)
            return True
    sid = f"sc-{uuid.uuid4().hex[:8]}"
    done = threading.Event()
    thread = threading.Thread(target=lambda: (server_requests.send(
        "device.exec", sid, {"device_id": "testdevice01", "exec_id": "e1", "grant": "g", "command": "cat > f",
                             "cwd": str(tmp_path), "stdin": "secret file body", "timeout_s": 5, "login": False},
        timeout=5, transport=Silent()), done.set()), daemon=True)
    thread.start()
    try:
        from tests.waiting import wait_until
        wait_until(lambda: Silent.frames, timeout=5, what="the device.exec frame")
        assert server_requests.open_requests(sid) == []
    finally:
        server_requests.cancel(sid)
        done.wait(5)


def test_a_sidecar_chat_shared_with_a_web_viewer_still_finds_the_desktop(tmp_path):
    """The chat's transport is a FanoutTransport (web viewer + Desktop): the declaring peer is the device."""
    from tui_gateway import user_device_sidecar
    from tui_gateway.connection_capabilities import apply_client_capabilities
    from tui_gateway.transport import FanoutTransport
    desktop = _DesktopSocket()
    apply_client_capabilities(desktop, {"device": _descriptor(tmp_path, tmp_path)})
    sid = f"sc-{uuid.uuid4().hex[:8]}"
    assert user_device_sidecar.note(sid, FanoutTransport(_DesktopSocket(), desktop))["device_id"] == "testdevice01"
    from gateway.user_device_bridge import session_route
    assert session_route(user_device_sidecar._OWNER, sid).transport is desktop  # requests go to Desktop only


def test_turning_execution_on_in_an_existing_sidecar_chat_rebuilds_its_agent_once(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from tui_gateway import server
    from tui_gateway.connection_capabilities import apply_client_capabilities
    rebuilt = []

    def rebuild(sid, session, **_):
        session["agent"] = SimpleNamespace(user_device=user_device_sidecar_note(sid, session))
        rebuilt.append(sid)
        return session["agent"]
    from tui_gateway import user_device_sidecar

    def user_device_sidecar_note(sid, session):
        return user_device_sidecar.note(sid, session["transport"])
    monkeypatch.setattr(server, "_rebuild_session_agent", rebuild)
    desktop = _DesktopSocket()
    sid = f"sc-{uuid.uuid4().hex[:8]}"
    session = {"agent": SimpleNamespace(user_device=None), "transport": desktop, "session_key": sid}
    user_device_sidecar.sync_agent(sid, session, lambda: server._rebuild_for_user_device(sid, session))
    assert rebuilt == []  # execution Off: nothing to change
    apply_client_capabilities(desktop, {"device": _descriptor(tmp_path, tmp_path)})  # turned On
    user_device_sidecar.sync_agent(sid, session, lambda: server._rebuild_for_user_device(sid, session))
    user_device_sidecar.sync_agent(sid, session, lambda: server._rebuild_for_user_device(sid, session))
    assert rebuilt == [sid] and session["agent"].user_device["device_id"] == "testdevice01"
    apply_client_capabilities(desktop, {"device": {"device_id": "testdevice01", "mode": "off"}})
    user_device_sidecar.sync_agent(sid, session, lambda: server._rebuild_for_user_device(sid, session))
    assert rebuilt == [sid]  # Off withdraws the same device: the agent and its prompt cache stay


def test_a_chat_whose_desktop_declared_the_computer_never_moves_to_a_compute_worker(tmp_path, monkeypatch):
    """With dashboard.turn_isolation on, a lazy session's turns go to a compute worker, which can neither
    reach the declaring socket nor offer the device: such a chat keeps its turns in this process."""
    from tui_gateway import server
    from tui_gateway.connection_capabilities import apply_client_capabilities
    from tui_gateway.transport import FanoutTransport
    monkeypatch.delenv("HERMES_COMPUTE_HOST_CHILD", raising=False)
    cfg = {"turn_isolation": True}
    desktop, viewer = _DesktopSocket(), _DesktopSocket()
    lazy = {"agent": None, "agent_ready": object()}
    assert server._session_uses_compute_host({**lazy, "transport": viewer}, cfg) is True
    apply_client_capabilities(desktop, {"device": _descriptor(tmp_path, tmp_path)})
    assert server._session_uses_compute_host({**lazy, "transport": desktop}, cfg) is False
    assert server._session_uses_compute_host({**lazy, "transport": FanoutTransport(viewer, desktop)}, cfg) is False
    off = _DesktopSocket()  # the setting Off (the default): nothing to keep in-process for, the worker runs it
    apply_client_capabilities(off, {"device": {"device_id": "testdevice02", "mode": "off"}})
    assert server._session_uses_compute_host({**lazy, "transport": off}, cfg) is True


def test_a_chat_shared_by_two_computers_keeps_the_one_that_attached_or_submitted(tmp_path):
    """Two Desktops with execution on view one sidecar chat: another computer viewing it never takes it
    over; submitting from a computer (its own socket) makes that computer the chat's device."""
    from gateway.user_device_bridge import session_route
    from tui_gateway import user_device_sidecar
    from tui_gateway.connection_capabilities import apply_client_capabilities
    from tui_gateway.transport import FanoutTransport
    first, second = _DesktopSocket(), _DesktopSocket()
    apply_client_capabilities(first, {"device": {**_descriptor(tmp_path, tmp_path), "device_id": "computer-one"}})
    apply_client_capabilities(second, {"device": {**_descriptor(tmp_path, tmp_path), "device_id": "computer-two"}})
    sid = f"sc-{uuid.uuid4().hex[:8]}"
    shared = FanoutTransport(first, second)

    def device():
        return session_route(user_device_sidecar._OWNER, sid).descriptor["device_id"]
    assert user_device_sidecar.note(sid, first)["device_id"] == "computer-one"  # it opened the chat
    user_device_sidecar.note(sid, shared)  # the second computer is now watching too
    assert device() == "computer-one"
    user_device_sidecar.note(sid, second)  # it submits
    assert device() == "computer-two"
    user_device_sidecar.note(sid, shared)
    assert device() == "computer-two"
    user_device_sidecar.note(sid, first)  # the earlier one submits again
    assert device() == "computer-one" and session_route(user_device_sidecar._OWNER, sid).transport is first


def test_a_device_rebuild_keeps_the_turns_model_including_a_once_pick(monkeypatch):
    """/model X --once switched the live agent without a saved override: the agent rebuilt for a device
    change runs that same model, provider and reasoning effort this turn."""
    from types import SimpleNamespace
    from tui_gateway import server

    class Agent(SimpleNamespace):
        def switch_model(self, new_model, new_provider, api_key, base_url, api_mode, capabilities=None):
            self.model, self.provider, self.api_key, self.base_url, self.api_mode = (
                new_model, new_provider, api_key, base_url, api_mode)

    once = Agent(model="once-model", provider="nous", api_key="k", base_url="https://once/v1", api_mode="chat",
                 reasoning_config={"effort": "high"})
    fresh = Agent(model="config-model", provider="other", api_key="c", base_url="https://cfg/v1", api_mode="chat",
                  reasoning_config=None)

    def rebuild(sid, session, **_):
        session["agent"] = fresh
        return fresh
    monkeypatch.setattr(server, "_rebuild_session_agent", rebuild)
    sid = f"sc-{uuid.uuid4().hex[:8]}"
    server._rebuild_for_user_device(sid, {"agent": once, "session_key": sid})
    assert (fresh.model, fresh.provider, fresh.base_url) == ("once-model", "nous", "https://once/v1")
    assert fresh.reasoning_config == {"effort": "high"}


def test_a_device_rebuild_inside_a_turn_keeps_the_turns_session_route(monkeypatch):
    """Turn preparation binds the session key and UI id before the device sync runs; the rebuild must
    not open and clear its own scope (clearing is not nestable and would empty both for the turn)."""
    from types import SimpleNamespace
    from gateway.session_context import get_session_env, reset_session_vars
    from tui_gateway import server

    agent = SimpleNamespace(model="m", provider="p", base_url="", reasoning_config=None)
    monkeypatch.setattr(server, "_rebuild_session_agent", lambda *_a, **_kw: agent)
    sid = f"sc-{uuid.uuid4().hex[:8]}"
    session = {"agent": agent, "session_key": "turn-key"}
    server._set_session_context("turn-key", ui_session_id=sid)
    try:
        server._rebuild_for_user_device(sid, session)

        assert (get_session_env("HERMES_SESSION_KEY"), get_session_env("HERMES_UI_SESSION_ID")) == ("turn-key", sid)
    finally:
        reset_session_vars()
