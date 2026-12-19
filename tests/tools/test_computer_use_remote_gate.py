"""Focused tests for remote CUA gating on placed tasks and pinned cua-driver."""

from __future__ import annotations

import contextlib
import json
from types import SimpleNamespace

import pytest

from agent.subagents import placement as sub_placement
from tools.computer_use import cua_backend, cua_backend_device, tool as cua_tool
from tools.user_device import binding as ud_binding


class _FakeRoute:
    def __init__(self, *, connected: bool = True, withdrawn: bool = False, descriptor: dict | None = None) -> None:
        self._connected = connected
        self.withdrawn = withdrawn
        self.descriptor = descriptor if descriptor is not None else {"os": "linux", "temp_dir": "/tmp"}

    def connected(self) -> bool:
        return self._connected


@pytest.fixture(autouse=True)
def _clean_placed():
    sub_placement._reset_placed_state_for_tests()
    yield
    sub_placement._reset_placed_state_for_tests()


def _install_backend_spy(monkeypatch):
    calls: list[tuple[str, str | None]] = []
    bd_started: list[bool] = []
    bd_lease_checks: list[bool] = []

    @contextlib.contextmanager
    def _fake_backend_for_call(session_id: str = "", device_task: str | None = None):
        calls.append((session_id, device_task))
        yield SimpleNamespace()

    from bots.desktop import lease as bd_lease, runtime as bd_runtime

    monkeypatch.setattr(cua_tool, "_backend_for_call", _fake_backend_for_call)
    monkeypatch.setattr(cua_tool, "_dispatch", lambda backend, action, args, **kw: json.dumps({"ok": True, "action": action}))
    monkeypatch.setattr(cua_tool, "_request_approval", lambda scope, args: None)
    monkeypatch.setattr(bd_lease, "assert_agent_may_act", lambda: bd_lease_checks.append(True) or None)
    monkeypatch.setattr(bd_runtime, "ensure_started_for_tool", lambda: bd_started.append(True))
    return calls, bd_started, bd_lease_checks


@pytest.mark.parametrize("action", ["capture", "list_windows", "click"])
def test_placed_task_with_allow_cua_false_refused_before_backend(monkeypatch, action):
    calls, bd_started, bd_checks = _install_backend_spy(monkeypatch)
    route = _FakeRoute()
    monkeypatch.setattr(ud_binding, "env_route_for_task", lambda _tid: route)
    sub_placement.mark_placed_task("sa-no-cua", enrolled_target_id="device:w1", kind="device", allow_cua=False)

    res = json.loads(cua_tool.handle_computer_use({"action": action}, task_id="sa-no-cua", session_id="s1"))
    assert res["ok"] is False and res["code"] == "cua_not_allowed"
    assert calls == [] and bd_started == [] and bd_checks == []


def test_placed_task_live_allow_cua_check_and_route_drop_never_fall_back_locally(monkeypatch):
    calls, bd_started, bd_checks = _install_backend_spy(monkeypatch)
    route_holder: list[_FakeRoute | None] = [_FakeRoute()]
    permitted = [True]

    monkeypatch.setattr(ud_binding, "env_route_for_task", lambda _tid: route_holder[0])
    sub_placement.mark_placed_task(
        "sa-cua",
        enrolled_target_id="device:w1",
        kind="device",
        allow_cua=True,
        allow_cua_check=lambda: permitted[0],
    )

    # Admitted when permitted and route is active.
    ok = json.loads(cua_tool.handle_computer_use({"action": "list_windows"}, task_id="sa-cua", session_id="s1"))
    assert ok["ok"] is True
    assert calls == [("s1", "sa-cua")]
    assert bd_started == [] and bd_checks == []

    # Live revocation mid-chat takes effect immediately before _backend_for_call.
    permitted[0] = False
    revoked = json.loads(cua_tool.handle_computer_use({"action": "capture"}, task_id="sa-cua", session_id="s1"))
    assert revoked["ok"] is False and revoked["code"] == "cua_revoked"
    assert len(calls) == 1

    # Route withdrawn -> refused.
    permitted[0] = True
    route_holder[0] = _FakeRoute(withdrawn=True)
    withdrawn = json.loads(cua_tool.handle_computer_use({"action": "capture"}, task_id="sa-cua", session_id="s1"))
    assert withdrawn["ok"] is False and withdrawn["code"] == "remote_route_withdrawn"
    assert len(calls) == 1

    # Route disconnected -> refused.
    route_holder[0] = _FakeRoute(connected=False)
    disc = json.loads(cua_tool.handle_computer_use({"action": "capture"}, task_id="sa-cua", session_id="s1"))
    assert disc["ok"] is False and disc["code"] == "remote_route_disconnected"
    assert len(calls) == 1

    # Descriptor explicitly marks cua_available=False -> refused.
    route_holder[0] = _FakeRoute(descriptor={"os": "linux", "temp_dir": "/tmp", "cua_available": False, "cua_reason": "session_0"})
    unavail = json.loads(cua_tool.handle_computer_use({"action": "capture"}, task_id="sa-cua", session_id="s1"))
    assert unavail["ok"] is False and unavail["code"] == "cua_unavailable" and "session_0" in unavail["error"]

    # Route vanishes completely -> refused, NEVER falls back to local Bot Desktop or backend!
    route_holder[0] = None
    dropped = json.loads(cua_tool.handle_computer_use({"action": "list_windows"}, task_id="sa-cua", session_id="s1"))
    assert dropped["ok"] is False and dropped["code"] == "remote_route_unavailable"
    assert len(calls) == 1 and bd_started == [] and bd_checks == []


def test_placed_task_route_drop_during_approval_refused_before_backend(monkeypatch):
    calls, _bd_started, _bd_checks = _install_backend_spy(monkeypatch)
    route_holder: list[_FakeRoute | None] = [_FakeRoute()]
    monkeypatch.setattr(ud_binding, "env_route_for_task", lambda _tid: route_holder[0])
    sub_placement.mark_placed_task("sa-race", enrolled_target_id="device:w1", kind="device", allow_cua=True)

    def _drop_during_approval(_scope, _args):
        route_holder[0] = None

    monkeypatch.setattr(cua_tool, "_request_approval", _drop_during_approval)
    res = json.loads(cua_tool.handle_computer_use({"action": "click", "coordinate": [10, 10]}, task_id="sa-race"))
    assert res["ok"] is False and res["code"] == "remote_route_unavailable"
    assert calls == []


def test_placed_task_raising_allow_cua_check_and_ssh_kind_fail_closed(monkeypatch):
    calls, _, _ = _install_backend_spy(monkeypatch)
    monkeypatch.setattr(ud_binding, "env_route_for_task", lambda _tid: _FakeRoute())
    sub_placement.mark_placed_task(
        "sa-boom",
        enrolled_target_id="device:w1",
        kind="device",
        allow_cua=True,
        allow_cua_check=lambda: (_ for _ in ()).throw(RuntimeError("hub down")),
    )
    res = json.loads(cua_tool.handle_computer_use({"action": "capture"}, task_id="sa-boom"))
    assert res["ok"] is False and res["code"] == "cua_revoked"

    sub_placement.mark_placed_task("sa-ssh", enrolled_target_id="ssh:mac", kind="ssh", allow_cua=True)
    res_ssh = json.loads(cua_tool.handle_computer_use({"action": "capture"}, task_id="sa-ssh"))
    assert res_ssh["ok"] is False and res_ssh["code"] == "cua_not_allowed"
    assert calls == []


def test_device_backend_honors_pinned_cua_driver_and_validates(monkeypatch):
    pinned = "/home/worker/.hermes/tools/cua-driver-0.76.3-linux-x64/cua-driver"
    route = _FakeRoute(descriptor={"os": "linux", "temp_dir": "/tmp", "cua_driver": pinned})
    monkeypatch.setattr(cua_backend_device, "env_route_for_task", lambda _tid: route)

    backend = cua_backend_device.device_backend("sa-1", "standard")
    cmd = backend._session._driver("status")
    assert cmd.startswith(f"{pinned} status --socket ")
    assert pinned in backend._session._watched_serve()

    # Windows descriptor path is converted for Git Bash.
    win_route = _FakeRoute(
        descriptor={"os": "windows", "temp_dir": "/c/Temp", "cua_driver": r"C:\Users\dev\cua-driver.exe"}
    )
    monkeypatch.setattr(cua_backend_device, "env_route_for_task", lambda _tid: win_route)
    win_backend = cua_backend_device.device_backend("sa-win", "standard")
    assert win_backend._session._driver("status").startswith("/c/Users/dev/cua-driver.exe status ")

    # Control characters in cua_driver descriptor are rejected.
    bad_route = _FakeRoute(descriptor={"os": "linux", "temp_dir": "/tmp", "cua_driver": "/bin/cua\nrm -rf /"})
    monkeypatch.setattr(cua_backend_device, "env_route_for_task", lambda _tid: bad_route)
    with pytest.raises(ValueError, match="control characters"):
        cua_backend_device.device_backend("sa-bad", "standard")

    # Omitting cua_driver keeps honoring module-level _DRIVER.
    plain_route = _FakeRoute(descriptor={"os": "linux", "temp_dir": "/tmp"})
    monkeypatch.setattr(cua_backend_device, "env_route_for_task", lambda _tid: plain_route)
    monkeypatch.setattr(cua_backend_device, "_DRIVER", "/custom/override-driver")
    plain_backend = cua_backend_device.device_backend("sa-plain", "standard")
    assert plain_backend._session._driver("status").startswith("/custom/override-driver status ")


def test_remote_empty_discovery_does_not_blame_host_display(monkeypatch):
    monkeypatch.delenv("DISPLAY", raising=False)
    monkeypatch.setattr(cua_backend, "_linux_session_locked", lambda: (_ for _ in ()).throw(AssertionError("must not probe host loginctl")))

    reason = cua_backend._empty_discovery_reason(remote=True)
    assert "remote device" in reason
    assert "DISPLAY" not in reason

    backend = object.__new__(cua_backend_device.DeviceCuaBackend)
    backend._active_pid = None
    backend._active_window_id = None
    backend._last_app = None
    backend._last_target = None
    backend._snapshot_tokens = {}
    monkeypatch.setattr(backend, "list_windows", list, raising=False)
    cap = backend.capture(mode="ax")
    assert cap.width == 0 and cap.height == 0
    assert "remote device" in cap.window_title
    assert "DISPLAY" not in cap.window_title
