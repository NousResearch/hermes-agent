"""point dispatch, approval scopes, and foreground-consent gates for physical pointer movement."""
import json

import pytest

import approval.gate
from tests.computer_use_fakes import NoopBackend, reset_backend
from tools.computer_use import tool


@pytest.fixture(autouse=True)
def _clean():
    reset_backend()
    yield
    reset_backend()


@pytest.fixture
def approval_spy(monkeypatch):
    calls = []
    state = {"approved": True}
    def fake_gate(**kwargs):
        calls.append(kwargs)
        return {"approved": state["approved"], "message": "denied by test"}
    monkeypatch.setattr(approval.gate, "_run_approval_gate", fake_gate)
    return calls, state


@pytest.fixture
def recording_backend(monkeypatch):
    b = NoopBackend()
    seen = []
    def fake_point(*, x, y, scope="window", delivery_mode=None, bring_to_front=False):
        from tools.computer_use.backend import ActionResult
        seen.append({"x": x, "y": y, "scope": scope, "delivery_mode": delivery_mode, "bring_to_front": bring_to_front})
        return ActionResult(ok=True, action="point")
    b.point = fake_point
    monkeypatch.setattr(tool, "_new_backend", lambda mode: b)
    return b, seen


def test_point_is_destructive_in_registry_so_standalone_approval_is_not_skipped(approval_spy):
    assert tool._ACTIONS["point"].destructive is True
    calls, _ = approval_spy
    assert tool._preflight("point", {"coordinate": [10, 20], "scope": "window"}) is None
    assert len(calls) == 1 and calls[0]["pattern_key"] == "cua:point:background"


def test_point_desktop_uses_foreground_approval_scope(approval_spy):
    calls, _ = approval_spy
    assert tool._preflight("point", {"coordinate": [10, 20], "scope": "desktop", "delivery_mode": "foreground"}) is None
    assert len(calls) == 1 and calls[0]["pattern_key"] == "cua:point:foreground"


def test_point_desktop_without_foreground_delivery_refused_before_any_approval_prompt(approval_spy):
    calls, _ = approval_spy
    err = tool._preflight("point", {"coordinate": [10, 20], "scope": "desktop"})
    assert err is not None
    assert json.loads(err)["code"] == "desktop_point_requires_foreground"
    assert calls == []


@pytest.mark.parametrize("args", [
    {"coordinate": [10]},                         # too short
    {"coordinate": [1, "2"]},                     # non-int
    {},                                           # missing coordinate
    {"coordinate": [10, 20], "scope": "screen"},  # invalid scope
])
def test_malformed_point_refused_before_approval(args, approval_spy):
    calls, _ = approval_spy
    assert tool._preflight("point", args) is not None
    assert calls == []


def test_denied_approval_blocks_point_delivery(recording_backend, approval_spy, monkeypatch):
    monkeypatch.setattr(tool, "_backend_for_call", lambda sid, task: __import__("contextlib").nullcontext(recording_backend[0]))
    _, state = approval_spy
    state["approved"] = False
    out = json.loads(tool.handle_computer_use({"action": "point", "coordinate": [10, 20]}, session_id="pt-deny"))
    assert out["error"] == "denied by test"
    assert recording_backend[1] == []


def test_dispatch_passes_point_payload_without_clicking(recording_backend):
    b, seen = recording_backend
    res = json.loads(tool._dispatch(b, "point", {"coordinate": [15, 25], "scope": "window", "delivery_mode": "background"}))
    assert res["ok"] is True
    assert seen == [{"x": 15, "y": 25, "scope": "window", "delivery_mode": "background", "bring_to_front": False}]
    assert not any(name == "click" for name, _ in b.calls)
