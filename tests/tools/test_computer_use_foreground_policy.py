"""``computer_use.foreground: deny`` keeps every input in the background, in every approval mode.

Stdlib + pytest + unittest.mock only. No live cua-driver, no network.
"""

from __future__ import annotations

import json
from unittest.mock import patch

import pytest
from hermes_constants import get_hermes_home
from tests.computer_use_fakes import NoopBackend, reset_backend
from tools.computer_use import tool as cu
from tools.computer_use.backend import ActionResult
from tools.computer_use.schema import program_schema

# The reply of cua-driver 0.82.1 to a background key press in a Chromium window.
_DROPPED_KEY_TEXT = (
    "Sent, effect not verified: Pressed return on pid 650. Chromium and Electron apps often drop background key "
    "events, so this one may not have arrived. If the window shows no change, retry with "
    'delivery_mode:"foreground" and window_id.'
)
_TO_FOREGROUND = {"reason": "delivery_failed", "target": "foreground"}


@pytest.fixture(autouse=True)
def _reset():
    reset_backend()
    yield
    reset_backend()


@pytest.fixture
def set_foreground():
    def write(value: str) -> None:
        home = get_hermes_home()
        home.mkdir(parents=True, exist_ok=True)
        (home / "config.yaml").write_text(f"computer_use:\n  foreground: {value}\n", encoding="utf-8")
    return write


def _run(args):
    backend = NoopBackend()
    with patch.object(cu, "_new_backend", lambda mode: backend):
        reply = cu.handle_computer_use(args)
    return json.loads(reply), [name for name, _ in backend.calls]


@pytest.mark.parametrize("args", [
    {"action": "click", "coordinate": [5, 5], "delivery_mode": "foreground"},
    {"action": "key", "keys": "return", "delivery_mode": "foreground", "bring_to_front": True},
    {"action": "focus_app", "app": "Safari", "raise_window": True},
    {"action": "run_steps", "delivery_mode": "foreground", "steps": [{"action": "key", "keys": "return"}]},
    {"action": "program", "code": "bind(1, 2)", "delivery_mode": "foreground"},
])
def test_deny_refuses_foreground_with_approvals_off(args, set_foreground, grant_computer_use_approvals):
    set_foreground("deny")
    reply, calls = _run(args)
    assert reply["code"] == "foreground_denied"
    assert "set_value" in reply["error"]
    assert calls == []


@pytest.mark.parametrize("value", ["deny", "never", "false"])
def test_only_allow_opens_the_foreground(value, set_foreground, grant_computer_use_approvals):
    set_foreground(value)
    reply, calls = _run({"action": "click", "coordinate": [5, 5], "delivery_mode": "foreground"})
    assert reply["code"] == "foreground_denied"
    assert calls == []


def test_deny_lets_background_input_through(set_foreground, grant_computer_use_approvals):
    set_foreground("deny")
    reply, calls = _run({"action": "click", "coordinate": [5, 5]})
    assert reply["ok"] is True
    assert calls == ["click"]


@pytest.mark.parametrize(("value", "mode"), [("allow", "foreground"), ("deny", "background")])
def test_program_without_a_mode_follows_the_setting(value, mode, set_foreground):
    set_foreground(value)
    seen = {}

    def preflight(action, args):
        seen.update(args)
        return json.dumps({"stopped": True})

    with patch.object(cu, "_admit_sequence", lambda *a: {}), patch.object(cu, "_preflight", preflight):
        cu.handle_computer_use({"action": "program", "code": "click(5, 5)"})
    assert seen["delivery_mode"] == mode


def _dropped_key() -> ActionResult:
    return ActionResult(ok=True, action="press_key", message=_DROPPED_KEY_TEXT, effect="unverifiable",
                        escalation=dict(_TO_FOREGROUND),
                        meta={"escalation": dict(_TO_FOREGROUND), "summary": _DROPPED_KEY_TEXT, "route": "synthetic_events"})


def test_deny_removes_the_drivers_foreground_advice(set_foreground):
    set_foreground("deny")
    reply = json.loads(cu._text_response(_dropped_key()))
    assert "foreground" not in json.dumps({k: v for k, v in reply.items() if k != "verdict"})
    assert reply["message"].endswith("so this one may not have arrived.")
    assert reply["meta"]["route"] == "synthetic_events"


def test_deny_keeps_other_escalations(set_foreground):
    set_foreground("deny")
    reply = json.loads(cu._text_response(ActionResult(
        ok=True, action="click", effect="suspected_noop", escalation={"recommended": "px", "reason": "empty tree"})))
    assert reply["escalation"]["recommended"] == "px"
    assert "delivery_mode='foreground'" not in reply["verdict"]["hint"]


def test_deny_offers_a_background_route_for_input_that_did_not_land(set_foreground):
    set_foreground("deny")
    reply = json.loads(cu._text_response(ActionResult(
        ok=True, action="click", effect="suspected_noop", escalation={"recommended": "foreground"})))
    assert "escalation" not in reply
    assert "recommended" not in reply["verdict"]
    assert "set_value" in reply["verdict"]["hint"]


def test_allow_keeps_the_drivers_reply(set_foreground):
    set_foreground("allow")
    reply = json.loads(cu._text_response(_dropped_key()))
    assert reply["message"] == _DROPPED_KEY_TEXT
    assert reply["escalation"] == _TO_FOREGROUND


def test_schema_does_not_offer_what_the_setting_refuses(set_foreground):
    with patch("tools.computer_use.schema.available", return_value=True):
        set_foreground("allow")
        assert program_schema()["parameters"]["properties"]["delivery_mode"]["enum"] == ["background", "foreground"]
        set_foreground("deny")
        denied = program_schema()
    assert denied["parameters"]["properties"]["delivery_mode"]["enum"] == ["background"]
    assert "Programs default to foreground" not in denied["description"]
