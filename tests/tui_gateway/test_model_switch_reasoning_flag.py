"""``config.set model "X --reasoning <level>"`` on the TUI gateway: the effort rides with the pick.

Applied AFTER the live swap (``agent.switch_model`` re-resolves ``reasoning_config`` from
config.yaml) and scoped like the pick: a session pin by default, ``agent.reasoning_effort`` on
``--global``. The Ink TUI picker and the classic CLI both emit this exact shape.
"""

import threading
from types import SimpleNamespace

import pytest

from tui_gateway import server


class _Agent:
    def __init__(self):
        self.model, self.provider, self.base_url, self.api_key, self.api_mode = "old", "nous", "", "", ""
        self.reasoning_config = {"enabled": True, "effort": "medium"}

    def switch_model(self, **kw):
        self.model = kw.get("new_model", self.model)
        self.provider = kw.get("new_provider", self.provider)
        self.reasoning_config = {"enabled": True, "effort": "medium"}  # re-resolved from config


@pytest.fixture
def _quiet_switch(monkeypatch):
    result = SimpleNamespace(
        success=True, new_model="new/model", target_provider="nous", base_url="", api_key="key",
        api_mode="chat_completions", warning_message="", model_info=None, error_message="",
        runtime_capabilities=None)
    monkeypatch.setattr("hermes_cli.model_switch.switch_model", lambda **_kw: result)
    monkeypatch.setattr("hermes_cli.model_switch.persist_model_selection", lambda _r: None)
    monkeypatch.setattr("hermes_cli.model_cost_guard.expensive_model_warning", lambda *a, **k: None)
    for name in ("_restart_slash_worker", "_persist_live_session_runtime", "_persist_live_session_system_prompt",
                 "_append_model_switch_marker", "_emit_session_info"):
        monkeypatch.setattr(server, name, lambda *a, **k: None)
    monkeypatch.setattr(server, "_pending_switch_selection_warning", lambda *a, **k: None)
    monkeypatch.setattr(server, "_expensive_model_confirm", lambda *a, **k: None)
    monkeypatch.setattr(server, "_merge_preflight_warning", lambda *a, **k: None)
    monkeypatch.setattr(server, "_emit", lambda *a, **k: None)
    monkeypatch.setattr(server, "_load_reasoning_config",
                        lambda model="": {"enabled": True, "effort": "low"})
    written = {}
    monkeypatch.setattr(server, "_write_config_key", lambda k, v: written.__setitem__(k, v))
    return written


def test_reasoning_flag_survives_the_swap_and_pins_the_session(_quiet_switch):
    agent = _Agent()
    session = {"agent": agent}

    out = server._apply_model_switch("sid", session, "new/model --provider nous --reasoning high --session")

    assert out["value"] == "new/model"
    assert agent.reasoning_config == {"enabled": True, "effort": "high"}
    assert session["create_reasoning_override"] == {"enabled": True, "effort": "high"}
    assert "agent.reasoning_effort" not in _quiet_switch


def test_reasoning_flag_with_global_writes_config_and_drops_the_pin(_quiet_switch):
    agent = _Agent()
    session = {"agent": agent, "create_reasoning_override": {"enabled": True, "effort": "low"}}

    server._apply_model_switch("sid", session, "new/model --provider nous --reasoning none --global")

    assert agent.reasoning_config == {"enabled": False}
    assert _quiet_switch["agent.reasoning_effort"] == "none"
    assert "create_reasoning_override" not in session

    with pytest.raises(ValueError):
        server._apply_model_switch("sid", {"agent": _Agent()}, "new/model --reasoning turbo")


def _config_set(params):
    return server._methods["config.set"]("rid", params)


def test_deferred_explicit_reasoning_does_not_drop_newer_auto_reset(_quiet_switch):
    agent = _Agent()
    session = {"agent": agent, "running": True, "_compute_host_active": True,
               "history_lock": threading.Lock()}
    server._sessions["sid-order-a"] = session
    try:
        queued = _config_set({
            "session_id": "sid-order-a", "key": "model",
            "value": "new/model --provider nous --reasoning high --session",
        })
        assert queued["result"]["deferred"] is True
        reset = _config_set({
            "session_id": "sid-order-a", "key": "reasoning", "value": "auto", "scope": "session",
        })
        reset_id = session["reasoning_reset"]

        server._apply_pending_model_switch("sid-order-a", session)

        assert reset["result"]["value"] == "auto"
        assert session["reasoning_reset"] == reset_id
        assert server._load_reasoning_config(agent.model) == {"enabled": True, "effort": "low"}
    finally:
        server._sessions.pop("sid-order-a", None)


def test_newer_deferred_explicit_reasoning_invalidates_older_auto_reset(_quiet_switch):
    agent = _Agent()
    session = {"agent": agent, "running": True, "_compute_host_active": True,
               "history_lock": threading.Lock()}
    server._sessions["sid-order-b"] = session
    try:
        reset = _config_set({
            "session_id": "sid-order-b", "key": "reasoning", "value": "auto", "scope": "session",
        })
        reset_id = session["reasoning_reset"]
        queued = _config_set({
            "session_id": "sid-order-b", "key": "model",
            "value": "new/model --provider nous --reasoning high --session",
        })
        assert session.get("reasoning_reset") != reset_id

        server._apply_pending_model_switch("sid-order-b", session)

        assert reset["result"]["value"] == "auto"
        assert queued["result"]["deferred"] is True
        assert session["reasoning_inherit"] is False
        assert session["create_reasoning_override"] == {"enabled": True, "effort": "high"}
        assert agent.reasoning_config == {"enabled": True, "effort": "high"}
    finally:
        server._sessions.pop("sid-order-b", None)
