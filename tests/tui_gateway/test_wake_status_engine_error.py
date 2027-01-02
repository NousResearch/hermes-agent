"""``wake.status`` says when the armed engine is failing, instead of a plain LISTENING (#127034)."""

import types

from speech.wake_word import listener
from tui_gateway import server
from tui_gateway.transport import bind_transport, reset_transport


def _status(monkeypatch, failing: str) -> dict:
    monkeypatch.setattr(listener, "load_wake_word_config", lambda: {"enabled": True, "capture": "client"})
    monkeypatch.setattr(listener, "check_wake_word_requirements", lambda _cfg: {
        "available": True, "phrase": "hey hermes", "provider": "openwakeword", "hint": "", "capture": "client"})
    monkeypatch.setattr(listener, "owns_listener", lambda _owner: True)
    monkeypatch.setattr(listener, "is_listening", lambda: True)
    monkeypatch.setattr(listener, "audio_is_silent", lambda: False)
    monkeypatch.setattr(listener, "engine_error", lambda: failing)
    monkeypatch.setattr(listener, "get_input_device_status", lambda _cfg=None: {"selector": "client"})
    token = bind_transport(types.SimpleNamespace(_closed=False, write=lambda _obj: True, close=lambda: None))
    try:
        return server.handle_request({"id": "s", "method": "wake.status",
                                      "params": {"surface": "gui", "client_capture": True}})["result"]
    finally:
        reset_transport(token)


def test_status_reports_a_failing_engine_with_a_hint(monkeypatch):
    status = _status(monkeypatch, "RuntimeError: TfLiteTensorCopyToBuffer failed")

    assert status["listening"] is True
    assert status["engine_error"] == "RuntimeError: TfLiteTensorCopyToBuffer failed"
    assert "cannot be detected" in status["hint"] and "TfLiteTensorCopyToBuffer" in status["hint"]


def test_status_of_a_healthy_engine_carries_no_error(monkeypatch):
    status = _status(monkeypatch, "")

    assert (status["engine_error"], status["hint"]) == ("", "")
