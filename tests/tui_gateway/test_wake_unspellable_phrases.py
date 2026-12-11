"""A wake phrase the keyword model cannot spell is reported where the user sees wake state."""

import types

from speech.wake_word import listener as wake_word
from tui_gateway import methods_voice, server
from tui_gateway.transport import bind_transport, reset_transport


class _DeafToJose:
    """An armed engine that dropped Hermes's "hey josé": the model has no piece for É."""

    frame_length = 1280
    last_match = None
    unspellable = (("hey josé", "default"),)

    def process(self, frame) -> bool:
        return False

    def reset(self) -> None:
        pass

    def close(self) -> None:
        pass


def _call(method: str, transport) -> dict:
    token = bind_transport(transport)
    try:
        return server.handle_request({"id": method, "method": method,
                                      "params": {"surface": "gui", "client_capture": True}})["result"]
    finally:
        reset_transport(token)


def test_wake_start_and_status_name_the_phrase_nobody_will_hear(monkeypatch):
    monkeypatch.setattr(wake_word, "load_wake_word_config", lambda: {
        "enabled": True, "phrase": "hey worker", "surface": "auto", "capture": "client",
        "start_new_session": True})
    monkeypatch.setattr(wake_word, "check_wake_word_requirements", lambda _cfg: {
        "available": True, "phrase": "hey worker", "provider": "sherpa", "hint": "", "capture": "client"})
    monkeypatch.setattr(wake_word, "_build_engine", lambda _cfg: _DeafToJose())
    transport = types.SimpleNamespace(_closed=False, write=lambda _obj: True, close=lambda: None)
    methods_voice._wake_owner_transport, methods_voice._wake_owner_surface = None, ""
    try:
        started = _call("wake.start", transport)
        status = _call("wake.status", transport)
    finally:
        wake_word.stop_listening(owner=transport)
        methods_voice._wake_owner_transport, methods_voice._wake_owner_surface = None, ""

    dropped = [{"phrase": "hey josé", "profile": "default"}]
    assert started["started"] is True
    assert started["unspellable"] == dropped
    assert status["listening"] is True
    assert status["unspellable"] == dropped
