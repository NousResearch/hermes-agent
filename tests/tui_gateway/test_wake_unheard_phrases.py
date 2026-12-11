"""A wake phrase the keyword model cannot spell is reported where the user sees wake state."""

import types

import pytest

from speech.wake_word import listener as wake_word
from speech.wake_word.phrases import NoHearablePhrase, UnheardPhrase
from tui_gateway import server
from tui_gateway.transport import bind_transport, reset_transport


class _DeafToJose:
    """An armed engine that dropped Hermes's "hey josé": the model has no piece for É."""

    frame_length = 1280
    last_match = None
    unheard = (UnheardPhrase("hey josé", "default", "cannot_spell"),
               UnheardPhrase("hey team", "b", "taken_by", "a"))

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


def _ready(monkeypatch):
    monkeypatch.setattr(wake_word, "load_wake_word_config", lambda: {
        "enabled": True, "phrase": "hey worker", "surface": "auto", "capture": "client",
        "start_new_session": True})
    monkeypatch.setattr(wake_word, "check_wake_word_requirements", lambda _cfg: {
        "available": True, "phrase": "hey worker", "provider": "sherpa", "hint": "", "capture": "client"})


def test_wake_start_and_status_name_the_phrases_nobody_will_hear(monkeypatch):
    _ready(monkeypatch)
    monkeypatch.setattr(wake_word, "_build_engine", lambda _cfg: _DeafToJose())
    transport = types.SimpleNamespace(_closed=False, write=lambda _obj: True, close=lambda: None)
    server._wake_owner_transport, server._wake_owner_surface = None, ""
    try:
        started = _call("wake.start", transport)
        status = _call("wake.status", transport)
    finally:
        wake_word.stop_listening(owner=transport)
        server._wake_owner_transport, server._wake_owner_surface = None, ""

    dropped = [{"phrase": "hey josé", "profile": "default", "reason": "cannot_spell"},
               {"phrase": "hey team", "profile": "b", "reason": "taken_by", "taken_by": "a"}]
    assert started["started"] is True
    assert started["unheard"] == dropped
    assert status["listening"] is True
    assert status["unheard"] == dropped


def test_a_listener_that_can_hear_no_phrase_refuses_with_the_list(monkeypatch):
    _ready(monkeypatch)
    unheard = (UnheardPhrase("hey josé", "default", "cannot_spell"),)

    def deaf(_cfg):
        raise NoHearablePhrase(unheard)

    monkeypatch.setattr(wake_word, "_build_engine", deaf)
    transport = types.SimpleNamespace(_closed=False, write=lambda _obj: True, close=lambda: None)
    server._wake_owner_transport, server._wake_owner_surface = None, ""
    try:
        started = _call("wake.start", transport)
    finally:
        server._wake_owner_transport, server._wake_owner_surface = None, ""

    assert started == {"started": False, "reason": "unheard",
                       "unheard": [{"phrase": "hey josé", "profile": "default", "reason": "cannot_spell"}]}


@pytest.mark.parametrize("saved", [None, False])
def test_a_gesture_that_can_hear_no_phrase_leaves_wake_enabled_as_it_was(monkeypatch, saved):
    # The click flips wake_word.enabled on before the engine builds; when it then hears nothing,
    # the file must end as it started. Unset stays UNSET: an explicit false would read as an
    # opt-out and drop Hermes from every other agent's listener.
    from hermes_cli.config import read_user_config_raw
    from hermes_constants import get_hermes_home

    config_path = get_hermes_home() / "config.yaml"
    line = "" if saved is None else "  enabled: false\n"
    config_path.write_text(f"wake_word:\n  phrase: hey worker\n{line}", encoding="utf-8")
    monkeypatch.setattr(wake_word, "load_wake_word_config", lambda: {
        "enabled": False, "phrase": "hey worker", "surface": "auto", "capture": "client",
        "start_new_session": True})
    monkeypatch.setattr(wake_word, "check_wake_word_requirements", lambda _cfg: {
        "available": True, "phrase": "hey worker", "provider": "sherpa", "hint": "", "capture": "client"})

    def deaf(_cfg):
        assert read_user_config_raw(config_path)["wake_word"]["enabled"] is True  # the flip landed
        raise NoHearablePhrase((UnheardPhrase("hey josé", "default", "cannot_spell"),))

    monkeypatch.setattr(wake_word, "_build_engine", deaf)
    transport = types.SimpleNamespace(_closed=False, write=lambda _obj: True, close=lambda: None)
    server._wake_owner_transport, server._wake_owner_surface = None, ""
    token = bind_transport(transport)
    try:
        started = server.handle_request({"id": "click", "method": "wake.start",
                                         "params": {"surface": "gui", "persist": True}})["result"]
    finally:
        reset_transport(token)
        server._wake_owner_transport, server._wake_owner_surface = None, ""

    assert started["started"] is False and started["reason"] == "unheard"
    wake = read_user_config_raw(config_path)["wake_word"]
    assert wake.get("enabled", "unset") == ("unset" if saved is None else False)
