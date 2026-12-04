"""``voice.spoken_reply``: a chained voice turn asks for a leading <spoken> block (opt-in)."""
import threading
import types

import pytest

from gateway.session_surface import surface_note
from speech.voice.spoken_reply import SPOKEN_REPLY_NOTE, spoken_reply_enabled, spoken_reply_note


@pytest.fixture
def voice_config(monkeypatch):
    config = {"voice": {}}
    monkeypatch.setattr("hermes_cli.config.load_config", lambda *a, **k: config)
    return config["voice"]


@pytest.mark.parametrize("value, expected", [
    (True, True), ("true", True), ("on", True), (False, False), ("no", False), (None, False), (1, False)])
def test_enabled_reads_the_voice_section(value, expected):
    assert spoken_reply_enabled({"spoken_reply": value}) is expected


def test_off_by_default_and_on_an_unreadable_config(monkeypatch):
    assert spoken_reply_note({}) == ""
    monkeypatch.setattr("hermes_cli.config.load_config", lambda *a, **k: (_ for _ in ()).throw(OSError("x")))
    assert spoken_reply_enabled() is False


def test_voice_turn_gets_the_note_only_when_enabled(voice_config):
    assert surface_note({"voice_turn": True}) == ""
    voice_config["spoken_reply"] = True
    assert surface_note({"voice_turn": True}) == SPOKEN_REPLY_NOTE
    assert "<spoken>" in SPOKEN_REPLY_NOTE


def test_only_voice_turns_get_it(voice_config):
    voice_config["spoken_reply"] = True
    assert surface_note({}) == ""
    assert surface_note({"interrupted": True}).count("<spoken>") == 0


def test_live_voice_keeps_its_own_contract(voice_config):
    voice_config["spoken_reply"] = True
    note = surface_note({"surface": "voice-live", "voice_turn": True})
    assert "<spoken>" not in note
    assert "delegation from a live spoken conversation" in note


def test_hud_voice_turn_gets_both_notes(voice_config):
    voice_config["spoken_reply"] = True
    tools = {"read_window_below"}
    note = surface_note({"surface": "hud", "voice_turn": True}, tools)
    assert note.endswith(SPOKEN_REPLY_NOTE) and note != SPOKEN_REPLY_NOTE
    assert "<spoken>" not in surface_note({"surface": "hud"}, tools)


def test_barge_in_note_comes_first(voice_config):
    from speech.synthesis.streaming import SPEECH_INTERRUPTED_NOTE
    voice_config["spoken_reply"] = True
    note = surface_note({"voice_turn": True, "interrupted": True})
    assert note.startswith(SPEECH_INTERRUPTED_NOTE) and note.endswith(SPOKEN_REPLY_NOTE)


def test_tui_gateway_voice_turn_reaches_the_note(voice_config):
    from tui_gateway import server
    voice_config["spoken_reply"] = True
    session = {"agent": types.SimpleNamespace(valid_tool_names=set()), "client_surface": "",
               "history_lock": threading.Lock()}
    assert server._hud_surface_note(session, True) == SPOKEN_REPLY_NOTE
    assert server._hud_surface_note(session) == ""
