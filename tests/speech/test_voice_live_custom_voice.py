"""GPT-Live session voice: named voices are strings, custom voices are ``{"id": ...}`` objects.

OpenAI refuses a custom voice id sent as a bare string with 403 "Voice session access denied";
the same id sent as ``{"id": "voice_..."}`` opens the session.
"""

import pytest

from speech.voice import live as voice_live


@pytest.fixture
def live_section(monkeypatch):
    section: dict = {}
    monkeypatch.setattr(voice_live, "_live_section", lambda voice=None: section)
    return section


def _voice(config):
    return config["audio"]["output"]["voice"]


@pytest.mark.parametrize("raw", ["voice_6b01382b0c808191a887e9cefd5f488d", "  voice_abc123 \n"])
def test_a_custom_voice_id_is_sent_as_an_object_and_a_named_voice_as_a_string(live_section, raw):
    live_section["voice"] = raw
    assert _voice(voice_live.build_session_config()) == {"id": raw.strip()}
    # Status reports exactly the voice the request sends.
    assert voice_live.gpt_live_status({})["voice"] == raw.strip()

    live_section["voice"] = "marin"
    assert _voice(voice_live.build_session_config()) == "marin"
    live_section.pop("voice")
    assert _voice(voice_live.build_session_config()) == voice_live.DEFAULT_LIVE_VOICE
