"""GPT-Live session voice: named voices are strings, custom voices are ``{"id": ...}`` objects.

OpenAI refuses a custom voice id sent as a bare string with 403 "Voice session access denied";
the same id sent as ``{"id": "voice_..."}`` opens the session.
"""

import json

import pytest

from speech.voice import live as voice_live
from speech.voice.live_auth import KIND_API_KEY, LiveCredential


@pytest.fixture
def live_section(monkeypatch):
    section: dict = {}
    monkeypatch.setattr(voice_live, "_live_section", lambda voice=None: section)
    return section


class _Sent(Exception):
    """Stops a session call at the network seam, carrying the JSON body it would POST."""


def _sent_session(monkeypatch, call):
    def capture(req, timeout=None):
        raise _Sent(json.loads(req.data)["session"])

    monkeypatch.setattr(voice_live, "open_credentialed_url", capture)
    cred = LiveCredential(bearer="probe", base_url="https://api.openai.invalid/v1", kind=KIND_API_KEY, source="probe")
    with pytest.raises(_Sent) as sent:
        call(cred, "v=0 offer", None, 5)
    return sent.value.args[0]


def _voice(config):
    return config["audio"]["output"]["voice"]


@pytest.mark.parametrize("raw", ["voice_6b01382b0c808191a887e9cefd5f488d", "  voice_abc123 \n"])
def test_a_custom_voice_id_is_sent_as_an_object_and_a_named_voice_as_a_string(live_section, monkeypatch, raw):
    live_section["voice"] = raw
    assert _voice(voice_live.build_session_config()) == {"id": raw.strip()}
    # The JSON body POSTed to /live/sessions carries the object form.
    assert _voice(_sent_session(monkeypatch, voice_live._api_session)) == {"id": raw.strip()}
    # The ChatGPT sign-in's catalog has no custom voices: its call drops audio (vendor default).
    assert "audio" not in _sent_session(monkeypatch, voice_live._chatgpt_call)
    # Status reports exactly the voice the request sends.
    assert voice_live.gpt_live_status({})["voice"] == raw.strip()

    live_section["voice"] = "marin"
    assert _voice(voice_live.build_session_config()) == "marin"
    live_section["voice"] = "   \n"
    assert _voice(voice_live.build_session_config()) == voice_live.DEFAULT_LIVE_VOICE
    live_section.pop("voice")
    assert _voice(voice_live.build_session_config()) == voice_live.DEFAULT_LIVE_VOICE
