"""Behaviour contract for the three-way voice chat mode and the per-engine live status.

The top-level ``available``/``reason``/``model``/``voice`` of ``resolve_voice_live_status`` stay
the GPT-Live verdict whatever the mode (an older Desktop enables its GPT-Live radio from them);
newer clients read the ``engines`` block.
"""

import json

import pytest

from speech.voice import live

OPENAI_SECRET = "sk-test-openai-secret-0123456789"
GEMINI_SECRET = "AIza-test-gemini-secret-0123456789"


@pytest.fixture
def live_status(monkeypatch):
    """``configure(voice, openai_key="", gemini_key="")`` patches the voice section and both keys,
    then returns ``resolve_voice_live_status()``."""

    def configure(voice, *, openai_key="", gemini_key=""):
        monkeypatch.setattr(live, "_voice_section", lambda: voice)
        monkeypatch.setattr(live, "_resolve_credentials", lambda _live: (openai_key, live.DEFAULT_LIVE_BASE_URL))
        monkeypatch.setattr("speech.voice.gemini_live.resolve_gemini_live_api_key", lambda: gemini_key)
        return live.resolve_voice_live_status()

    return configure


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("gemini-live", "gemini-live"),
        ("Gemini_Live", "gemini-live"),
        ("geminilive", "gemini-live"),
        ("gemini", "gemini-live"),
        (" GEMINI-LIVE ", "gemini-live"),
        ("gpt-live", "gpt-live"),
        ("GPT_Live", "gpt-live"),
        ("gptlive", "gpt-live"),
        ("live", "gpt-live"),
        ("chained", "chained"),
        ("", "chained"),
        (None, "chained"),
        ("bogus", "chained"),
    ],
)
def test_voice_chat_mode_normalizes_aliases(raw, expected):
    assert live.voice_chat_mode({"voice_chat_mode": raw}) == expected


def test_voice_chat_mode_defaults_to_chained_when_unset():
    assert live.voice_chat_mode({}) == "chained"


def test_gemini_only_profile_in_gemini_mode_keeps_legacy_top_level_gpt_verdict(live_status):
    status = live_status({"voice_chat_mode": "gemini-live"}, gemini_key=GEMINI_SECRET)

    assert status["mode"] == "gemini-live"
    assert status["available"] is False
    assert "no OpenAI API key" in status["reason"]
    assert status["model"] == live.DEFAULT_LIVE_MODEL
    assert status["voice"] == live.DEFAULT_LIVE_VOICE
    assert status["engines"]["gemini-live"]["available"] is True
    assert status["engines"]["gemini-live"]["reason"] is None
    assert status["engines"]["gpt-live"]["available"] is False


@pytest.mark.parametrize("mode", ["chained", "gpt-live"])
@pytest.mark.parametrize("keys", [{}, {"openai_key": OPENAI_SECRET}, {"gemini_key": GEMINI_SECRET}])
def test_top_level_fields_equal_gpt_live_status_outside_gemini_mode(live_status, mode, keys):
    voice = {"voice_chat_mode": mode, "gpt_live": {"model": "gpt-live-x", "voice": "cedar"}}
    status = live_status(voice, **keys)
    legacy = live._gpt_live_engine_status(voice)

    for field in ("available", "reason", "model", "voice"):
        assert status[field] == legacy[field]
    assert status["mode"] == mode
    assert status["engines"]["gpt-live"] == legacy


def test_engines_report_each_vendor_independently(live_status):
    status = live_status(
        {"voice_chat_mode": "chained", "gemini_live": {"voice": "Puck", "model": "gemini-4-live"}},
        openai_key=OPENAI_SECRET,
    )

    assert status["available"] is True
    assert status["engines"]["gpt-live"]["available"] is True
    gemini = status["engines"]["gemini-live"]
    assert gemini["available"] is False
    assert "no Gemini API key" in gemini["reason"]
    assert (gemini["model"], gemini["voice"], gemini["thinking_level"]) == ("gemini-4-live", "Puck", "auto")
    assert set(gemini) == {"available", "reason", "model", "voice", "thinking_level"}


def test_thinking_level_unsupported_by_model_marks_gemini_engine_unavailable(live_status):
    status = live_status(
        {"voice_chat_mode": "gemini-live",
         "gemini_live": {"model": "gemini-3.8-live", "thinking_level": "high"}},
        gemini_key=GEMINI_SECRET,
    )

    gemini = status["engines"]["gemini-live"]
    assert gemini["available"] is False
    assert "thinking_level" in gemini["reason"]
    assert gemini["model"] == "gemini-3.8-live"
    assert gemini["thinking_level"] == "high"


def test_thinking_level_supported_by_default_model_is_available(live_status):
    status = live_status(
        {"gemini_live": {"thinking_level": "HIGH"}},
        gemini_key=GEMINI_SECRET,
    )

    assert status["engines"]["gemini-live"]["available"] is True
    assert status["engines"]["gemini-live"]["thinking_level"] == "high"


@pytest.mark.parametrize("mode", ["chained", "gpt-live", "gemini-live"])
def test_status_never_contains_a_secret(live_status, mode):
    voice = {"voice_chat_mode": mode, "gemini_live": {"model": "gemini-3.8-live", "thinking_level": "high"}}
    for keys in ({"openai_key": OPENAI_SECRET, "gemini_key": GEMINI_SECRET}, {}):
        dumped = json.dumps(live_status(voice, **keys))
        assert OPENAI_SECRET not in dumped
        assert GEMINI_SECRET not in dumped
