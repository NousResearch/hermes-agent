"""The Nous-managed TTS selection is the route synthesis takes, whatever ``provider`` still says.

Regression: ``tts: {provider: elevenlabs, use_gateway: true}`` (the legacy managed-row shape) read
as "Nous Subscription" in status and as the ``nous`` selection in the OpenAI audio resolver, but
``_get_provider`` returned ``elevenlabs``: synthesis called a dead ElevenLabs key (or a missing SDK
made ``check_tts_requirements`` False) and a Desktop voice call never spoke.
"""

import os
from pathlib import Path

import pytest

from tools import tts_tool


def _write_config(text: str) -> None:
    Path(os.environ["HERMES_HOME"], "config.yaml").write_text(text, encoding="utf-8")


@pytest.fixture
def managed_route(monkeypatch):
    """The Nous Tool Gateway answer for an entitled account (the network/entitlement seam)."""
    from speech.synthesis import openai_compatible

    route = ("nous-user-token", "https://openai-audio-gateway.example/v1", True)
    monkeypatch.setattr(openai_compatible, "_managed_openai_audio_route", lambda: route)
    return route


def test_legacy_use_gateway_selection_synthesizes_through_the_managed_route(monkeypatch, managed_route):
    for key in ("ELEVENLABS_API_KEY", "OPENAI_API_KEY", "VOICE_TOOLS_OPENAI_KEY"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("ELEVENLABS_API_KEY", "dead-elevenlabs-key")
    _write_config("tts:\n  provider: elevenlabs\n  use_gateway: true\n")
    from speech.synthesis.openai_compatible import _resolve_openai_audio_client_config

    assert tts_tool._get_provider(tts_tool._load_tts_config()) == "openai"
    assert _resolve_openai_audio_client_config() == managed_route
    assert tts_tool.check_tts_requirements() is True


def test_voice_config_relays_the_managed_gateway_through_the_host(monkeypatch, managed_route):
    """The managed gateway answers no CORS preflight and its bearer rotates: the renderer must not call it."""
    from speech.voice.client_config import resolve_client_voice_config

    _write_config("tts:\n  provider: nous\n")
    tts = resolve_client_voice_config()["tts"]
    assert (tts["mode"], tts["available"]) == ("relay", True)
    assert "api_key" not in tts


def test_voice_config_reports_whether_the_agent_can_speak(monkeypatch):
    import importlib

    for key in ("ELEVENLABS_API_KEY", "OPENAI_API_KEY", "VOICE_TOOLS_OPENAI_KEY"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr(importlib.import_module("pm.install"), "lazy_installs_allowed", lambda: False)
    monkeypatch.setattr(importlib.import_module("pm.extras"), "available", lambda extra: False)
    from speech.voice.client_config import resolve_client_voice_config

    _write_config("tts:\n  provider: elevenlabs\n")
    assert resolve_client_voice_config()["tts"]["available"] is False

    monkeypatch.setenv("ELEVENLABS_API_KEY", "renderer-only")
    assert resolve_client_voice_config(client_direct=False)["tts"]["available"] is False
    direct = resolve_client_voice_config()["tts"]
    assert (direct["mode"], direct["available"]) == ("direct", True)

    monkeypatch.setenv("VOICE_TOOLS_OPENAI_KEY", "direct-openai-audio-key")
    _write_config("tts:\n  provider: openai\n")
    assert resolve_client_voice_config()["tts"]["available"] is True
