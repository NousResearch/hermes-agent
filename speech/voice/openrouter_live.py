"""OpenRouter Realtime live engine: any OpenRouter speech-to-speech model as the voice of Hermes.

``voice.voice_chat_mode: openrouter-live`` gives the microphone and speaker to an OpenRouter
realtime model (``wss://openrouter.ai/api/alpha/realtime?model=<model>``), which speaks the
OpenAI Realtime wire protocol. The model answers what it can itself and hands real work to
Hermes through the shared ``ask_hermes`` / ``steer_hermes`` / ``cancel_hermes`` tools
(``speech.voice.live_policy``).

Division of labour:

* this module resolves the profile's OpenRouter key (``OPENROUTER_API_KEY``, the same key the
  OpenRouter chat provider uses, so its credits pay for the call), builds the ``session.update``
  the renderer sends after the handshake (persona + tools, VAD, audio formats) and returns the
  socket URL with the model query parameter;
* the renderer (``apps/desktop/src/lib/realtime-socket-live.ts``, the transport it shares with
  Grok Voice and ElevenLabs Realtime) holds the WebSocket, streams 24 kHz PCM16 both ways and
  turns tool calls into Hermes turns. OpenRouter's realtime API is in public alpha and has no
  short-lived client secret, so the key itself rides the WebSocket subprotocol
  (``openai-insecure-api-key.<key>``, the OpenAI convention the alpha accepts; browsers cannot set
  upgrade headers). The key therefore reaches the renderer, which on a local setup is the same
  machine; a remote Desktop receives it over the authenticated gateway connection.

The default model, ``fish-audio/realtime-1-mini``, is billed per session hour ($1.20/h, $0.02/min)
and accepts function tools, full-duplex audio and server VAD. It does not transcribe the caller
(OpenRouter refuses a non-null ``audio.input.transcription`` on it), so the user's own words reach
Hermes through the tool call's ``request`` argument and not as a user transcript line. Models that
do transcribe the caller (Grok Voice, ElevenLabs Realtime) get ``transcription: {}`` in the session.
"""

from __future__ import annotations

import logging
import urllib.parse
from typing import Any, Optional

from speech.voice.live_policy import MissingLiveCredential, openai_function_tools, realtime_instructions

logger = logging.getLogger(__name__)

REALTIME_WS_URL = "wss://openrouter.ai/api/alpha/realtime"
DEFAULT_OPENROUTER_LIVE_MODEL = "fish-audio/realtime-1-mini"
#: Models the Desktop offers first; the config field accepts any OpenRouter realtime model id.
OPENROUTER_LIVE_MODELS = (
    "fish-audio/realtime-1-mini",
    "qwen/qwen3.8-omni-flash-realtime",
    "elevenlabs/realtime-v1-mini",
    "x-ai/grok-voice",
)
SAMPLE_RATE = 24_000

NO_CREDENTIAL_REASON = "no OpenRouter API key (set OPENROUTER_API_KEY or voice.openrouter_live.api_key)"

# Hermes' result reaches the model as `<system>`-tagged user text asking it to say a line (the
# OpenAI-Realtime models on OpenRouter take no `force_message`).
_RESULT_DELIVERY = (
    "A <system> line asking you to say something to the user carries the task's result: say it "
    "word for word as your own words, then stop; do not repeat or summarize it again unless the "
    "user asks you to. Other <system> lines are context from Hermes, not the user's words."
)

# Per-model wire quirks of the OpenRouter alpha:
#   * turn_detection — Fish Audio and ElevenLabs accept semantic VAD; the others get server VAD.
#   * transcription  — whether the model accepts `audio.input.transcription: {}` (Fish Audio and
#                      Qwen refuse a non-null value; GPT-Realtime needs a specific model name and
#                      is left off rather than guessing one).
_MODEL_TRAITS: dict[str, dict[str, Any]] = {
    "fish-audio/realtime-1-mini": {
        "transcription": False,
        "turn_detection": {"type": "semantic_vad", "eagerness": "medium"},
    },
    "elevenlabs/realtime-v1-mini": {
        "transcription": True,
        "turn_detection": {"type": "semantic_vad", "eagerness": "medium"},
    },
    "elevenlabs/realtime-v1-max": {
        "transcription": True,
        "turn_detection": {"type": "semantic_vad", "eagerness": "medium"},
    },
    "x-ai/grok-voice": {
        "transcription": True,
        "turn_detection": {"type": "server_vad"},
    },
    "qwen/qwen3.8-omni-flash-realtime": {
        "transcription": False,
        "turn_detection": {"type": "server_vad"},
    },
}
_DEFAULT_TRAITS: dict[str, Any] = {"transcription": False, "turn_detection": {"type": "server_vad"}}


def _section(voice: dict[str, Any]) -> dict[str, Any]:
    section = voice.get("openrouter_live")
    return section if isinstance(section, dict) else {}


def _api_key(section: dict[str, Any]) -> str:
    from tools.tool_backend_helpers import resolve_provider_secret  # lazy: pulls the credential pool

    return resolve_provider_secret("OPENROUTER_API_KEY", "openrouter", str(section.get("api_key") or ""))


def _model(section: dict[str, Any]) -> str:
    return str(section.get("model") or DEFAULT_OPENROUTER_LIVE_MODEL).strip()


def _voice(section: dict[str, Any]) -> str:
    # Empty means the model's own default voice (Fish Audio ignores the field, which is fine).
    return str(section.get("voice") or "").strip()


def _language(section: dict[str, Any]) -> str:
    # Spoken language for Fish Audio's `fish.language` extension; "" / "auto" leaves detection on.
    return str(section.get("language") or "").strip().lower()


def _traits(model: str) -> dict[str, Any]:
    return _MODEL_TRAITS.get(model, _DEFAULT_TRAITS)


def openrouter_live_status(voice: dict[str, Any]) -> dict[str, Any]:
    """Non-secret readiness of the OpenRouter engine for this profile. Never returns the key."""
    section = _section(voice)
    key = _api_key(section)
    return {
        "available": bool(key),
        "reason": None if key else NO_CREDENTIAL_REASON,
        "source": "OpenRouter API key" if key else None,
        # OpenRouter bills the call to the key's credits; no sign-in runs it, so the key is the one
        # credential: no voice.openrouter_live.auth choice.
        "auth": "api_key",
        "credentials": {"subscription": False, "api_key": bool(key)},
        "model": _model(section),
        "voice": _voice(section),
    }


def build_session(section: dict[str, Any], history: Optional[list[Any]] = None) -> dict[str, Any]:
    """The OpenAI-Realtime session config the renderer sends after the WebSocket handshake."""
    model = _model(section)
    traits = _traits(model)
    audio_input: dict[str, Any] = {
        "format": {"type": "audio/pcm", "rate": SAMPLE_RATE},
        "turn_detection": dict(traits["turn_detection"]),
    }
    if traits["transcription"]:
        audio_input["transcription"] = {}
    audio_output: dict[str, Any] = {"format": {"type": "audio/pcm", "rate": SAMPLE_RATE}}
    voice = _voice(section)
    if voice:
        audio_output["voice"] = voice
    session: dict[str, Any] = {
        "type": "realtime",
        "instructions": realtime_instructions(section, _RESULT_DELIVERY, history),
        "output_modalities": ["audio"],
        "audio": {"input": audio_input, "output": audio_output},
        "tools": openai_function_tools(),
    }
    # Fish Audio's own extension (passed through by OpenRouter): the language it speaks in. The
    # default voice is an American English one, so a Polish caller wants a Polish voice ID in
    # `voice` plus `language: pl`; "auto" (the default) detects each sentence's language.
    language = _language(section)
    if model.startswith("fish-audio/") and language not in ("", "auto"):
        session["fish"] = {"language": language}
    return session


def create_openrouter_session(voice: dict[str, Any], history: Optional[list[Any]] = None) -> dict[str, Any]:
    """Return ``{token, url, model, voice, session_update}`` for the renderer to dial OpenRouter.

    ``token`` is the profile's OpenRouter API key: the alpha has no short-lived client secret and
    authenticates the WebSocket upgrade with the key itself. Raises ``MissingLiveCredential``
    without a key. OpenRouter refuses the handshake (no alpha access, no credits) on the socket,
    where the renderer reports it.
    """
    section = _section(voice)
    key = _api_key(section)
    if not key:
        raise MissingLiveCredential(f"OpenRouter Realtime needs an API key: {NO_CREDENTIAL_REASON}")
    model = _model(section)
    session = build_session(section, history)
    url = f"{REALTIME_WS_URL}?model={urllib.parse.quote(model, safe='')}"
    return {
        "token": key,
        "url": url,
        "model": model,
        "voice": _voice(section),
        "session_update": {"type": "session.update", "session": session},
    }
