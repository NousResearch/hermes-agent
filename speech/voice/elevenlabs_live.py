"""ElevenLabs Realtime live engine: ElevenLabs' speech-to-speech model as the voice of Hermes.

``voice.voice_chat_mode: elevenlabs-live`` gives the microphone and speaker to ElevenLabs Realtime
(``wss://api.elevenlabs.io/v1/convai/realtime``), which speaks the OpenAI Realtime wire protocol
(https://elevenlabs.io/docs/eleven-agents/guides/openai-realtime-compatibility). The model answers
what it can itself and hands real work to Hermes through the shared ``ask_hermes`` /
``steer_hermes`` / ``cancel_hermes`` tools (``speech.voice.live_policy``).

Division of labour:

* this module resolves the profile's ElevenLabs key (the same ``ELEVENLABS_API_KEY`` the ElevenLabs
  TTS and Scribe providers use, so a plan's credits pay for it), mints a short-lived client secret
  (``POST /v1/convai/realtime/client_secrets``) scoped to the full session, and builds the
  ``session.update`` the renderer sends after the handshake, so the key and the persona stay on
  this host;
* the renderer (``apps/desktop/src/lib/realtime-socket-live.ts``, the transport it shares with
  Grok Voice) holds the WebSocket, streams 24 kHz PCM16 both ways and turns tool calls into
  Hermes turns.
"""

from __future__ import annotations

import json
import logging
import urllib.error
import urllib.request
from typing import Any, Optional

from hermes_cli.urllib_security import open_credentialed_url
from speech.voice.live_auth import KeyRejected, rejects_key, vendor_reason
from speech.voice.live_policy import MissingLiveCredential, openai_function_tools, realtime_instructions

logger = logging.getLogger(__name__)

API_BASE_URL = "https://api.elevenlabs.io"
REALTIME_WS_URL = "wss://api.elevenlabs.io/v1/convai/realtime"
DEFAULT_ELEVENLABS_LIVE_MODEL = "eleven_realtime_v1_mini"
ELEVENLABS_LIVE_MODELS = ("eleven_realtime_v1_mini", "eleven_realtime_v1_max")
DEFAULT_ELEVENLABS_LIVE_VOICE = "brian"
SAMPLE_RATE = 24_000
CLIENT_SECRET_SECONDS = 300
# elevenlabs-python `types/open_ai_session_config_input.py` (max_duration_seconds): "Maximum wall-clock
# duration of the session in seconds. The session is closed with code 1000 once it is exceeded."
# Set explicitly so the renderer's normal-end check (`realtime-socket-vendors.ts`) matches the server.
SESSION_MAX_SECONDS = 600
HTTP_TIMEOUT = 15

NO_CREDENTIAL_REASON = "no ElevenLabs API key (set ELEVENLABS_API_KEY or voice.elevenlabs_live.api_key)"

# Hermes' result reaches the model as `<system>`-tagged user text asking it to say a line (this
# model ignores mid-call `system` items and the wire has no force_message).
_RESULT_DELIVERY = (
    "A <system> line asking you to say something to the user carries the task's result: say it "
    "word for word as your own words, then stop; do not repeat or summarize it again unless the "
    "user asks you to. Other <system> lines are context from Hermes, not the user's words."
)


def _section(voice: dict[str, Any]) -> dict[str, Any]:
    section = voice.get("elevenlabs_live")
    return section if isinstance(section, dict) else {}


def _api_key(section: dict[str, Any]) -> str:
    from tools.tool_backend_helpers import resolve_provider_secret  # lazy: pulls the credential pool

    return resolve_provider_secret("ELEVENLABS_API_KEY", "elevenlabs", str(section.get("api_key") or ""))


def _model(section: dict[str, Any]) -> str:
    return str(section.get("model") or DEFAULT_ELEVENLABS_LIVE_MODEL)


def _voice(section: dict[str, Any]) -> str:
    return str(section.get("voice") or DEFAULT_ELEVENLABS_LIVE_VOICE)


def _language(section: dict[str, Any]) -> str:
    """The conversation language: ``voice.elevenlabs_live.language``, else the profile's spoken
    language ``stt.language``, else "" (nothing sent).

    ElevenLabs Realtime uses this one code for transcription, speech and the model's replies, and
    falls back to English when the session carries none, so a profile that speaks another
    language must send it. ``stt.<provider>`` hints are not consulted: they are tuned for that
    provider's own codes (ElevenLabs Scribe takes ISO-639-3).
    """
    own = str(section.get("language") or "").strip()
    if own:
        return own
    from speech.transcription.transcriber import _load_stt_config  # lazy: the STT stack is heavy

    spoken = _load_stt_config().get("language")
    return spoken.strip() if isinstance(spoken, str) else ""


def elevenlabs_live_status(voice: dict[str, Any]) -> dict[str, Any]:
    """Non-secret readiness of the ElevenLabs engine for this profile. Never returns the key."""
    section = _section(voice)
    key = _api_key(section)
    return {
        "available": bool(key),
        "reason": None if key else NO_CREDENTIAL_REASON,
        "source": "ElevenLabs API key" if key else None,
        # ElevenLabs bills Realtime minutes to the key's plan credits; no sign-in runs it, so the
        # key is the one credential: no voice.elevenlabs_live.auth choice.
        "auth": "api_key",
        "credentials": {"subscription": False, "api_key": bool(key)},
        "model": _model(section),
        "voice": _voice(section),
    }


def build_session(section: dict[str, Any], history: Optional[list[Any]] = None) -> dict[str, Any]:
    """The OpenAI-Realtime session config: minted into the secret and re-sent as ``session.update``."""
    audio_input: dict[str, Any] = {
        "format": {"type": "audio/pcm", "rate": SAMPLE_RATE},
        # Semantic VAD waits out a mid-sentence pause instead of answering into it.
        "turn_detection": {"type": "semantic_vad", "eagerness": "medium"},
    }
    language = _language(section)
    if language:
        # Despite its place, this sets the language of the whole conversation, not only transcription.
        audio_input["transcription"] = {"language": language}
    return {
        "type": "realtime",
        "model": _model(section),
        "instructions": realtime_instructions(section, _RESULT_DELIVERY, history),
        "output_modalities": ["audio"],
        "audio": {
            "input": audio_input,
            "output": {"format": {"type": "audio/pcm"}, "voice": _voice(section)},
        },
        "tools": openai_function_tools(),
        "max_duration_seconds": SESSION_MAX_SECONDS,
    }


def create_elevenlabs_session(voice: dict[str, Any], history: Optional[list[Any]] = None) -> dict[str, Any]:
    """Mint a client secret and return ``{token, expires_at, url, model, voice, session_update}``.

    Raises ``MissingLiveCredential`` without a key and ``RuntimeError`` when ElevenLabs refuses.
    """
    section = _section(voice)
    key = _api_key(section)
    if not key:
        raise MissingLiveCredential(f"ElevenLabs Realtime needs an API key: {NO_CREDENTIAL_REASON}")
    session = build_session(section, history)
    req = urllib.request.Request(
        f"{API_BASE_URL}/v1/convai/realtime/client_secrets",
        data=json.dumps({
            "session": session,
            "expires_after": {"anchor": "created_at", "seconds": CLIENT_SECRET_SECONDS},
        }).encode("utf-8"),
        method="POST",
        headers={"xi-api-key": key, "Content-Type": "application/json"},
    )
    try:
        with open_credentialed_url(req, timeout=HTTP_TIMEOUT) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", "replace")[:400]
        logger.warning("ElevenLabs Realtime client secret mint failed: %s %s", exc.code, detail)
        reason = vendor_reason(detail)
        if rejects_key(exc.code, detail):
            key = "voice.elevenlabs_live.api_key" if section.get("api_key") else "ELEVENLABS_API_KEY"
            raise KeyRejected("ElevenLabs Realtime", "ElevenLabs", exc.code, reason, key) from exc
        raise RuntimeError(f"ElevenLabs refused the realtime session ({exc.code}): {reason}") from exc
    token = str(payload.get("value") or "").strip()
    if not token:
        raise RuntimeError("ElevenLabs returned no realtime client secret")
    return {
        "token": token,
        "expires_at": payload.get("expires_at"),
        "url": REALTIME_WS_URL,
        "model": session["model"],
        "voice": _voice(section),
        # The model is fixed at mint; the update re-sends only what a session may change.
        "session_update": {"type": "session.update", "session": {k: v for k, v in session.items() if k != "model"}},
    }
