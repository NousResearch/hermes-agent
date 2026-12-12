"""Grok Voice live engine: xAI's realtime speech-to-speech model as the voice of Hermes.

``voice.voice_chat_mode: grok-live`` (or ``auto`` with an xAI credential and no OpenAI key) gives
the microphone and speaker to xAI's Voice Agent API (``wss://api.x.ai/v1/realtime``). The model
answers what it can itself and hands real work to Hermes through the shared ``ask_hermes`` /
``steer_hermes`` / ``cancel_hermes`` tools (``speech.voice.live_policy``).

Division of labour:

* this module resolves the profile's xAI credential, mints a short-lived client secret
  (``POST /v1/realtime/client_secrets``) and builds the ``session.update`` the renderer sends
  verbatim after the handshake, so the key and the persona stay on this host;
* the renderer (``apps/desktop/src/lib/grok-live.ts``) holds the WebSocket, streams PCM16 both
  ways, turns tool calls into Hermes turns and speaks Hermes' streamed reply with
  ``force_message`` (exact text, no extra model pass).

Salvaged from the xAI realtime work in #163685 (Jaaneek) and #111940 (pswong661-eng).
"""

from __future__ import annotations

import json
import logging
import urllib.error
import urllib.request
from typing import Any, Optional

from hermes_cli.auth_constants import DEFAULT_XAI_API_BASE_URL
from hermes_cli.urllib_security import open_credentialed_url
from agent.voice_turn_route import voice_instructions
from speech.voice.live_policy import (
    LIVE_PERSONA, MissingLiveCredential, history_brief, openai_function_tools, tool_guidance, voice_section)

logger = logging.getLogger(__name__)

DEFAULT_GROK_LIVE_MODEL = "grok-voice-latest"
DEFAULT_GROK_LIVE_VOICE = "ara"
GROK_LIVE_VOICES = ("eve", "ara", "rex", "sal", "leo")
INPUT_SAMPLE_RATE = 16_000
OUTPUT_SAMPLE_RATE = 24_000
# The client secret only has to outlive the handshake; a prewarmed one waits a few minutes at most.
CLIENT_SECRET_SECONDS = 300
HTTP_TIMEOUT = 15
# xAI's server VAD ends a turn after 200 ms of silence by default, which answered into the comma
# pauses of a spoken request (0.53-0.68 s measured on the rig: "on GitHub, find ..." got "I'll head
# to the."). 700 ms clears them and adds 0.5 s to the reply, still under chained Voice Chat's hold.
END_OF_TURN_SILENCE_MS = 700

NO_CREDENTIAL_REASON = "no xAI credential (set XAI_API_KEY, `hermes auth add xai`, or voice.grok_live.api_key)"

_RESULT_DELIVERY = (
    "The task's result is spoken to the user automatically, word for word, as soon as it arrives; do "
    "not repeat or summarize it unless the user asks you to."
)


def _section(voice: dict[str, Any]) -> dict[str, Any]:
    section = voice.get("grok_live")
    return section if isinstance(section, dict) else {}


def _credentials(section: dict[str, Any]) -> tuple[str, str]:
    """``(bearer, base_url)``: ``voice.grok_live.api_key`` first, else the profile's xAI
    credential (API key preferred: realtime is API-metered, then the managed OAuth pool)."""
    from hermes_cli.auth_xai import resolve_xai_http_credentials  # lazy: pulls the auth store

    inline = str(section.get("api_key") or "").strip()
    if inline:
        return inline, DEFAULT_XAI_API_BASE_URL
    creds = resolve_xai_http_credentials(prefer_api_key=True)
    return str(creds.get("api_key") or "").strip(), str(creds.get("base_url") or DEFAULT_XAI_API_BASE_URL)


def grok_live_status(voice: dict[str, Any]) -> dict[str, Any]:
    """Non-secret readiness of the Grok Voice engine for this profile. Never returns the key."""
    section = _section(voice)
    bearer, _base = _credentials(section)
    return {
        "available": bool(bearer),
        "reason": None if bearer else NO_CREDENTIAL_REASON,
        "model": str(section.get("model") or DEFAULT_GROK_LIVE_MODEL),
        "voice": str(section.get("voice") or DEFAULT_GROK_LIVE_VOICE),
    }


def grok_instructions(section: dict[str, Any], history: Optional[list[Any]] = None) -> str:
    parts = [LIVE_PERSONA, tool_guidance(_RESULT_DELIVERY)]
    # voice.instructions covers every voice conversation; voice.grok_live.instructions this engine only.
    for extra in (voice_instructions(voice_section()), str(section.get("instructions") or "").strip()):
        if extra:
            parts.append(extra)
    prior = history_brief(history)
    if prior:
        parts.append(prior)
    return "\n\n".join(parts)


def build_session_update(section: dict[str, Any], history: Optional[list[Any]] = None) -> dict[str, Any]:
    """The ``session.update`` the renderer sends right after the socket opens."""
    return {
        "type": "session.update",
        "session": {
            "voice": str(section.get("voice") or DEFAULT_GROK_LIVE_VOICE),
            "instructions": grok_instructions(section, history),
            "turn_detection": {"type": "server_vad", "silence_duration_ms": END_OF_TURN_SILENCE_MS},
            "audio": {
                "input": {
                    "format": {"type": "audio/pcm", "rate": INPUT_SAMPLE_RATE},
                    "transcription": {"model": "grok-transcribe"},
                },
                "output": {"format": {"type": "audio/pcm", "rate": OUTPUT_SAMPLE_RATE}},
            },
            "tools": openai_function_tools(),
        },
    }


def _realtime_ws_url(base_url: str, model: str) -> str:
    root = base_url.rstrip("/")
    root = "wss://" + root.removeprefix("https://") if root.startswith("https://") else root
    return f"{root}/realtime?model={model}"


def create_grok_session(voice: dict[str, Any], history: Optional[list[Any]] = None) -> dict[str, Any]:
    """Mint a client secret and return ``{token, expires_at, url, model, voice, session_update}``.

    Raises ``MissingLiveCredential`` without a credential and ``RuntimeError`` when xAI refuses the mint.
    """
    section = _section(voice)
    bearer, base_url = _credentials(section)
    if not bearer:
        raise MissingLiveCredential(f"Grok Voice needs an xAI credential: {NO_CREDENTIAL_REASON}")
    model = str(section.get("model") or DEFAULT_GROK_LIVE_MODEL)
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/realtime/client_secrets",
        data=json.dumps({"expires_after": {"seconds": CLIENT_SECRET_SECONDS}}).encode("utf-8"),
        method="POST",
        headers={"Authorization": f"Bearer {bearer}", "Content-Type": "application/json"},
    )
    try:
        with open_credentialed_url(req, timeout=HTTP_TIMEOUT) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", "replace")[:400]
        logger.warning("Grok Voice client secret mint failed: %s %s", exc.code, detail)
        raise RuntimeError(f"xAI rejected the realtime token request ({exc.code}): {detail}") from exc
    secret = payload.get("client_secret") if isinstance(payload.get("client_secret"), dict) else {}
    token = str(payload.get("value") or secret.get("value") or "").strip()
    if not token:
        raise RuntimeError("xAI returned no realtime client secret")
    return {
        "token": token,
        "expires_at": payload.get("expires_at") or secret.get("expires_at"),
        "url": _realtime_ws_url(base_url, model),
        "model": model,
        "voice": str(section.get("voice") or DEFAULT_GROK_LIVE_VOICE),
        "session_update": build_session_update(section, history),
    }
