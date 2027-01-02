"""Qwen-Audio-Realtime live engine: Alibaba Bailian's full-duplex speech-to-speech model.

``voice.voice_chat_mode: qwen-live`` gives the microphone and speaker to Bailian's
Qwen-Audio-Realtime model (WebSocket ``wss://{WorkspaceId}.{region}.maas.aliyuncs.com``).
The model answers what it can itself and hands real work to Hermes through the shared
``ask_hermes`` / ``steer_hermes`` / ``cancel_hermes`` tools (``speech.voice.live_policy``).

Division of labour:

* this module resolves the profile's DashScope credential (the long-lived key stays on this
  host), mints a short-lived ephemeral token (``POST /api/v1/tokens``, the official pattern
  for untrusted clients) and returns the WS URL with that token embedded as an ``api_key``
  query parameter — Bailian's handshake reads ``Authorization: Bearer``, which a browser
  WebSocket cannot set, but it also accepts the token via ``api_key`` (verified against
  the live endpoint); auth happens once at connect, so the token only has to outlive the
  handshake;
* the renderer (``apps/desktop/src/lib/realtime-socket-live.ts`` + the ``qwen-live`` vendor
  row) holds the WebSocket, streams PCM16 both ways (16 kHz in / 24 kHz out), turns tool
  calls into Hermes turns and speaks Hermes' reply with a user-message + ``response.create``
  verbatim-read item (Qwen refuses Grok's ``force_message``: it requires a user message
  before ``response.create`` — verified live).

Credentials (config ``voice.qwen_live`` section first, then environment):

* ``api_key`` / ``DASHSCOPE_API_KEY`` — the long-lived Bailian API key;
* ``workspace_id`` / ``DASHSCOPE_WORKSPACE_ID`` — the business-space id the maas domain is
  built from (console: 业务空间管理);
* ``region`` / ``DASHSCOPE_REGION`` — defaults to ``cn-beijing`` (where the free quota lives).
"""

from __future__ import annotations

import http.client
import json
import logging
import os
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Optional

from hermes_cli.urllib_security import open_credentialed_url
from speech.voice import live_auth
from speech.voice.live_policy import MissingLiveCredential, openai_function_tools, realtime_instructions

logger = logging.getLogger(__name__)

DEFAULT_QWEN_LIVE_MODEL = "qwen-audio-3.1-realtime-flash"
DEFAULT_QWEN_LIVE_VOICE = "longanqian_v3.1"
DEFAULT_REGION = "cn-beijing"
# Auth happens once at the WS handshake; the connection outlives the token, so a few minutes
# is plenty. Bailian's TTL range is 1-1800 seconds.
DEFAULT_TOKEN_TTL_SECONDS = 300
# Bailian recommends smart_turn_v2 for natural turn-taking (handles interruptions, pauses and
# speed changes); server_vad stays available through the config section.
DEFAULT_TURN_DETECTION: dict[str, Any] = {"type": "smart_turn_v2"}
INPUT_SAMPLE_RATE = 16_000
OUTPUT_SAMPLE_RATE = 24_000
HTTP_TIMEOUT = 15

NO_CREDENTIAL_REASON = (
    "Add a Bailian (DashScope) API key: voice.qwen_live.api_key or DASHSCOPE_API_KEY, "
    "plus the business-space id: voice.qwen_live.workspace_id or DASHSCOPE_WORKSPACE_ID"
)

# Same verbatim-delivery contract as Grok: Hermes' answer is spoken word for word as soon as it
# arrives, so the voice model must not repeat or summarize it.
_RESULT_DELIVERY = (
    "The task's result is spoken to the user automatically, word for word, as soon as it arrives; do "
    "not repeat or summarize it unless the user asks you to."
)


def _section(voice: dict[str, Any]) -> dict[str, Any]:
    section = voice.get("qwen_live")
    return section if isinstance(section, dict) else {}


def _resolve(voice: dict[str, Any]) -> tuple[str, str, str]:
    """``(api_key, workspace_id, region)`` from the config section, then the environment."""
    section = _section(voice)
    api_key = str(section.get("api_key") or os.environ.get("DASHSCOPE_API_KEY") or "").strip()
    workspace = str(section.get("workspace_id") or os.environ.get("DASHSCOPE_WORKSPACE_ID") or "").strip()
    region = str(section.get("region") or os.environ.get("DASHSCOPE_REGION") or DEFAULT_REGION).strip()
    return api_key, workspace, region or DEFAULT_REGION


def qwen_live_status(voice: dict[str, Any]) -> dict[str, Any]:
    """Non-secret readiness of the Qwen-Audio-Realtime engine for this profile. Never returns the key."""
    api_key, workspace, region = _resolve(voice)
    section = _section(voice)
    missing = []
    if not api_key:
        missing.append("API key")
    if not workspace:
        missing.append("workspace id")
    return {
        "available": not missing,
        "reason": None if not missing else f"Qwen-Audio-Realtime needs the {', '.join(missing)}",
        "model": str(section.get("model") or DEFAULT_QWEN_LIVE_MODEL),
        "voice": str(section.get("voice") or DEFAULT_QWEN_LIVE_VOICE),
        "region": region,
    }


def build_session_update(section: dict[str, Any], history: Optional[list[Any]] = None) -> dict[str, Any]:
    """The ``session.update`` the renderer sends right after the socket opens.

    Qwen-Audio-Realtime speaks the flat OpenAI-Realtime shape (``modalities`` / ``voice`` /
    ``input_audio_format`` / ``turn_detection`` / ``input_audio_transcription``), not the nested
    ``audio.input.format`` Grok uses. The full payload — instructions, delegation tools and
    ``smart_turn_v2`` included — was verified accepted by the live endpoint.
    """
    turn_detection = section.get("turn_detection") or DEFAULT_TURN_DETECTION
    transcription = section.get("input_audio_transcription") or {
        "model": "fun-asr",
        "language": "zh",
    }
    return {
        "type": "session.update",
        "session": {
            "modalities": ["text", "audio"],
            "voice": str(section.get("voice") or DEFAULT_QWEN_LIVE_VOICE),
            "instructions": realtime_instructions(section, _RESULT_DELIVERY, history),
            "input_audio_format": "pcm",
            "input_audio_transcription": transcription,
            "turn_detection": turn_detection,
            "tools": openai_function_tools(),
        },
    }


def _token_endpoint(region: str) -> str:
    """The ephemeral-token endpoint for the region (Beijing default; everything else is intl)."""
    return "https://dashscope.aliyuncs.com" if region.startswith("cn-") else "https://dashscope-intl.aliyuncs.com"


def _mint_token(api_key: str, region: str, ttl_s: int, key_source: str) -> tuple[str, Any]:
    """``POST /api/v1/tokens``; returns ``(st-token, expires_at)``.

    Raises ``live_auth.KeyRejected`` (the vendor's reason and the one place to replace the key)
    when Bailian refuses the key, else ``RuntimeError``.
    """
    url = f"{_token_endpoint(region)}/api/v1/tokens?expire_in_seconds={ttl_s}"
    req = urllib.request.Request(url, method="POST", headers={"Authorization": f"Bearer {api_key}"})
    try:
        with open_credentialed_url(req, timeout=HTTP_TIMEOUT) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", "replace")[:400]
        reason = live_auth.vendor_reason(detail)
        if live_auth.rejects_key(exc.code, detail):
            raise live_auth.KeyRejected("Qwen-Audio-Realtime", "DashScope", exc.code, reason,
                                        key_source) from exc
        raise RuntimeError(f"Qwen-Audio-Realtime token mint refused ({exc.code}): {reason}") from exc
    except (urllib.error.URLError, OSError, http.client.HTTPException) as exc:
        raise RuntimeError(f"Qwen-Audio-Realtime token mint failed: {exc}") from exc
    token = str(data.get("token") or "").strip()
    if not token:
        raise RuntimeError(
            f"Bailian returned no ephemeral token: {json.dumps(data, ensure_ascii=False)[:200]}")
    return token, data.get("expires_at")


def create_qwen_session(req: Any, voice: dict[str, Any]) -> dict[str, Any]:
    """Mint the ephemeral token and return the renderer's connection grant.

    Raises ``MissingLiveCredential`` without a credential, ``live_auth.KeyRejected`` when Bailian
    refuses the key, else ``RuntimeError``.
    """
    api_key, workspace, region = _resolve(voice)
    if not api_key or not workspace:
        raise MissingLiveCredential(NO_CREDENTIAL_REASON)
    section = _section(voice)
    key_source = "voice.qwen_live.api_key" if section.get("api_key") else "DASHSCOPE_API_KEY"
    model = str(getattr(req, "model", "") or section.get("model") or DEFAULT_QWEN_LIVE_MODEL)
    ttl = int(section.get("token_ttl_seconds") or DEFAULT_TOKEN_TTL_SECONDS)
    token, expires_at = _mint_token(api_key, region, ttl, key_source)
    url = (f"wss://{workspace}.{region}.maas.aliyuncs.com"
           f"/api-ws/v1/realtime?model={urllib.parse.quote(model)}"
           f"&api_key={urllib.parse.quote(token)}")
    return {
        "token": token,
        "expires_at": expires_at,
        "url": url,
        "model": model,
        "voice": str(section.get("voice") or DEFAULT_QWEN_LIVE_VOICE),
        "session_update": build_session_update(section, getattr(req, "history", None)),
    }
