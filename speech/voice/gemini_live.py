"""Gemini Live voice chat mode: a full-duplex voice frontend that delegates to Hermes.

``voice.voice_chat_mode: gemini-live`` runs the same shape as GPT-Live (``speech.voice.live``)
on Google's Gemini Live API: ONE full-duplex voice model owns the microphone and the speaker and
hands every real request to Hermes through a single ``delegate_to_hermes`` function.

Division of labour:

* this module mints a single-use **ephemeral token** (``POST /v1beta/auth_tokens``) whose
  ``BidiGenerateContentSetup`` (persona, voice, tools, seeded history) is LOCKED server-side;
* the renderer opens ``BidiGenerateContentConstrained?access_token=<token>``, sends only
  ``{"setup": {"model": ...}}`` and waits for ``setupComplete``;
* it turns each ``delegate_to_hermes`` call into a normal ``prompt.submit`` on the active session
  and answers the call with Hermes' reply, which the voice then speaks.

The permanent key stays on the host and is never read from ``config.yaml`` (``GET /api/config``
returns the ``voice`` section, so a key stored there would leave the machine).

Vendor contract: https://ai.google.dev/gemini-api/docs/live and
https://ai.google.dev/gemini-api/docs/ephemeral-tokens.
"""

from __future__ import annotations

import http.client
import json
import logging
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Optional
from urllib.parse import urlparse

from agent.redact import redact_sensitive_text
from hermes_cli.urllib_security import open_credentialed_url
from speech.voice.persona import LIVE_PERSONA
from tools.tool_backend_helpers import resolve_provider_secret_chain

logger = logging.getLogger(__name__)

GEMINI_LIVE_MODE = "gemini-live"
DEFAULT_GEMINI_LIVE_MODEL = "gemini-4-live"
DEFAULT_GEMINI_LIVE_VOICE = "Kore"
GEMINI_LIVE_THINKING_LEVELS = ("auto", "minimal", "low", "medium", "high")
DEFAULT_GEMINI_API_ROOT = "https://generativelanguage.googleapis.com"
DELEGATION_TOOL_NAME = "delegate_to_hermes"
GEMINI_LIVE_KEY_ENV_VARS = ("GEMINI_LIVE_API_KEY", "GEMINI_API_KEY", "GOOGLE_API_KEY")

_CONSTRAINED_WS_PATH = "/ws/google.ai.generativelanguage.v1beta.GenerativeService.BidiGenerateContentConstrained"
_TOKEN_LIFETIMES = (timedelta(minutes=30), timedelta(seconds=120))  # expireTime, newSessionExpireTime
_TIME_FORMAT = "%Y-%m-%dT%H:%M:%SZ"
_MAX_BODY = 1024 * 1024
_MAX_ERROR_CHARS = 300
_HISTORY_MAX_MESSAGES = 24
_HISTORY_MAX_CHARS = 6000
_NO_KEY_REASON = "no Gemini API key (add GEMINI_LIVE_API_KEY, GEMINI_API_KEY or GOOGLE_API_KEY in Tools & Keys)"
_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})

# Appended to the shared live persona: Gemini has one function, so the delegation policy the
# persona states in prose is tied to its name and to the spoken hand-off.
GEMINI_DELEGATION_ADDENDUM = (
    f"When the user asks for facts or for work to be done, call {DELEGATION_TOOL_NAME} with the "
    "request in the user's own words and say briefly that you are checking. When the result "
    "returns, speak it in plain sentences. Never invent a result."
)
_DELEGATION_DESCRIPTION = (
    "Hand a request to the Hermes agent, which has tools, files, web access and memory, and "
    "returns the result to speak."
)


@dataclass(frozen=True)
class GeminiLiveCapabilities:
    thinking_level: bool
    non_blocking_tools: bool
    interaction_status: bool
    context_update: bool


_NO_CAPABILITIES = GeminiLiveCapabilities(False, False, False, False)
# An id the table does not know gets the conservative synchronous-only set, so a custom override
# never receives a field its model rejects.
_MODEL_CAPABILITIES = (
    ("gemini-4-live", GeminiLiveCapabilities(True, True, True, True)),
    ("gemini-3.8-live", GeminiLiveCapabilities(False, True, False, False)),
    ("gemini-3.1-flash-live", _NO_CAPABILITIES),
)


def _bare_model(model: str) -> str:
    return model.removeprefix("models/")


def model_capabilities(model: str) -> GeminiLiveCapabilities:
    return next((c for prefix, c in _MODEL_CAPABILITIES if _bare_model(model).startswith(prefix)), _NO_CAPABILITIES)


@dataclass(frozen=True)
class GeminiLiveSettings:
    model: str
    voice: str
    thinking_level: str
    instructions: str
    api_root: str

    @classmethod
    def from_section(cls, section: dict[str, Any]) -> GeminiLiveSettings:
        level = str(section.get("thinking_level") or "auto").strip().lower()
        return cls(
            model=str(section.get("model") or "").strip() or DEFAULT_GEMINI_LIVE_MODEL,
            voice=str(section.get("voice") or "").strip() or DEFAULT_GEMINI_LIVE_VOICE,
            thinking_level=level if level in GEMINI_LIVE_THINKING_LEVELS else "auto",
            instructions=str(section.get("instructions") or "").strip(),
            api_root=str(section.get("base_url") or "").strip().rstrip("/") or DEFAULT_GEMINI_API_ROOT,
        )


def gemini_live_section(voice: Optional[dict[str, Any]] = None) -> dict[str, Any]:
    if voice is None:
        try:
            from hermes_cli.config import load_config
            voice = load_config().get("voice")
        except Exception:
            return {}
    section = voice.get("gemini_live") if isinstance(voice, dict) else None
    return section if isinstance(section, dict) else {}


def resolve_gemini_live_api_key() -> str:
    # Every env alias is tried before the "gemini" credential pool, so GOOGLE_API_KEY is never
    # shadowed by a pooled credential.
    return resolve_provider_secret_chain(GEMINI_LIVE_KEY_ENV_VARS, "gemini")


def _trusted_api_root(api_root: str) -> bool:
    # The permanent key rides every mint request: a base_url override may move it to a proxy over
    # HTTPS, or to a local one over plain HTTP, never across the network in clear text.
    parsed = urlparse(api_root)
    return bool(parsed.hostname) and (
        parsed.scheme == "https" or (parsed.scheme == "http" and parsed.hostname in _LOOPBACK_HOSTS))


def check_gemini_live_settings(settings: GeminiLiveSettings) -> None:
    if settings.thinking_level != "auto" and not model_capabilities(settings.model).thinking_level:
        raise ValueError(f"{settings.model} does not support thinking_level {settings.thinking_level}; use auto")
    if not _trusted_api_root(settings.api_root):
        raise ValueError("voice.gemini_live.base_url must be an https URL (plain http only on loopback)")


def resolve_gemini_live_status(voice: Optional[dict[str, Any]] = None) -> dict[str, Any]:
    settings = GeminiLiveSettings.from_section(gemini_live_section(voice))
    reason: Optional[str] = None
    try:
        check_gemini_live_settings(settings)
        if not resolve_gemini_live_api_key():
            reason = _NO_KEY_REASON
    except ValueError as exc:
        reason = str(exc)
    return {
        "available": reason is None,
        "reason": reason,
        "model": settings.model,
        "voice": settings.voice,
        "thinking_level": settings.thinking_level,
    }


def constrained_ws_url(api_root: str) -> str:
    scheme, _, rest = api_root.partition("://")
    return f"{'wss' if scheme == 'https' else 'ws'}://{rest}{_CONSTRAINED_WS_PATH}"


def _history_block(history: Optional[list]) -> str:
    """Newest typed-conversation ``message`` items (as Desktop sends them) as bounded lines."""
    lines: list[str] = []
    for item in history or []:
        if not isinstance(item, dict) or item.get("type") != "message":
            continue
        speaker = {"user": "User", "assistant": "Assistant"}.get(item.get("role"))
        parts = item.get("content")
        if speaker is None or not isinstance(parts, list):
            continue
        text = " ".join(p["text"].strip() for p in parts if isinstance(p, dict) and isinstance(p.get("text"), str))
        if text:
            lines.append(f"{speaker}: {text}")
    kept: list[str] = []
    budget = _HISTORY_MAX_CHARS
    for line in reversed(lines[-_HISTORY_MAX_MESSAGES:]):
        if len(line) + 1 > budget:
            # The newest line alone may exceed the budget (a long reply): keep its tail rather
            # than seeding no history at all.
            if not kept:
                kept.insert(0, "…" + line[-(budget - 1):])
            break
        budget -= len(line) + 1
        kept.insert(0, line)
    return "Recent conversation (newest last):\n" + "\n".join(kept) if kept else ""


def _system_instruction(settings: GeminiLiveSettings, history: Optional[list]) -> str:
    blocks = [LIVE_PERSONA, GEMINI_DELEGATION_ADDENDUM, settings.instructions, _history_block(history)]
    return "\n\n".join(block for block in blocks if block)


def build_live_setup(
    settings: GeminiLiveSettings, history: Optional[list] = None, resume_handle: Optional[str] = None
) -> dict[str, Any]:
    """The ``BidiGenerateContentSetup`` locked into the token. It holds the persona and seeded
    history, so it is only ever sent inside the mint request, never returned to the client."""
    caps = model_capabilities(settings.model)
    generation: dict[str, Any] = {
        "responseModalities": ["AUDIO"],
        "speechConfig": {"voiceConfig": {"prebuiltVoiceConfig": {"voiceName": settings.voice}}},
    }
    if settings.thinking_level != "auto":
        generation["thinkingConfig"] = {"thinkingLevel": settings.thinking_level.upper()}
    declaration: dict[str, Any] = {
        "name": DELEGATION_TOOL_NAME,
        "description": _DELEGATION_DESCRIPTION,
        "parameters": {
            "type": "OBJECT",
            "properties": {"request": {"type": "STRING", "description": "The user's request, in their words."}},
            "required": ["request"],
        },
    }
    if caps.non_blocking_tools:
        declaration["behavior"] = "NON_BLOCKING"
    return {
        "model": f"models/{_bare_model(settings.model)}",
        "generationConfig": generation,
        "systemInstruction": {"parts": [{"text": _system_instruction(settings, history)}]},
        "tools": [{"functionDeclarations": [declaration]}],
        "inputAudioTranscription": {},
        "outputAudioTranscription": {},
        "contextWindowCompression": {"slidingWindow": {}},
        "sessionResumption": {"handle": resume_handle} if resume_handle else {},
        "realtimeInputConfig": {
            "automaticActivityDetection": {"disabled": False},
            "activityHandling": "START_OF_ACTIVITY_INTERRUPTS",
        },
    }


def _client_safe(text: str, key: str) -> str:
    return redact_sensitive_text(text.replace(key, "[REDACTED]")[:_MAX_ERROR_CHARS], force=True)


def _vendor_error_message(exc: urllib.error.HTTPError) -> str:
    try:
        payload = json.loads(exc.read(4096))
    except (ValueError, OSError, http.client.HTTPException):
        # The status code alone still names the failure; an unreadable body adds nothing.
        return ""
    error = payload.get("error") if isinstance(payload, dict) else None
    message = error.get("message") if isinstance(error, dict) else None
    return message if isinstance(message, str) else ""


def _request_token(body: dict[str, Any], settings: GeminiLiveSettings, key: str) -> str:
    # http.client rejects a header value with control characters by echoing it in a ValueError,
    # which would carry the key to the client: refuse with fixed text first.
    if not (key.isascii() and key.isprintable()):
        raise ValueError("The Gemini API key contains invalid characters; re-enter it in Tools & Keys")
    req = urllib.request.Request(
        f"{settings.api_root}/v1beta/auth_tokens",
        data=json.dumps(body).encode("utf-8"),
        method="POST",
        headers={"x-goog-api-key": key, "Content-Type": "application/json"},
    )
    try:
        with open_credentialed_url(req, timeout=30) as resp:
            raw = resp.read(_MAX_BODY + 1)
    except urllib.error.HTTPError as exc:
        logger.warning("Gemini Live token request rejected (HTTP %s)", exc.code)
        detail = _client_safe(_vendor_error_message(exc), key)
        raise RuntimeError(
            f"Gemini Live token request rejected ({exc.code})" + (f": {detail}" if detail else "")
        ) from exc
    except (OSError, http.client.HTTPException) as exc:
        logger.warning("Gemini Live token request failed (%s)", type(exc).__name__)
        raise RuntimeError("Gemini Live token request failed: could not reach the Gemini API") from exc
    try:
        payload = json.loads(raw) if len(raw) <= _MAX_BODY else None
    except ValueError:
        payload = None
    token = payload.get("name") if isinstance(payload, dict) else None
    if not token or not isinstance(token, str):
        raise RuntimeError("Gemini Live token response was malformed")
    return token


def create_ephemeral_token(
    history: Optional[list] = None, resume_handle: Optional[str] = None, *, now: Optional[datetime] = None
) -> dict[str, Any]:
    """Mint a single-use token for the browser. Returns the connection facts only, never the
    locked setup. Raises ``ValueError`` (no key / settings invalid for the model) and
    ``RuntimeError`` (vendor or transport failure; the message is already client-safe)."""
    settings = GeminiLiveSettings.from_section(gemini_live_section())
    check_gemini_live_settings(settings)
    key = resolve_gemini_live_api_key()
    if not key:
        raise ValueError(f"Gemini Live needs a Gemini API key: {_NO_KEY_REASON}")
    now = (now or datetime.now(timezone.utc)).astimezone(timezone.utc)
    expires_at, new_session_expires_at = ((now + delta).strftime(_TIME_FORMAT) for delta in _TOKEN_LIFETIMES)
    body = {
        "uses": 1,
        "expireTime": expires_at,
        "newSessionExpireTime": new_session_expires_at,
        "bidiGenerateContentSetup": build_live_setup(settings, history, resume_handle),
    }
    caps = model_capabilities(settings.model)
    return {
        "token": _request_token(body, settings, key),
        "ws_url": constrained_ws_url(settings.api_root),
        "model": f"models/{_bare_model(settings.model)}",
        "voice": settings.voice,
        "thinking_level": settings.thinking_level,
        "expires_at": expires_at,
        "new_session_expires_at": new_session_expires_at,
        "scheduling_supported": caps.non_blocking_tools and settings.thinking_level in ("auto", "minimal"),
        "capabilities": asdict(caps),
    }
