"""Gemini Live voice chat mode: full-duplex voice frontend that delegates to Hermes.

``voice.voice_chat_mode: gemini-live`` uses Google's Gemini Live API over a constrained
WebSocket (``BidiGenerateContentConstrained``) authenticated by a single-use ephemeral token
minted on this host (``POST /v1beta/auth_tokens``).

Division of labour:

* this module resolves the profile's Gemini API key, locks the entire Live setup
  (model, voice, system instruction, core delegation tools, optional Google Search grounding,
  transcription, context compression, session resumption, and VAD sensitivity) server-side
  inside ``bidiGenerateContentSetup``, and returns only the short-lived token + WebSocket URL;
* the desktop renderer streams mic/speaker audio directly to Gemini Live and handles the
  client delegation tool calls (``ask_hermes``, ``steer_hermes``, ``cancel_hermes``) against
  the active Hermes session on surface ``voice-live``.
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import json
import logging
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Optional

from agent.voice_turn_route import voice_instructions
from hermes_cli.urllib_security import open_credentialed_url
from speech.voice.live_auth import KeyRejected, rejects_key
from speech.voice.live_policy import (
    LIVE_PERSONA, MissingLiveCredential, gemini_function_declarations, history_brief, tool_guidance,
    voice_section)

logger = logging.getLogger(__name__)

GEMINI_LIVE_MODE = "gemini-live"
DEFAULT_GEMINI_LIVE_MODEL = "gemini-3.8-live"
DEFAULT_GEMINI_LIVE_VOICE = "Kore"

# Prebuilt Live voices (Gemini speech config). Free text stays allowed for newly released voices.
GEMINI_LIVE_VOICES = (
    "Puck", "Kore", "Charon", "Fenrir", "Aoede", "Leda", "Orus", "Zephyr", "Callirrhoe", "Autonoe",
    "Enceladus", "Iapetus", "Umbriel", "Algieba", "Despina", "Erinome", "Algenib", "Rasalgethi",
    "Laomedeia", "Achernar", "Alnilam", "Schedar", "Gacrux", "Pulcherrima", "Achird",
    "Zubenelgenubi", "Vindemiatrix", "Sadachbia", "Sadaltager", "Sulafat",
)

TURN_DETECTION = ("patient", "balanced", "snappy")

API_ROOT = "https://generativelanguage.googleapis.com"
# Ephemeral tokens are minted on v1beta and spent on the v1alpha Constrained WebSocket.
TOKEN_URL = f"{API_ROOT}/v1beta/auth_tokens"
MODELS_URL = f"{API_ROOT}/v1beta/models"
WS_URL = (
    "wss://generativelanguage.googleapis.com/ws/"
    "google.ai.generativelanguage.v1alpha.GenerativeService.BidiGenerateContentConstrained"
)

# The Gemini keys the Desktop Keys page and ``hermes setup`` manage (OPTIONAL_ENV_VARS).
KEY_ENV_NAMES = ("GEMINI_API_KEY", "GOOGLE_API_KEY")
# Read last and never advertised: it was never settable from the Desktop, and a voice-only copy of
# the Gemini key only diverges from the one Gemini chat/TTS use. Kept so a hand-written .env works.
_LEGACY_KEY_ENV = "GEMINI_LIVE_API_KEY"

TOKEN_TTL_MINUTES = 30
NEW_SESSION_WINDOW_MINUTES = 2
HTTP_TIMEOUT = 20

_NON_CONVERSATIONAL = re.compile(r"transcribe|translate|robotics", re.IGNORECASE)
_MODEL_ID_RE = re.compile(r"^[a-z0-9][a-z0-9.\-]{1,80}$")
_VOICE_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_-]{1,40}$")
_HANDLE_RE = re.compile(r"^[A-Za-z0-9_\-./=+:]{8,2048}$")
# Both Google key formats: classic ``AIza...`` and the newer ``AQ.`` keys.
_GOOGLE_KEY_RE = re.compile(r"AIza[0-9A-Za-z_\-]{16,}|AQ\.[0-9A-Za-z_\-.]{16,}")

_MODELS_CACHE: dict[str, tuple[float, list[dict[str, Any]]]] = {}
_MODELS_TTL = 600.0
_MODELS_LOCK = threading.Lock()


class MissingGeminiApiKeyError(MissingLiveCredential):
    """Raised when no Gemini API key is configured for the active profile."""


_RESULT_DELIVERY = (
    "The task's result arrives later as a \"[Task result]\" message; progress arrives as \"[Task "
    "status]\" and is for you only. Reply in plain conversational sentences in the user's language."
)


def _scrub(text: Any) -> str:
    """Error text from Google can echo the request; never let an AIza... key through."""
    return _GOOGLE_KEY_RE.sub("[redacted]", str(text))[:400]


def _key_fingerprint(api_key: str) -> str:
    return hashlib.sha256(api_key.encode("utf-8")).hexdigest()[:16]


def _iso(ts: _dt.datetime) -> str:
    return ts.astimezone(_dt.UTC).isoformat().replace("+00:00", "Z")


def valid_model_id(model: str) -> bool:
    return bool(_MODEL_ID_RE.match(model or ""))


def _gemini_section(voice: Optional[dict[str, Any]] = None) -> dict[str, Any]:
    section = (voice if voice is not None else voice_section()).get("gemini_live")
    return section if isinstance(section, dict) else {}


def resolve_gemini_live_api_key(section: Optional[dict[str, Any]] = None) -> tuple[str, str]:
    """Resolve ``(api_key, source)`` for the active profile, or ``("", "")`` when unset.

    Checks ``voice.gemini_live.api_key`` first, then ``KEY_ENV_NAMES`` through the profile's
    secret scope / ``.env`` / ``gemini`` credential pool (``resolve_provider_secret``, the
    owner every voice provider uses). Never logs the key.
    """
    cfg = section if section is not None else _gemini_section()
    inline = str(cfg.get("api_key") or "").strip() if isinstance(cfg, dict) else ""
    if inline:
        return inline, "voice.gemini_live.api_key"

    from tools.tool_backend_helpers import resolve_provider_secret  # lazy: pulls the auth stack

    for name in (*KEY_ENV_NAMES, _LEGACY_KEY_ENV):
        if value := resolve_provider_secret(name, "gemini"):
            return value, name
    return "", ""


def resolve_gemini_live_status(voice: Optional[dict[str, Any]] = None) -> dict[str, Any]:
    """Non-secret readiness verdict for Gemini Live. Never returns the key."""
    section = _gemini_section(voice)
    api_key, _source = resolve_gemini_live_api_key(section)
    return {
        "available": bool(api_key),
        "supports_isolated_sessions": True,
        "reason": (
            None
            if api_key
            else (
                "no Gemini API key (set GEMINI_API_KEY, GOOGLE_API_KEY, or "
                "voice.gemini_live.api_key)"
            )
        ),
        "source": "Gemini API key" if api_key else None,
        # No Google plan covers Live (the AI-plan pilot is text models only), so the key is the
        # one credential: no voice.gemini_live.auth choice.
        "auth": "api_key",
        "credentials": {"subscription": False, "api_key": bool(api_key)},
        "model": str(section.get("model") or DEFAULT_GEMINI_LIVE_MODEL),
        "voice": str(section.get("voice") or DEFAULT_GEMINI_LIVE_VOICE),
    }


def _google_request(url: str, api_key: str, body: Optional[dict[str, Any]] = None,
                    key_source: str = "GEMINI_API_KEY") -> dict[str, Any]:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    req = urllib.request.Request(
        url,
        data=data,
        method="POST" if data is not None else "GET",
        headers={"x-goog-api-key": api_key, "Content-Type": "application/json"},
    )
    try:
        with open_credentialed_url(req, timeout=HTTP_TIMEOUT) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        try:
            raw = exc.read().decode("utf-8", "replace")
        except OSError:
            raw = ""
        try:
            parsed = json.loads(raw or "{}")
        except ValueError:
            parsed = None
        err_obj = parsed.get("error") if isinstance(parsed, dict) else None
        detail = str(err_obj.get("message") or "") if isinstance(err_obj, dict) else raw
        scrubbed = _scrub(detail or raw) or f"Gemini API returned HTTP {exc.code}"
        logger.warning("Gemini Live API request failed (%s): %s", exc.code, scrubbed)
        if rejects_key(exc.code, raw):
            raise KeyRejected("Gemini Live", "Gemini", exc.code, scrubbed, key_source) from None
        raise RuntimeError(f"Gemini Live API request failed ({exc.code}): {scrubbed}") from None
    except urllib.error.URLError as exc:
        scrubbed = _scrub(exc.reason)
        logger.warning("Gemini Live API unreachable: %s", scrubbed)
        raise RuntimeError(f"Could not reach the Gemini API: {scrubbed}") from None
    except OSError as exc:
        scrubbed = _scrub(exc)
        logger.warning("Gemini Live API I/O error: %s", scrubbed)
        raise RuntimeError(f"Gemini Live API request failed: {scrubbed}") from None


def list_gemini_live_models(api_key: str, include_all: bool = False) -> list[dict[str, Any]]:
    """Return ``bidiGenerateContent`` models available to *api_key* (conversational by default).

    Results are cached per SHA-256 fingerprint of *api_key* for 600 seconds.
    """
    key = (api_key or "").strip()
    if not key:
        raise MissingGeminiApiKeyError("Gemini API key is required to list Gemini Live models.")

    fp = _key_fingerprint(key)
    with _MODELS_LOCK:
        hit = _MODELS_CACHE.get(fp)
    if hit and time.time() - hit[0] < _MODELS_TTL:
        models = hit[1]
    else:
        models = []
        page = ""
        for _ in range(10):
            url = f"{MODELS_URL}?pageSize=200"
            if page:
                url += f"&pageToken={urllib.parse.quote(page, safe='')}"
            payload = _google_request(url, key)
            for item in payload.get("models") or []:
                if not isinstance(item, dict):
                    continue
                if "bidiGenerateContent" not in (item.get("supportedGenerationMethods") or []):
                    continue
                mid = str(item.get("name") or "").removeprefix("models/")
                if not mid:
                    continue
                models.append({
                    "id": mid,
                    "label": str(item.get("displayName") or mid),
                    "description": str(item.get("description") or "")[:200],
                    "conversational": not bool(_NON_CONVERSATIONAL.search(mid)),
                })
            page = str(payload.get("nextPageToken") or "")
            if not page:
                break
        with _MODELS_LOCK:
            _MODELS_CACHE[fp] = (time.time(), models)

    shown = models if include_all else [m for m in models if m["conversational"]]
    return sorted(shown, key=lambda m: (m["id"] != DEFAULT_GEMINI_LIVE_MODEL, m["id"]))


def _activity_detection(mode: str) -> dict[str, Any]:
    normalized = str(mode or "balanced").strip().lower()
    if normalized == "patient":
        return {
            "automaticActivityDetection": {
                "endOfSpeechSensitivity": "END_SENSITIVITY_LOW",
                "silenceDurationMs": 900,
            }
        }
    if normalized == "snappy":
        return {
            "automaticActivityDetection": {
                "endOfSpeechSensitivity": "END_SENSITIVITY_HIGH",
                "silenceDurationMs": 350,
            }
        }
    return {}


def build_gemini_instructions(
    section: Optional[dict[str, Any]] = None,
    history: Optional[list[Any]] = None,
) -> str:
    cfg = section if section is not None else _gemini_section()
    parts = [LIVE_PERSONA, tool_guidance(_RESULT_DELIVERY)]
    # voice.instructions covers every voice conversation; voice.gemini_live.instructions this engine only.
    extras = (voice_instructions(voice_section()),
              str(cfg.get("instructions") or "").strip() if isinstance(cfg, dict) else "")
    parts.extend(extra[:4000] for extra in extras if extra)
    prior = history_brief(history)
    if prior:
        parts.append(prior)
    return "\n\n".join(parts)


def build_gemini_setup(
    section: Optional[dict[str, Any]] = None,
    *,
    model: Optional[str] = None,
    voice: Optional[str] = None,
    history: Optional[list[Any]] = None,
    resume_handle: str = "",
    no_search: bool = False,
    isolated_instructions: Optional[str] = None,
) -> dict[str, Any]:
    """Build the token's locked setup. An isolated call must start without prior context."""
    cfg = section if section is not None else _gemini_section()
    resolved_model = str(model or cfg.get("model") or DEFAULT_GEMINI_LIVE_MODEL).strip().removeprefix("models/")
    if not valid_model_id(resolved_model):
        raise ValueError(f"Invalid Gemini Live model id: {resolved_model!r}")

    resolved_voice = str(voice or cfg.get("voice") or DEFAULT_GEMINI_LIVE_VOICE).strip()
    if not _VOICE_RE.fullmatch(resolved_voice):
        resolved_voice = DEFAULT_GEMINI_LIVE_VOICE

    tools: list[dict[str, Any]] = []
    if isolated_instructions is not None:
        if history or resume_handle:
            raise ValueError("An isolated Gemini Live session cannot use history or a resume handle")
        if (not isinstance(isolated_instructions, str) or not isolated_instructions.strip()
                or len(isolated_instructions) > 4000):
            raise ValueError("isolated_instructions must be non-blank and at most 4000 characters")
        # The ordinary persona promises agent actions even if the tool list is empty.
        instructions = (
            "You are a voice assistant in a standalone conversation. Wait for the speaker to finish "
            "and stop when interrupted. You have no tools or access to personal data. "
            "Do not claim to take actions outside this conversation.\n\n" + isolated_instructions.strip()
        )
    else:
        instructions = build_gemini_instructions(cfg, history=history)
        tools.append({"functionDeclarations": gemini_function_declarations()})
        if bool(cfg.get("google_search", False)) and not no_search:
            tools.append({"googleSearch": {}})

    setup: dict[str, Any] = {
        "model": f"models/{resolved_model}",
        "generationConfig": {
            "responseModalities": ["AUDIO"],
            "speechConfig": {
                "voiceConfig": {
                    "prebuiltVoiceConfig": {"voiceName": resolved_voice},
                }
            },
        },
        "systemInstruction": {"parts": [{"text": instructions}]},
        "tools": tools,
        "inputAudioTranscription": {},
        "outputAudioTranscription": {},
        "contextWindowCompression": {"slidingWindow": {}},
    }
    if isolated_instructions is None:
        handle = str(resume_handle or "").strip()
        setup["sessionResumption"] = {"handle": handle} if _HANDLE_RE.fullmatch(handle) else {}
    rtc = _activity_detection(str(cfg.get("turn_detection") or "balanced"))
    if rtc:
        setup["realtimeInputConfig"] = rtc
    return setup


def create_gemini_session(
    history: Optional[list[Any]] = None,
    *,
    model: Optional[str] = None,
    voice: Optional[str] = None,
    resume_handle: str = "",
    no_search: bool = False,
    isolated_instructions: Optional[str] = None,
) -> dict[str, Any]:
    """Mint a single-use Gemini Live ephemeral token with setup locked server-side.

    Returns ``{"token", "ws_url", "model", "voice", "expires_at", "resumed"}``.
    Raises ``ValueError`` (``MissingGeminiApiKeyError`` for missing key, ``ValueError`` for
    invalid model id) and ``RuntimeError`` for upstream HTTP/network errors.
    """
    section = _gemini_section()
    api_key, key_source = resolve_gemini_live_api_key(section)
    if not api_key:
        raise MissingGeminiApiKeyError(
            "Gemini Live needs a Gemini API key (GEMINI_API_KEY, GOOGLE_API_KEY, or "
            "voice.gemini_live.api_key)"
        )

    setup = build_gemini_setup(
        section,
        model=model,
        voice=voice,
        history=history,
        resume_handle=resume_handle,
        no_search=no_search,
        isolated_instructions=isolated_instructions,
    )
    resolved_model = str(setup["model"]).removeprefix("models/")
    resolved_voice = str(
        setup["generationConfig"]["speechConfig"]["voiceConfig"]["prebuiltVoiceConfig"]["voiceName"]
    )

    now = _dt.datetime.now(_dt.UTC)
    expires = now + _dt.timedelta(minutes=TOKEN_TTL_MINUTES)
    token_payload = _google_request(
        TOKEN_URL,
        api_key,
        key_source=key_source,
        body={
            "uses": 1,
            "expireTime": _iso(expires),
            "newSessionExpireTime": _iso(now + _dt.timedelta(minutes=NEW_SESSION_WINDOW_MINUTES)),
            "bidiGenerateContentSetup": setup,
        },
    )
    token_name = str(token_payload.get("name") or "").strip()
    if not token_name:
        raise RuntimeError("Gemini did not return an ephemeral session token.")

    return {
        "token": token_name,
        "ws_url": WS_URL,
        "model": resolved_model,
        "voice": resolved_voice,
        "expires_at": _iso(expires),
        "resumed": bool(setup.get("sessionResumption", {}).get("handle")),
    }
