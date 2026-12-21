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

Salvaged from the xAI realtime work in #163685 (Jaaneek) and #111940 (pswong661-eng); the
SuperGrok / X Premium+ sign-in as a realtime credential from #154117 (GianlucaMinoprio).
"""

from __future__ import annotations

import http.client
import json
import logging
import urllib.error
import urllib.request
from dataclasses import replace
from typing import Any, Optional

from hermes_cli.auth_constants import DEFAULT_XAI_API_BASE_URL
from hermes_cli.urllib_security import open_credentialed_url
from speech.voice import live_auth
from speech.voice.live_auth import LiveCredential
from speech.voice.live_policy import (
    DELEGATION_AGENT, MissingLiveCredential, delegation_mode, openai_function_tools, realtime_instructions,
)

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

NO_CREDENTIAL_REASON = "Sign in with your xAI account (SuperGrok / X Premium+) or add an xAI API key"
SOURCE_CONFIG = "voice.grok_live.api_key"
SOURCE_OAUTH = "SuperGrok sign-in"
SOURCE_API_KEY = "xAI API key"
ACCESS = live_auth.EngineAccess(engine="Grok Voice", account="SuperGrok / X Premium+", vendor="xAI",
                                config_key="voice.grok_live.auth", sign_in="hermes auth add xai-oauth")

_RESULT_DELIVERY = (
    "The task's result is spoken to the user automatically, word for word, as soon as it arrives; do "
    "not repeat or summarize it unless the user asks you to."
)


def _section(voice: dict[str, Any]) -> dict[str, Any]:
    section = voice.get("grok_live")
    return section if isinstance(section, dict) else {}


def _sign_in(read_only: bool) -> Optional[LiveCredential]:
    """The xAI OAuth login (SuperGrok / X Premium+), which mints realtime client secrets although
    xAI's TTS refuses it. ``read_only`` (status) peeks at the pool without refreshing a token."""
    from hermes_cli.auth_xai import resolve_xai_http_credentials  # lazy: pulls the auth store

    if read_only:
        from agent.credential_pool import load_pool

        entry = load_pool("xai-oauth").peek()
        token = str(getattr(entry, "runtime_api_key", None) or getattr(entry, "access_token", "") or "").strip()
        return LiveCredential(token, DEFAULT_XAI_API_BASE_URL, live_auth.KIND_SUBSCRIPTION, SOURCE_OAUTH) if token else None
    signed_in = resolve_xai_http_credentials()  # the sign-in when present, else XAI_API_KEY
    token = str(signed_in.get("api_key") or "").strip()
    if signed_in.get("provider") != "xai-oauth" or not token:
        return None
    return LiveCredential(token, str(signed_in.get("base_url") or DEFAULT_XAI_API_BASE_URL),
                          live_auth.KIND_SUBSCRIPTION, SOURCE_OAUTH)


def _api_key(section: dict[str, Any]) -> Optional[LiveCredential]:
    """``voice.grok_live.api_key``, else ``XAI_API_KEY`` (never touches the OAuth pool)."""
    from hermes_cli.auth_xai import _resolve_explicit_xai_api_key, resolve_xai_http_credentials

    inline = str(section.get("api_key") or "").strip()
    if inline:
        return LiveCredential(inline, DEFAULT_XAI_API_BASE_URL, live_auth.KIND_API_KEY, SOURCE_CONFIG, SOURCE_CONFIG)
    if not str(_resolve_explicit_xai_api_key() or "").strip():
        return None
    keyed = resolve_xai_http_credentials(prefer_api_key=True)  # the key, behind the pinned base URL
    return LiveCredential(str(keyed["api_key"]).strip(), str(keyed.get("base_url") or DEFAULT_XAI_API_BASE_URL),
                          live_auth.KIND_API_KEY, SOURCE_API_KEY, "XAI_API_KEY")


def _credentials(section: dict[str, Any], *, read_only: bool = False
                 ) -> tuple[str, list[LiveCredential], Optional[LiveCredential], Optional[LiveCredential]]:
    """``(preference, candidates in order, sign-in, key)`` under ``voice.grok_live.auth``
    (``speech.voice.live_auth``). A key-only call never resolves (or refreshes) the sign-in."""
    preference = live_auth.auth_preference(section)
    skip_sign_in = preference == live_auth.AUTH_API_KEY and not read_only
    sign_in = None if skip_sign_in else _sign_in(read_only)
    key = _api_key(section)
    return preference, live_auth.ordered(preference, sign_in, key), sign_in, key


def grok_live_status(voice: dict[str, Any]) -> dict[str, Any]:
    """Non-secret readiness of the Grok Voice engine for this profile. Never returns the key."""
    section = _section(voice)
    preference, _candidates, sign_in, key = _credentials(section, read_only=True)
    return {
        **live_auth.access_status(ACCESS, preference, sign_in, key, NO_CREDENTIAL_REASON),
        "model": str(section.get("model") or DEFAULT_GROK_LIVE_MODEL),
        "voice": str(section.get("voice") or DEFAULT_GROK_LIVE_VOICE),
    }


def grok_instructions(section: dict[str, Any], history: Optional[list[Any]] = None,
                      mode: str = DELEGATION_AGENT) -> str:
    return realtime_instructions(section, _RESULT_DELIVERY, history, mode)


def build_session_update(section: dict[str, Any], history: Optional[list[Any]] = None,
                         mode: str = DELEGATION_AGENT) -> dict[str, Any]:
    """The ``session.update`` the renderer sends right after the socket opens."""
    return {
        "type": "session.update",
        "session": {
            "voice": str(section.get("voice") or DEFAULT_GROK_LIVE_VOICE),
            "instructions": grok_instructions(section, history, mode),
            "turn_detection": {"type": "server_vad", "silence_duration_ms": END_OF_TURN_SILENCE_MS},
            "audio": {
                "input": {
                    "format": {"type": "audio/pcm", "rate": INPUT_SAMPLE_RATE},
                    "transcription": {"model": "grok-transcribe"},
                },
                "output": {"format": {"type": "audio/pcm", "rate": OUTPUT_SAMPLE_RATE}},
            },
            "tools": openai_function_tools(mode),
        },
    }


def _realtime_ws_url(base_url: str, model: str) -> str:
    root = base_url.rstrip("/")
    root = "wss://" + root.removeprefix("https://") if root.startswith("https://") else root
    return f"{root}/realtime?model={model}"


def _mint_client_secret(cred: LiveCredential, timeout_s: float) -> dict[str, Any]:
    """``POST /realtime/client_secrets``; raises ``VendorRefusal`` with xAI's status and body."""
    req = urllib.request.Request(
        f"{cred.base_url.rstrip('/')}/realtime/client_secrets",
        data=json.dumps({"expires_after": {"seconds": CLIENT_SECRET_SECONDS}}).encode("utf-8"),
        method="POST",
        headers={"Authorization": f"Bearer {cred.bearer}", "Content-Type": "application/json"},
    )
    try:
        with open_credentialed_url(req, timeout=timeout_s) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        raise live_auth.VendorRefusal(exc.code, exc.read().decode("utf-8", "replace")[:400]) from exc
    except (urllib.error.URLError, OSError, http.client.HTTPException) as exc:  # no HTTP answer: DNS, TLS, timeout
        raise live_auth.VendorUnreachable(str(getattr(exc, "reason", None) or exc)) from exc


def _mint_signed_in(cred: LiveCredential, timeout_s: float) -> tuple[dict[str, Any], LiveCredential]:
    """Mint with ``cred``; a sign-in answered 401/403 is refreshed once and retried (a token xAI
    revoked before its expiry looks fresh to the pool, so only a forced refresh replaces it).
    A 400 is a bad bearer, not a stale one, and goes straight to the caller. From Jaaneek's
    realtime token RPC in #163685."""
    try:
        return _mint_client_secret(cred, timeout_s), cred
    except live_auth.VendorRefusal as exc:
        if cred.kind != live_auth.KIND_SUBSCRIPTION or exc.status not in (401, 403):
            raise
        from hermes_cli.auth_xai import resolve_xai_http_credentials

        fresh = resolve_xai_http_credentials(force_refresh=True, api_key_hint=cred.bearer)
        token = str(fresh.get("api_key") or "").strip()
        if fresh.get("provider") != "xai-oauth" or not token or token == cred.bearer:
            raise
        retried = replace(cred, bearer=token)
        return _mint_client_secret(retried, timeout_s), retried


def create_grok_session(voice: dict[str, Any], history: Optional[list[Any]] = None,
                        mode: Optional[str] = None) -> dict[str, Any]:
    """Mint a client secret and return ``{token, expires_at, url, model, voice, session_update}``,
    plus ``auth_fallback`` when the sign-in was refused or out of quota and the key minted instead.

    Raises ``MissingLiveCredential`` without a credential and ``RuntimeError`` when xAI refuses the mint.

    ``mode`` is the resolved delegation mode; ``None`` (the CLI ``/voice on`` and Discord callers,
    which mint directly instead of going through ``create_live_session``) reads
    ``voice.live_delegation`` itself, so conversation-only applies on every Grok path.
    """
    section = _section(voice)
    if mode is None:
        mode = delegation_mode(voice)
    preference, candidates, sign_in, key = _credentials(section)
    if not candidates:
        reason = live_auth.access_status(ACCESS, preference, sign_in, key, NO_CREDENTIAL_REASON)["reason"]
        raise MissingLiveCredential(f"Grok Voice needs an xAI credential: {reason}")
    model = str(section.get("model") or DEFAULT_GROK_LIVE_MODEL)
    (payload, cred), fallback = live_auth.open_with_fallback(
        ACCESS, preference, candidates, _mint_signed_in, api_key_exists=key is not None,
        attempt_cap_s=HTTP_TIMEOUT)
    raw_secret = payload.get("client_secret")
    secret: dict[str, Any] = raw_secret if isinstance(raw_secret, dict) else {}
    token = str(payload.get("value") or secret.get("value") or "").strip()
    if not token:
        raise RuntimeError("xAI returned no realtime client secret")
    return {
        "token": token,
        "expires_at": payload.get("expires_at") or secret.get("expires_at"),
        "url": _realtime_ws_url(cred.base_url, model),
        "model": model,
        "voice": str(section.get("voice") or DEFAULT_GROK_LIVE_VOICE),
        "session_update": build_session_update(section, history, mode),
        **({"auth_fallback": fallback} if fallback else {}),
    }
