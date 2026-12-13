"""GPT-Live voice chat mode: the full-duplex voice frontend that delegates to Hermes.

``voice.voice_chat_mode: gpt-live`` replaces the chained STT → turn → TTS loop with ONE
full-duplex voice model (OpenAI ``gpt-live-1.1``) that owns the microphone and the speaker and
delegates every real request to Hermes as its *client-delegation* backend. Hermes stays the
agent: whatever model/provider the session has selected answers, with the full toolset.

Division of labour (the Live API has no tools of its own in client mode):

* the desktop renderer holds the WebRTC media session (mic in, speech out) and the data channel;
* this module resolves WHICH credentials/voice/persona to use and performs the one server-side
  step the API requires — exchanging the browser's SDP offer for an answer with the project key
  (``POST /v1/live/sessions``), or on a ChatGPT subscription with the ``openai-codex`` sign-in
  (``POST chatgpt.com/backend-api/codex/realtime/calls``), so the credential never reaches the client.
  ``voice.gpt_live.auth`` picks between them (``speech.voice.live_auth``: the sign-in first by
  default, the key when the plan refuses or its voice allowance is spent). With neither, a paid
  Nous account runs the same API call through the Nous tool gateway (``openai-live`` route,
  ``POST {gateway}/v1/live/sessions`` with the Nous access token), billed per second to the
  user's Nous credits; the gateway's opaque session id comes back as ``release_id`` and
  ``release_session`` ends that session on the gateway at hang-up, so billing stops exactly;
* the renderer turns each ``session.delegation.created`` into a normal ``prompt.submit`` on the
  active session (surface ``voice-live``) and streams the reply back as
  ``session.commentary.append`` — Hermes' answer is what the voice speaks.

One row of the engine table in ``speech.voice.live_engines``; the persona and delegation policy
every engine shares are in ``speech.voice.live_policy``.

Vendor contract: https://developers.openai.com/api/docs/guides/live (+ live-delegation,
voice-webrtc). On an OpenAI key billing is $0.05/min of session time, separate from the Hermes
turn; on the ChatGPT sign-in it counts against the plan's voice allowance instead; on Nous credits
the gateway bills per second. The Nous-managed *audio* proxy (``openai-audio``, speech-to-text and
text-to-speech) does not carry ``/live/sessions``; the separate ``openai-live`` route does. The
subscription call shape is OpenAI Codex's (``codex-rs/codex-api/src/endpoint/realtime_call.rs``),
first mapped for Hermes by dr3007 in #166296 (the API's ``/v1/live/sessions`` refuses the sign-in:
403 "Session access denied").
"""

from __future__ import annotations

import json
import logging
import threading
import urllib.error
import urllib.request
import uuid
from collections import OrderedDict
from dataclasses import dataclass
from urllib.parse import quote

import httpx
from typing import Any, Optional

from agent.codex_headers import codex_cloudflare_headers
from agent.voice_turn_route import voice_instructions
from hermes_cli import auth_codex, nous_account
from hermes_cli.auth_constants import AuthError
from hermes_cli.urllib_security import open_credentialed_url
from hermes_constants import get_hermes_home
from speech.voice import live_auth
from speech.voice.live_auth import LiveCredential
from speech.voice.live_policy import LIVE_PERSONA, MissingLiveCredential, voice_section
from tools import managed_tool_gateway, tool_backend_helpers

logger = logging.getLogger(__name__)

DEFAULT_LIVE_MODEL = "gpt-live-1.1"
DEFAULT_LIVE_VOICE = "cedar"
DEFAULT_LIVE_BASE_URL = "https://api.openai.com/v1"
# Voices the vendor lists for GPT-Live (live-conversations guide) plus the realtime defaults it
# accepts; free text stays allowed for custom voices.
GPT_LIVE_VOICES = (
    "marin", "cedar", "quartz", "ripple", "vesper", "willow", "stone", "gleam", "meridian",
    "bossa", "tempo", "beacon", "delta", "cinder",
)

def _live_section(voice: Optional[dict[str, Any]] = None) -> dict[str, Any]:
    section = (voice if voice is not None else voice_section()).get("gpt_live")
    return section if isinstance(section, dict) else {}


# The ChatGPT sign-in's live model and voices (Codex's voice catalog; the API voices above are refused).
# The model is the one openai/codex sends (codex-rs/core/src/realtime_conversation.rs
# DEFAULT_FRAMELESS_REALTIME_MODEL); Codex sends the same id on every plan.
CHATGPT_LIVE_MODEL = "gpt-live-1.1-codex"
CHATGPT_LIVE_VOICES = ("sol", "arbor", "breeze", "cove", "ember", "juniper", "maple", "spruce", "vale")
_CHATGPT_CALL_QUERY = "intent=quicksilver&architecture=avas"
# The data-channel dialect this call speaks: openai/codex's frameless bidi protocol
# (``input_transcript.added``, ``delegation.created``, ``session.context.append``…), not the Live
# API's ``session.*`` events, which it rejects. Desktop translates at the wire (voice-live-wire.ts).
CHATGPT_WIRE_PROTOCOL = "frameless_bidi"
_SDP_ANSWER_LIMIT = 256 * 1024

SOURCE_CONFIG = "voice.gpt_live.api_key"
SOURCE_API_KEY = "OpenAI API key"
SOURCE_CHATGPT = "ChatGPT subscription"
SOURCE_NOUS = "Nous subscription"
# The Nous tool gateway route for GPT-Live (``openai-live-gateway.<TOOL_GATEWAY_DOMAIN>``).
NOUS_GATEWAY_VENDOR = "openai-live"
NO_CREDENTIAL_REASON = ("Sign in with ChatGPT or add an OpenAI API key "
                        "(hermes auth add openai-codex, OPENAI_API_KEY or voice.gpt_live.api_key), "
                        "or choose GPT-Live with a paid Nous account")
ACCESS = live_auth.EngineAccess(engine="GPT-Live", account="ChatGPT", vendor="OpenAI",
                                config_key="voice.gpt_live.auth", sign_in="hermes auth add openai-codex",
                                nous=True)
# Gateway session ids this process opened and has not released yet, newest last, each with the
# profile home that opened it and the gateway base URL. Only these are ever closed, and only under
# the same profile: the renderer cannot point the release at an arbitrary id or another profile's
# session. Bounded: a renderer that never hangs up cannot grow it forever.
_RELEASE_LIMIT = 64
_releases: OrderedDict[str, tuple[str, str]] = OrderedDict()
_releases_lock = threading.Lock()


def _chatgpt_sign_in(read_only: bool) -> Optional[LiveCredential]:
    """The profile's ``openai-codex`` sign-in (bearer + Codex base URL), or None."""
    try:
        creds = auth_codex.resolve_codex_runtime_credentials(read_only=read_only)
    except (AuthError, httpx.HTTPError, OSError) as exc:
        # A refresh the login server cannot answer must not block a working API key (auto).
        logger.warning("GPT-Live: the ChatGPT sign-in is unavailable (%s)", type(exc).__name__)
        return None
    token = str(creds.get("api_key") or "").strip()
    base = str(creds.get("base_url") or "").strip().rstrip("/")
    return LiveCredential(token, base, live_auth.KIND_SUBSCRIPTION, SOURCE_CHATGPT) if token and base else None


def _api_key(live: dict[str, Any]) -> Optional[LiveCredential]:
    """``voice.gpt_live.api_key``, else the OpenAI audio chain the STT/TTS providers use
    (``VOICE_TOOLS_OPENAI_KEY`` → ``OPENAI_API_KEY`` → pool). The Nous-managed audio proxy does
    not carry ``/live/sessions``."""
    base_url = str(live.get("base_url") or DEFAULT_LIVE_BASE_URL).strip().rstrip("/")
    explicit = str(live.get("api_key") or "").strip()
    if explicit:
        return LiveCredential(explicit, base_url, live_auth.KIND_API_KEY, SOURCE_CONFIG, SOURCE_CONFIG)
    key, env_var = tool_backend_helpers.resolve_openai_audio_api_key_source()
    return LiveCredential(key, base_url, live_auth.KIND_API_KEY, SOURCE_API_KEY, env_var) if key else None


def _nous_credits(read_only: bool) -> Optional[LiveCredential]:
    """The profile's Nous login on the ``openai-live`` gateway route, or None. Paid access only (the
    gateway refuses the free tier): the same entitlement, URL and token readers every managed tool
    uses. ``read_only`` (status) never refreshes or rewrites the Nous login: it reads the cached
    account snapshot (else the account with the stored token as it is) and peeks at the token."""
    try:
        if read_only:
            account = nous_account.cached_nous_portal_account_info(any_age=True) or nous_account.stored_token_account_info()
            origin = managed_tool_gateway.build_vendor_gateway_url(NOUS_GATEWAY_VENDOR)
            token = managed_tool_gateway.peek_nous_access_token()
        else:
            account = nous_account.get_nous_portal_account_info()
            gateway = managed_tool_gateway.resolve_managed_tool_gateway(NOUS_GATEWAY_VENDOR)
            origin, token = (gateway.gateway_origin, gateway.nous_user_token) if gateway else ("", None)
    except (ValueError, OSError) as exc:  # a bad TOOL_GATEWAY_SCHEME, the portal unreachable: no Nous credits
        logger.warning("GPT-Live: Nous credits are unavailable (%s)", exc)
        return None
    if not (account and account.logged_in and account.tool_gateway_entitled_for(NOUS_GATEWAY_VENDOR)
            and origin and token):
        return None
    return LiveCredential(token, f"{origin.rstrip('/')}/v1", live_auth.KIND_NOUS, SOURCE_NOUS)


@dataclass(frozen=True)
class _Credentials:
    preference: str
    candidates: list[LiveCredential]
    sign_in: Optional[LiveCredential]
    key: Optional[LiveCredential]
    nous: Optional[LiveCredential]


def _resolve_credentials(live: dict[str, Any], *, read_only: bool = False) -> _Credentials:
    """Every credential under ``voice.gpt_live.auth`` (``speech.voice.live_auth``), and the ones to
    try in order. ``read_only`` (status) never refreshes or adopts a sign-in."""
    preference = live_auth.auth_preference(live, live_auth.AUTH_MODES_WITH_NOUS)
    uses = live_auth.kinds(preference)
    sign_in = _chatgpt_sign_in(read_only) if read_only or live_auth.KIND_SUBSCRIPTION in uses else None
    key = _api_key(live)
    nous = _nous_credits(read_only) if read_only or live_auth.KIND_NOUS in uses else None
    return _Credentials(preference, live_auth.ordered(preference, sign_in, key, nous), sign_in, key, nous)


def _chatgpt_voice(live: dict[str, Any]) -> str:
    """The configured voice when the ChatGPT catalog has it, else ``""`` (the vendor default)."""
    voice = str(live.get("voice") or "").strip().lower()
    return voice if voice in CHATGPT_LIVE_VOICES else ""


def live_instructions(live: Optional[dict[str, Any]] = None, voice: Optional[dict[str, Any]] = None) -> str:
    """The live persona plus the user's ``voice.instructions`` (every voice conversation) and
    ``voice.gpt_live.instructions`` (this mode only)."""
    voice = voice if voice is not None else voice_section()
    live = live if live is not None else _live_section(voice)
    extras = [voice_instructions(voice), str(live.get("instructions") or "").strip()]
    return "\n\n".join([LIVE_PERSONA, *(extra for extra in extras if extra)])


def gpt_live_status(voice: dict[str, Any]) -> dict[str, Any]:
    """Non-secret readiness of the GPT-Live engine for this profile. Never returns a credential.

    ``picked_by_auto`` is False when the call would run on Nous credits: ``voice_chat_mode: auto``
    never starts billing them unasked (the user chooses ``gpt-live``)."""
    live = _live_section(voice)
    creds = _resolve_credentials(live, read_only=True)
    first = creds.candidates[0].kind if creds.candidates else None
    subscription = first == live_auth.KIND_SUBSCRIPTION
    return {
        **live_auth.access_status(ACCESS, creds.preference, creds.sign_in, creds.key, NO_CREDENTIAL_REASON,
                                  creds.nous),
        "picked_by_auto": first != live_auth.KIND_NOUS,
        "model": CHATGPT_LIVE_MODEL if subscription else str(live.get("model") or DEFAULT_LIVE_MODEL),
        "voice": _chatgpt_voice(live) if subscription else str(live.get("voice") or DEFAULT_LIVE_VOICE),
    }


def build_session_config(history: Optional[list] = None) -> dict[str, Any]:
    """The ``session`` object for ``POST /v1/live/sessions`` (client delegation, WebRTC — the
    transport negotiates the audio format, so none is set)."""
    voice = voice_section()
    live = _live_section(voice)
    config: dict[str, Any] = {
        "model": str(live.get("model") or DEFAULT_LIVE_MODEL),
        "instructions": live_instructions(live, voice),
        "audio": {"output": {"voice": str(live.get("voice") or DEFAULT_LIVE_VOICE)}},
        "delegation": {"type": "client"},
    }
    if history:
        config["input"] = history
    return config


def _chatgpt_call(cred: LiveCredential, sdp_offer: str, history: Optional[list]) -> dict[str, Any]:
    """The subscription call: a JSON offer in, the SDP answer as the body, the call id in
    ``Location`` (``/v1/live/rtc_…``). Returned in the API's ``/live/sessions`` shape."""
    session = build_session_config(history)
    session["model"] = CHATGPT_LIVE_MODEL
    voice = _chatgpt_voice(_live_section())
    if voice:
        session["audio"]["output"]["voice"] = voice
    else:
        session.pop("audio")
    if "input" in session:
        session["initial_items"] = session.pop("input")
    call_id = str(uuid.uuid4())
    req = urllib.request.Request(
        f"{cred.base_url}/realtime/calls?{_CHATGPT_CALL_QUERY}", method="POST",
        data=json.dumps({"sdp": sdp_offer, "session": session}).encode("utf-8"),
        headers={**codex_cloudflare_headers(cred.bearer, base_url=cred.base_url),
                 "Authorization": f"Bearer {cred.bearer}", "Content-Type": "application/json",
                 "OpenAI-Alpha": "quicksilver=v2", "session-id": call_id, "thread-id": call_id,
                 "x-session-id": call_id})
    with open_credentialed_url(req, timeout=30) as resp:
        answer = resp.read(_SDP_ANSWER_LIMIT + 1).decode("utf-8", "replace")
        location = str(resp.headers.get("Location") or "")
    if not answer.startswith("v=0") or len(answer) > _SDP_ANSWER_LIMIT:
        raise RuntimeError("GPT-Live session creation failed: the ChatGPT call returned no SDP answer")
    return {"session": {"id": location.rstrip("/").rsplit("/", 1)[-1] or call_id},
            "transport": {"type": "webrtc", "sdp": answer}, "protocol": CHATGPT_WIRE_PROTOCOL}


def _api_session(cred: LiveCredential, sdp_offer: str, history: Optional[list]) -> dict[str, Any]:
    body = json.dumps({
        "session": build_session_config(history),
        "transport": {"type": "webrtc", "sdp": sdp_offer},
    }).encode("utf-8")
    req = urllib.request.Request(
        f"{cred.base_url}/live/sessions", data=body, method="POST",
        headers={"Authorization": f"Bearer {cred.bearer}", "Content-Type": "application/json"})
    with open_credentialed_url(req, timeout=30) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _vendor_detail(raw: str) -> str:
    """The sentence a person can act on: ChatGPT's voice-limit notice (e.g. "Voice is unavailable
    until usage resets in 6 hours.") when the subscription call carries one, else the raw body."""
    try:
        notice = (json.loads(raw).get("voice_limit_message") or {}).get("description_markdown")
    except (ValueError, AttributeError):
        notice = None
    return notice.strip() if isinstance(notice, str) and notice.strip() else raw[:600]


def _open(cred: LiveCredential, sdp_offer: str, history: Optional[list]) -> dict[str, Any]:
    try:
        if cred.kind == live_auth.KIND_SUBSCRIPTION:
            return _chatgpt_call(cred, sdp_offer, history)
        return _api_session(cred, sdp_offer, history)
    except urllib.error.HTTPError as exc:
        raise live_auth.VendorRefusal(exc.code, _vendor_detail(exc.read(8192).decode("utf-8", "replace"))) from exc


def _open_and_track(cred: LiveCredential, sdp_offer: str, history: Optional[list]) -> dict[str, Any]:
    """``_open``; a session on Nous credits is remembered (and its id handed back as
    ``release_id``) so hang-up can end it on the gateway."""
    result = _open(cred, sdp_offer, history)
    release_id = str((result.get("session") or {}).get("id") or "")
    if cred.kind != live_auth.KIND_NOUS or not release_id:
        return result
    with _releases_lock:
        _releases[release_id] = (str(get_hermes_home()), cred.base_url)
        while len(_releases) > _RELEASE_LIMIT:
            dropped, _base = _releases.popitem(last=False)
            logger.warning("GPT-Live: forgot Nous session %s unreleased (the gateway's sweep settles it)", dropped)
    return {**result, "release_id": release_id}


def create_webrtc_session(sdp_offer: str, history: Optional[list] = None, *, chosen: bool) -> dict[str, Any]:
    """Exchange the renderer's SDP offer for the Live session answer. ``chosen``: the user picked
    GPT-Live (``voice_chat_mode: gpt-live``), not ``auto``; only then may the call run on Nous
    credits, so ``auto`` never starts billing them, also when a ChatGPT plan refuses.

    Returns the vendor response ``{"session": {"id": ...}, "transport": {"type": "webrtc",
    "sdp": ...}}`` (the ChatGPT call is reshaped to match), plus ``auth_fallback`` when the
    ChatGPT plan refused or had spent its voice allowance and the call moved on, and
    ``release_id`` for a session on Nous credits (``release_session`` at hang-up).
    Raises ``MissingLiveCredential`` for a missing credential and ``RuntimeError`` (with the
    vendor status/detail and the way out) for a rejected request.
    """
    creds = _resolve_credentials(_live_section())
    candidates = [cred for cred in creds.candidates if chosen or cred.kind != live_auth.KIND_NOUS]
    if not candidates:
        status = live_auth.access_status(ACCESS, creds.preference, creds.sign_in, creds.key, NO_CREDENTIAL_REASON,
                                         creds.nous)
        raise MissingLiveCredential(f"GPT-Live needs a credential: {status['reason']}")
    result, fallback = live_auth.open_with_fallback(
        ACCESS, creds.preference, candidates, lambda cred: _open_and_track(cred, sdp_offer, history),
        api_key_exists=creds.key is not None)
    return {**result, **({"auth_fallback": fallback} if fallback else {})}


def release_session(release_id: str) -> dict[str, Any]:
    """End a Nous-credits session on the gateway (``POST /v1/live/sessions/{id}/close``) so it is
    billed for exactly the time used. ``{"released": True, "usage": {...}}`` once; ``{"released":
    False}`` for an id this process did not open, already released, or a close the gateway did not
    take (its sweep then settles the session)."""
    home = str(get_hermes_home())
    with _releases_lock:
        opened = _releases.get(release_id)
        base_url = _releases.pop(release_id)[1] if opened and opened[0] == home else None
    token = managed_tool_gateway.read_nous_access_token() if base_url else None
    if not base_url or not token:
        return {"released": False}
    req = urllib.request.Request(
        f"{base_url}/live/sessions/{quote(release_id, safe='')}/close", data=b"{}", method="POST",
        headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"})
    try:
        with open_credentialed_url(req, timeout=20) as resp:
            usage = json.loads(resp.read(65536).decode("utf-8") or "{}").get("usage")
    except (urllib.error.URLError, OSError, ValueError) as exc:
        logger.warning("GPT-Live: the Nous gateway did not close session %s (%s)", release_id, exc)
        return {"released": False}
    return {"released": True, "usage": usage if isinstance(usage, dict) else {}}
