"""GPT-Live voice chat mode: the full-duplex voice frontend that delegates to Hermes.

``voice.voice_chat_mode: gpt-live`` replaces the chained STT → turn → TTS loop with ONE
full-duplex voice model (OpenAI GPT-Live) that owns the microphone and the speaker and
delegates every real request to Hermes as its *client-delegation* backend. Hermes stays the
agent: whatever model/provider the session has selected answers, with the full toolset.

Division of labour (the Live API has no tools of its own in client mode):

* the desktop renderer holds the WebRTC media session (mic in, speech out) and the data channel;
* this module resolves WHICH credentials/voice/persona to use and performs the one server-side
  step the API requires — exchanging the browser's SDP offer for an answer with the project key
  (``POST /v1/live/sessions``), or on a ChatGPT subscription with the ``openai-codex`` sign-in
  (``POST chatgpt.com/backend-api/codex/realtime/calls``), so the credential never reaches the client.
  A Nous account with paid access runs the same API call through the Nous tool gateway
  (``openai-live`` route, ``POST {gateway}/v1/live/sessions`` with the Nous access token, the same
  ``session.*`` data-channel events), billed per second to the user's Nous credits; the gateway's
  opaque session id comes back as ``release_id`` and ``release_session`` closes that session on the
  gateway at hang-up (best effort: the gateway's 5-minute sweep settles a missed close). ``voice.gpt_live.auth`` picks among them
  (``speech.voice.live_auth``): by default the user's own credentials first, the ChatGPT sign-in
  then the key, and the Nous account last, which also takes the call when those fail (so a Nous
  sign-in alone still makes GPT-Live ready);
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

import http.client
import json
import logging
import threading
import time
import urllib.error
import urllib.request
import uuid
from collections import OrderedDict
from dataclasses import dataclass, field
from urllib.parse import quote

import httpx
from typing import Any, Optional

from agent.codex_headers import codex_cloudflare_headers
from agent.credential_pool import (
    AUTH_TYPE_OAUTH, STATUS_DEAD, CredentialPool, PooledCredential,
    get_pool_strategy, hydrate_pool_rows, load_pool, model_cooldown_until, read_credential_pool,
)
from agent import credential_pool_bound_refresh
from agent.credential_pool_model_cooldowns import FEATURE_SCOPE
from agent.credential_pool_selection import _serving, eligible_pool_entries, pick_pool_entry
from agent.credential_pool_timestamps import _parse_absolute_timestamp
from agent.retry_utils import parse_retry_after_seconds, reset_delay_from_message
from agent.voice_turn_route import voice_instructions
from hermes_cli import auth_codex, nous_account
from hermes_cli.auth import is_source_suppressed
from hermes_cli.auth_constants import AuthError, CODEX_RATE_LIMITED_CODE
from hermes_cli.config_store import without_config_backups
from hermes_cli.urllib_security import open_credentialed_url
from hermes_constants import get_hermes_home
from speech.voice import live_auth
from speech.voice.live_auth import LiveCredential
from speech.voice.live_policy import (
    LIVE_PERSONA,
    MissingLiveCredential,
    voice_live_turn_note,  # re-exported: the tools.voice_live compat move resolves it here
    voice_section,
)
from tools import managed_tool_gateway, tool_backend_helpers

logger = logging.getLogger(__name__)

# The model a call runs when ``voice.gpt_live.model`` is unset, per credential: an OpenAI key keeps
# gpt-live-1.1, Nous credits run gpt-live-1.2 (same audio price; the gateway refuses its video), and
# the ChatGPT sign-in always sends ``CHATGPT_LIVE_MODEL``. A set model wins on the key and on Nous.
DEFAULT_LIVE_MODEL = "gpt-live-1.1"
NOUS_LIVE_MODEL = "gpt-live-1.2"
# Suggestions for the model field (free text stays allowed): newest first, gpt-live-1 is deprecated.
GPT_LIVE_MODELS = ("gpt-live-1.2", "gpt-live-1.1", "gpt-live-1")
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
# The most one session request may take; the start's shared budget (live_auth.STARTUP_BUDGET_S)
# cuts it shorter once earlier attempts used their share.
SESSION_REQUEST_TIMEOUT_S = 30.0

SOURCE_CONFIG = "voice.gpt_live.api_key"
SOURCE_API_KEY = "OpenAI API key"
SOURCE_CHATGPT = "ChatGPT subscription"
_VOICE_SCOPE = FEATURE_SCOPE + "gpt-live"
_QUOTA_NOTICE = "GPT-Live: no ChatGPT sign-in has available quota. Try again after usage resets."
SOURCE_NOUS = "Nous subscription"
# The Nous tool gateway route for GPT-Live (``tool-gateway.<TOOL_GATEWAY_DOMAIN>/api/passthrough/openai-live``).
NOUS_GATEWAY_VENDOR = "openai-live"
NO_CREDENTIAL_REASON = ("Sign in to a paid Nous account (hermes auth add nous), sign in with ChatGPT, "
                        "or add an OpenAI API key (hermes auth add openai-codex, OPENAI_API_KEY or "
                        "voice.gpt_live.api_key)")
ACCESS = live_auth.EngineAccess(engine="GPT-Live", account="ChatGPT", vendor="OpenAI",
                                config_key="voice.gpt_live.auth", sign_in="hermes auth add openai-codex",
                                nous=True)
# Gateway sessions this process opened on Nous credits and has not closed yet, newest last: the
# profile home that opened each and the credential it was opened with. Hang-up closes with that
# credential, so a Nous account switch mid-call still closes the session the old account owns, and
# never under another profile. One best-effort close each: a missed close is billed at most until
# the gateway's 5-minute sweep settles it. Bounded for a renderer that never hangs up.
_OPEN_LIMIT = 64
_opened: OrderedDict[str, tuple[str, LiveCredential]] = OrderedDict()
_opened_lock = threading.Lock()


@dataclass(frozen=True, kw_only=True)
class _PoolLogin(LiveCredential):
    pool: CredentialPool = field(repr=False)
    entry: PooledCredential = field(repr=False)


class _QuotaUnavailable(RuntimeError):
    """A login exists, but it is cooling down. This is not a request for a new sign-in."""


def _next_login(pool: CredentialPool, base_url: str, *, read_only: bool = False,
                tried: Optional[set[str]] = None, deadline: Optional[float] = None) -> Optional[_PoolLogin]:
    """Only ChatGPT sign-ins on the same route. Refresh and count just the row we will dial."""
    entries = pool.entries()
    # A canonical row inherits model.base_url; a row with an explicit gateway stays bound to it.
    routed = _serving(entries, base_url, as_called=auth_codex._codex_pool_route_base_url)
    rows = [e for e in routed if e.auth_type == AUTH_TYPE_OAUTH and e.last_status != STATUS_DEAD]
    # The single-credential cooldown policy counts the whole pool, not just this route.
    ids = {e.id for e in rows}.difference(tried or ())
    available = eligible_pool_entries(entries, model=_VOICE_SCOPE, ids=ids)
    strategy = get_pool_strategy(pool.provider)
    while available:
        row = pick_pool_entry(available, strategy)
        available.remove(row)
        if not read_only:
            row = _commit_login(pool, row, base_url, deadline)
        if row is not None:
            return _PoolLogin(row.runtime_api_key, base_url, live_auth.KIND_SUBSCRIPTION, SOURCE_CHATGPT,
                              pool=pool, entry=row)
    # The last candidate can disappear during refresh. A known quota is still not a sign-out.
    if not tried and any(model_cooldown_until(e, _VOICE_SCOPE) or e.last_error_code == 429 for e in rows):
        raise _QuotaUnavailable(_QUOTA_NOTICE)
    return None


def _commit_login(pool: CredentialPool, row: PooledCredential, base_url: str,
                  deadline: Optional[float]) -> Optional[PooledCredential]:
    try:
        if deadline is not None and deadline - time.monotonic() < live_auth.MIN_ATTEMPT_S:
            return None
        if credential_pool_bound_refresh.refresh_bound_entry(pool, row.id, codex_deadline=deadline) is None:
            return None
        if deadline is not None and deadline - time.monotonic() < live_auth.MIN_ATTEMPT_S:
            return None
        entry = pool.commit(row.id, model=_VOICE_SCOPE, endpoint_url=base_url,
                            as_called=auth_codex._codex_pool_route_base_url)
        return entry if entry and entry.auth_type == AUTH_TYPE_OAUTH else None
    except (AuthError, httpx.HTTPError, OSError) as exc:
        logger.warning("GPT-Live: a pooled ChatGPT sign-in is unavailable (%s)", type(exc).__name__)
        return None


def _preview_codex_pool() -> CredentialPool:
    """Include a saved sign-in even before its first call, without load_pool's writes or grant healing."""
    provider = "openai-codex"
    raw = read_credential_pool(provider)
    entries = [PooledCredential.from_dict(provider, row) for row in raw]
    hydrate_pool_rows(provider, entries, {row["id"] for row in raw if row.get("id")})
    return CredentialPool(provider, entries)


def _chatgpt_sign_in(read_only: bool) -> Optional[LiveCredential]:
    """The profile's ``openai-codex`` sign-in (bearer + Codex base URL), or None."""
    try:
        pool = _preview_codex_pool() if read_only else load_pool("openai-codex")
        if pool.entries():
            return _next_login(pool, auth_codex._codex_pool_route_base_url(), read_only=read_only)
        if is_source_suppressed("openai-codex", "device_code"):
            return None
        creds = auth_codex.resolve_codex_runtime_credentials(read_only=read_only)
    except (AuthError, httpx.HTTPError, OSError) as exc:
        if isinstance(exc, AuthError) and exc.code == CODEX_RATE_LIMITED_CODE:
            raise _QuotaUnavailable(_QUOTA_NOTICE) from exc
        # A refresh the login server cannot answer must not block a working API key (auto).
        # The Desktop polls the live-status endpoint every few seconds and a profile with no
        # ChatGPT sign-in is an expected state there — the status payload already reports it —
        # so a read-only probe logs a sign-in it cannot use (AuthError) at DEBUG; a broken auth
        # store (OSError) or a network failure (httpx) still warns, as does a real session attempt.
        log = logger.debug if read_only and isinstance(exc, AuthError) else logger.warning
        log("GPT-Live: the ChatGPT sign-in is unavailable (%s)", type(exc).__name__)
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


@dataclass(frozen=True)
class _NousLogin:
    credential: Optional[LiveCredential] = None
    # Status only: an expired login the next call refreshes (startable, not yet verified).
    refresh: bool = False
    # A signed-in account that cannot run live voice on Nous credits: why, in the user's words.
    refusal: str = ""


def _nous_refusal(account: Any) -> str:
    """Why a signed-in Nous account cannot run GPT-Live on its credits, or "" when it is not signed in."""
    if not (account and account.logged_in):
        return ""
    if account.paid_service_access is False:
        return ("GPT-Live: live voice on Nous credits needs a paid Nous subscription or purchased credits. "
                "Upgrade your Nous plan, or add an OpenAI API key.")
    return (nous_account.format_nous_portal_entitlement_message(account, capability="GPT-Live on Nous credits",
                                                                in_chat=True)
            or "GPT-Live could not verify your Nous login: sign in again (hermes auth add nous).")


def _nous_login(read_only: bool) -> _NousLogin:
    """The profile's Nous login on the ``openai-live`` gateway route. Paid access only (the gateway
    refuses the free tier): the same entitlement, URL and token readers every managed tool uses.
    ``read_only`` (status) never refreshes, rewrites or fetches: the account as this machine knows
    it (cached snapshot, else the stored token's claims), a stored expired-but-refreshable login
    counted as startable (``refresh``), and a peek at the token. A call resolves the login for real."""
    refresh = False
    try:
        if read_only:  # the passive check managed speech-to-text reads too
            readiness = managed_tool_gateway.nous_route_readiness(
                NOUS_GATEWAY_VENDOR, managed_tool_gateway.build_vendor_passthrough_url)
            account, refresh, gateway = readiness.account, readiness.refresh, readiness.gateway
            origin, token = (gateway.gateway_origin, gateway.nous_user_token) if gateway else ("", None)
        else:
            account = nous_account.get_nous_portal_account_info()
            gateway = managed_tool_gateway.resolve_managed_tool_gateway(
                NOUS_GATEWAY_VENDOR, gateway_builder=managed_tool_gateway.build_vendor_passthrough_url)
            origin, token = (gateway.gateway_origin, gateway.nous_user_token) if gateway else ("", None)
    except (ValueError, OSError) as exc:  # a bad TOOL_GATEWAY_SCHEME or an unreadable auth store: no Nous credits
        logger.warning("GPT-Live: Nous credits are unavailable (%s)", exc)
        return _NousLogin()
    entitled = refresh or bool(account and account.logged_in and account.tool_gateway_entitled_for(NOUS_GATEWAY_VENDOR))
    if entitled and origin and token:
        return _NousLogin(LiveCredential(token, f"{origin.rstrip('/')}/v1", live_auth.KIND_NOUS, SOURCE_NOUS), refresh)
    refusal = "" if entitled else _nous_refusal(account)
    return _NousLogin(refusal=refusal)


@dataclass(frozen=True)
class _Credentials:
    preference: str
    candidates: list[LiveCredential]
    sign_in: Optional[LiveCredential]
    key: Optional[LiveCredential]
    nous: _NousLogin
    limited: bool


def _resolve_credentials(live: dict[str, Any], *, read_only: bool = False) -> _Credentials:
    """Every credential under ``voice.gpt_live.auth`` (``speech.voice.live_auth``), and the ones to
    try in order. ``read_only`` (status) never refreshes or adopts a sign-in."""
    preference = live_auth.auth_preference(live, live_auth.AUTH_MODES_WITH_NOUS)
    uses = live_auth.kinds(preference)
    limited = False
    try:
        sign_in = _chatgpt_sign_in(read_only) if read_only or live_auth.KIND_SUBSCRIPTION in uses else None
    except _QuotaUnavailable:
        sign_in, limited = None, True
    key = _api_key(live)
    nous = _nous_login(read_only) if read_only or live_auth.KIND_NOUS in uses else _NousLogin()
    candidates = live_auth.ordered(preference, sign_in, key, nous.credential)
    return _Credentials(preference, candidates, sign_in, key, nous, limited)


def live_model(live: dict[str, Any], kind: Optional[str]) -> str:
    """The model a call on a credential of *kind* sends (``live_auth.KIND_*``; None = the key's)."""
    if kind == live_auth.KIND_SUBSCRIPTION:
        return CHATGPT_LIVE_MODEL
    return str(live.get("model") or "").strip() or (NOUS_LIVE_MODEL if kind == live_auth.KIND_NOUS
                                                      else DEFAULT_LIVE_MODEL)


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


@without_config_backups()
def gpt_live_status(voice: dict[str, Any]) -> dict[str, Any]:
    """Non-secret readiness of the GPT-Live engine for this profile. Never returns a credential."""
    live = _live_section(voice)
    creds = _resolve_credentials(live, read_only=True)
    first = creds.candidates[0].kind if creds.candidates else None
    subscription = first == live_auth.KIND_SUBSCRIPTION
    status = live_auth.access_status(ACCESS, creds.preference, creds.sign_in, creds.key, NO_CREDENTIAL_REASON,
                                     creds.nous.credential)
    if creds.limited:
        status["credentials"]["subscription"] = True
        if not creds.candidates and live_auth.KIND_SUBSCRIPTION in live_auth.kinds(creds.preference):
            status["reason"] = _QUOTA_NOTICE
    return {
        **status,
        # "refresh": an expired Nous login the next call refreshes; "ready": a verified one.
        "nous_login": ("refresh" if creds.nous.refresh else "ready") if creds.nous.credential else None,
        "model": live_model(live, first),
        "voice": _chatgpt_voice(live) if subscription else _api_voice(live),
    }


def _api_voice(live: dict[str, Any]) -> str:
    """The configured API/Nous voice, trimmed: what status reports and the session request sends."""
    return str(live.get("voice") or "").strip() or DEFAULT_LIVE_VOICE


def _voice_param(live: dict[str, Any]) -> Any:
    """Session ``audio.output.voice``: a named voice as a string, a custom voice as ``{"id": ...}``.

    OpenAI refuses a custom voice id (``voice_...``) sent as a bare string with 403
    "Voice session access denied"; custom voices must be referenced by object.
    """
    voice = _api_voice(live)
    return {"id": voice} if voice.startswith("voice_") else voice


def build_session_config(history: Optional[list] = None, kind: Optional[str] = None) -> dict[str, Any]:
    """The ``session`` object for ``POST /v1/live/sessions`` on a credential of *kind* (client
    delegation, WebRTC — the transport negotiates the audio format, so none is set)."""
    voice = voice_section()
    live = _live_section(voice)
    config: dict[str, Any] = {
        "model": live_model(live, kind),
        "instructions": live_instructions(live, voice),
        "audio": {"output": {"voice": _voice_param(live)}},
        "delegation": {"type": "client"},
    }
    if history:
        config["input"] = history
    return config


def _chatgpt_call(cred: LiveCredential, sdp_offer: str, history: Optional[list], timeout_s: float) -> dict[str, Any]:
    """The subscription call: a JSON offer in, the SDP answer as the body, the call id in
    ``Location`` (``/v1/live/rtc_…``). Returned in the API's ``/live/sessions`` shape."""
    session = build_session_config(history, cred.kind)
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
    with open_credentialed_url(req, timeout=timeout_s) as resp:
        answer = resp.read(_SDP_ANSWER_LIMIT + 1).decode("utf-8", "replace")
        location = str(resp.headers.get("Location") or "")
    if not answer.startswith("v=0") or len(answer) > _SDP_ANSWER_LIMIT:
        raise RuntimeError("GPT-Live session creation failed: the ChatGPT call returned no SDP answer")
    return {"session": {"id": location.rstrip("/").rsplit("/", 1)[-1] or call_id},
            "transport": {"type": "webrtc", "sdp": answer}, "protocol": CHATGPT_WIRE_PROTOCOL}


def _api_session(cred: LiveCredential, sdp_offer: str, history: Optional[list], timeout_s: float) -> dict[str, Any]:
    body = json.dumps({
        "session": build_session_config(history, cred.kind),
        "transport": {"type": "webrtc", "sdp": sdp_offer},
    }).encode("utf-8")
    req = urllib.request.Request(
        f"{cred.base_url}/live/sessions", data=body, method="POST",
        headers={"Authorization": f"Bearer {cred.bearer}", "Content-Type": "application/json"})
    with open_credentialed_url(req, timeout=timeout_s) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _voice_limit(raw: str) -> tuple[str, Optional[float]]:
    """Only a ChatGPT voice-limit notice identifies a spent allowance, not a generic HTTP 429."""
    try:
        notice = json.loads(raw).get("voice_limit_message") or {}
        detail = notice.get("description_markdown")
    except (ValueError, AttributeError):
        return "", None
    if not isinstance(detail, str) or not detail.strip():
        return "", None
    reset_at = _parse_absolute_timestamp(notice.get("reset_at") or notice.get("resets_at"))
    return detail.strip(), reset_at


def _call_pool(login: _PoolLogin, sdp_offer: str, history: Optional[list], timeout_s: float) -> dict[str, Any]:
    """Share the subscription attempt's budget. A refusal is final unless it is a voice quota."""
    deadline = time.monotonic() + timeout_s
    tried: set[str] = set()
    while True:
        tried.add(login.entry.id)
        try:
            return _chatgpt_call(login, sdp_offer, history, timeout_s)
        except urllib.error.HTTPError as exc:
            if exc.code != 429:
                raise
            raw = exc.read(8192).decode("utf-8", "replace")
            detail, reset_at = _voice_limit(raw)
            if not detail:
                raise live_auth.VendorRefusal(exc.code, raw[:600]) from exc
            now = time.time()
            if reset_at is None or reset_at <= now:
                delay = parse_retry_after_seconds(exc.headers) or reset_delay_from_message(detail)
                reset_at = now + delay if delay else None
            login.pool.record_usage_window(login.entry, _VOICE_SCOPE, reset_at)
            following = None
            if deadline - time.monotonic() >= live_auth.MIN_ATTEMPT_S:
                following = _next_login(login.pool, login.base_url, tried=tried, deadline=deadline)
            timeout_s = deadline - time.monotonic()
            if not following or timeout_s < live_auth.MIN_ATTEMPT_S:
                raise live_auth.VendorRefusal(exc.code, detail) from exc
            login = following


def _open(cred: LiveCredential, sdp_offer: str, history: Optional[list], timeout_s: float) -> dict[str, Any]:
    try:
        if isinstance(cred, _PoolLogin):
            return _call_pool(cred, sdp_offer, history, timeout_s)
        if cred.kind == live_auth.KIND_SUBSCRIPTION:
            return _chatgpt_call(cred, sdp_offer, history, timeout_s)
        return _api_session(cred, sdp_offer, history, timeout_s)
    except urllib.error.HTTPError as exc:
        raw = exc.read(8192).decode("utf-8", "replace")
        detail, _ = _voice_limit(raw)
        raise live_auth.VendorRefusal(exc.code, detail or raw[:600]) from exc
    except (urllib.error.URLError, OSError, http.client.HTTPException) as exc:  # no HTTP answer: DNS, TLS, timeout
        raise live_auth.VendorUnreachable(str(getattr(exc, "reason", None) or exc)) from exc


def _open_and_track(cred: LiveCredential, sdp_offer: str, history: Optional[list],
                    timeout_s: float) -> dict[str, Any]:
    """``_open``; a session on Nous credits is remembered with its credential (and its id handed
    back as ``release_id``) so hang-up can end it on the gateway."""
    result = _open(cred, sdp_offer, history, timeout_s)
    release_id = str((result.get("session") or {}).get("id") or "")
    if cred.kind != live_auth.KIND_NOUS or not release_id:
        return result
    with _opened_lock:
        _opened[release_id] = (str(get_hermes_home()), cred)
        while len(_opened) > _OPEN_LIMIT:
            dropped, _held = _opened.popitem(last=False)
            logger.warning("GPT-Live: forgot Nous session %s unreleased (the gateway's sweep settles it)", dropped)
    return {**result, "release_id": release_id}


def create_webrtc_session(sdp_offer: str, history: Optional[list] = None) -> dict[str, Any]:
    """Exchange the renderer's SDP offer for the Live session answer.

    Returns the vendor response ``{"session": {"id": ...}, "transport": {"type": "webrtc",
    "sdp": ...}}`` (the ChatGPT call is reshaped to match), plus ``auth_fallback`` when the
    credential the call tried first refused it and the call moved on, and
    ``release_id`` for a session on Nous credits (``release_session`` at hang-up).
    Raises ``MissingLiveCredential`` for a missing credential and ``RuntimeError`` (with the
    vendor status/detail and the way out) for a rejected request.
    """
    creds = _resolve_credentials(_live_section())
    candidates = creds.candidates
    if not candidates:
        if creds.limited:
            raise _QuotaUnavailable(_QUOTA_NOTICE)
        if creds.nous.refusal and creds.preference in (live_auth.AUTH_AUTO, live_auth.AUTH_NOUS):
            raise RuntimeError(creds.nous.refusal)
        status = live_auth.access_status(ACCESS, creds.preference, creds.sign_in, creds.key, NO_CREDENTIAL_REASON,
                                         creds.nous.credential)
        raise MissingLiveCredential(f"GPT-Live needs a credential: {status['reason']}")
    result, fallback = live_auth.open_with_fallback(
        ACCESS, creds.preference, candidates,
        lambda cred, timeout_s: _open_and_track(cred, sdp_offer, history, timeout_s),
        api_key_exists=creds.key is not None, attempt_cap_s=SESSION_REQUEST_TIMEOUT_S)
    if creds.limited and not fallback:
        # Auto used a paid credential without dialing the already cooling subscription.
        fallback = {"reason": "quota", "status": 429, "detail": _QUOTA_NOTICE,
                    "from": live_auth.KIND_SUBSCRIPTION, "to": candidates[0].kind}
    return {**result, **({"auth_fallback": fallback} if fallback else {})}


# What the gateway's close answers: 200 confirmed (with usage), 202 handed off (the gateway keeps
# closing and settles it itself), anything else (404: unknown id or another account's) unconfirmed.
RELEASE_CONFIRMED = "confirmed"
RELEASE_HANDED_OFF = "handed_off"
RELEASE_UNCONFIRMED = "unconfirmed"
RELEASE_UNKNOWN = "unknown"


def _close_bearer(opening: LiveCredential) -> str:
    """The token the close sends: the session stays pinned to the Nous account that opened it (the
    gateway answers another account's close with 404), but a call can outlive the token it opened
    with, so the current login's (refreshed) token is used when it is that same account. Another
    account now, or a token that does not name its account, keeps the opening token."""
    try:
        current = managed_tool_gateway.read_nous_access_token()
    except OSError as exc:  # an unreadable auth store: the opening token is all there is
        logger.debug("GPT-Live: the current Nous login is unreadable at hang-up (%s)", exc)
        return opening.bearer
    account = nous_account.nous_token_account(opening.bearer)
    if current and account is not None and nous_account.nous_token_account(current) == account:
        return current
    return opening.bearer


def _close_on_gateway(cred: LiveCredential, release_id: str) -> dict[str, Any]:
    """One ``POST {base}/live/sessions/{id}/close`` for the account that opened the session."""
    req = urllib.request.Request(f"{cred.base_url}/live/sessions/{quote(release_id, safe='')}/close",
                                 data=b"{}", method="POST",
                                 headers={"Authorization": f"Bearer {_close_bearer(cred)}",
                                          "Content-Type": "application/json"})
    try:
        with open_credentialed_url(req, timeout=20) as resp:
            status = resp.status
            raw = resp.read(65536).decode("utf-8", "replace")
    except (urllib.error.URLError, OSError) as exc:  # HTTPError included: 404 is unconfirmed, not settled
        logger.warning("GPT-Live: the Nous gateway did not confirm closing %s (%s); its sweep settles it",
                       release_id, getattr(exc, "code", exc))
        return {"outcome": RELEASE_UNCONFIRMED, "usage": None}
    if status == 202:
        return {"outcome": RELEASE_HANDED_OFF, "usage": None}
    try:
        usage = json.loads(raw or "{}").get("usage")
    except (ValueError, AttributeError):
        usage = None
    return {"outcome": RELEASE_CONFIRMED, "usage": usage if isinstance(usage, dict) else None}


def release_session(release_id: str) -> dict[str, Any]:
    """End a Nous-credits session on the gateway at hang-up, once, best effort: ``{"outcome",
    "usage"}`` (``RELEASE_*``). An id this process did not open under this profile, or already
    released, is ``unknown`` and never reaches the gateway."""
    home = str(get_hermes_home())
    with _opened_lock:
        opened = _opened.get(release_id)
        if not opened or opened[0] != home:
            return {"outcome": RELEASE_UNKNOWN, "usage": None}
        del _opened[release_id]
    return _close_on_gateway(opened[1], release_id)
