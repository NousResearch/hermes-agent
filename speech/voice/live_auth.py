"""Which credential a live voice engine runs on: the user's subscription sign-in, an API key, or
(GPT-Live only) the user's Nous credits through the Nous tool gateway.

``voice.<engine>.auth`` (``gpt_live`` and ``grok_live``; Gemini Live has no subscription path):

* ``auto`` (default) — the user's own credentials first: the subscription sign-in, then the API
  key, then (on an engine with a managed route, GPT-Live) a Nous account with paid access last, so
  a Nous sign-in alone still makes the engine ready while ChatGPT-plan and key users keep their own
  billing. Any failure of a credential that has a next one (refused, quota, a bad key, a server
  error, no answer) moves the call on to the next with a notice;
* ``subscription`` — the sign-in only; a refusal says how to switch to the key instead;
* ``api_key`` — the key only, the sign-in is never tried;
* ``nous`` — the Nous credits only (engines with a managed route).

An explicit pick lists one credential, so it never moves: its failure is the error.

Every engine shares this order and this copy; each engine module only says how to read its two
credentials and how to open a session with one (``open_with_fallback``'s ``attempt``).
"""

from __future__ import annotations

import json
import logging
import re
import time
from dataclasses import dataclass
from typing import Any, Callable, Optional, TypeVar

from agent.error_classifier import classify_api_error

logger = logging.getLogger(__name__)

AUTH_AUTO = "auto"
AUTH_SUBSCRIPTION = "subscription"
AUTH_API_KEY = "api_key"
AUTH_NOUS = "nous"
AUTH_MODES = (AUTH_AUTO, AUTH_SUBSCRIPTION, AUTH_API_KEY)
AUTH_MODES_WITH_NOUS = (*AUTH_MODES, AUTH_NOUS)

KIND_SUBSCRIPTION = "subscription"
KIND_API_KEY = "api_key"
KIND_NOUS = "nous"

# The Nous tool gateway's refusals: no credits left, an account without paid access, too many
# concurrent live sessions on the account.
NOUS_NO_CREDITS = 402
NOUS_NOT_ENTITLED = 403
NOUS_TOO_MANY = 429
NOUS_LOGIN_REFUSED = 401
# A plan answers a spent voice allowance with 429 (any other refusal reads as "refused").
QUOTA_STATUSES = frozenset({429})
# Where Desktop edits a vendor key; the env name in the message serves the CLI.
KEYS_PAGE = "Settings → Providers → API keys"
_KEY_WORDS = re.compile(r"api[ _-]?key", re.IGNORECASE)
# A 403 is about the key only when its sentence says so: region, spending-limit and WAF refusals
# share the status (the classifier tells those apart) and replacing the key fixes none of them.
_KEY_OR_SCOPE_WORDS = re.compile(r"api[ _-]?key|permission|scope", re.IGNORECASE)

# One budget for every attempt of one session start, fallbacks included. Desktop gives
# ``POST /api/audio/voice-live/session`` 45 s (``timeoutMs: 45_000`` in apps/desktop/src/lib/voice-live.ts
# and voice-live-grant.ts), and an answer produced after it stopped waiting is a session nobody
# uses: this budget must stay below that wait.
STARTUP_BUDGET_S = 40.0
# Less time than this left is not worth another attempt: the failure so far is the error.
MIN_ATTEMPT_S = 5.0

_ORDER = {
    AUTH_AUTO: (KIND_SUBSCRIPTION, KIND_API_KEY, KIND_NOUS),
    AUTH_SUBSCRIPTION: (KIND_SUBSCRIPTION,),
    AUTH_API_KEY: (KIND_API_KEY,),
    AUTH_NOUS: (KIND_NOUS,),
}


@dataclass(frozen=True)
class LiveCredential:
    bearer: str
    base_url: str
    kind: str  # KIND_SUBSCRIPTION | KIND_API_KEY | KIND_NOUS
    source: str  # what status shows ("ChatGPT subscription", "xAI API key"); never the credential
    key_name: str = ""  # where a refused API key is replaced: the env var it came from or its voice.* path


@dataclass(frozen=True)
class EngineAccess:
    """How an engine's two credential kinds are named to the user."""

    engine: str  # "GPT-Live"
    account: str  # the sign-in: "ChatGPT", "your xAI account (SuperGrok / X Premium+)"
    vendor: str  # whose API key: "OpenAI"
    config_key: str  # "voice.gpt_live.auth"
    sign_in: str  # the CLI sign-in: "hermes auth add openai-codex"
    nous: bool = False  # a Nous tool gateway route serves this engine on the user's Nous credits


class VendorRefusal(Exception):
    """The vendor answered a session request with an HTTP error."""

    def __init__(self, status: int, detail: str):
        super().__init__(f"{status}: {detail}")
        self.status = status
        self.detail = detail


class VendorUnreachable(VendorRefusal):
    """The session request got no HTTP answer (DNS, refused connection, TLS, timeout)."""

    def __init__(self, detail: str):
        super().__init__(0, detail)


def read_json_object(response: Any, engine: str) -> dict[str, Any]:
    """The JSON object a vendor's 2xx answer carries.

    A body that is not one is the vendor's failure, never the caller's: raise ``RuntimeError`` (the
    route's 502) rather than let a decode error (``ValueError``, which the route reads as a 400) or
    an ``AttributeError`` on the wrong shape escape.
    """
    try:
        payload = json.loads(response.read().decode("utf-8"))
    except ValueError as exc:  # JSONDecodeError, or UnicodeDecodeError for bytes that are not UTF-8
        raise RuntimeError(f"{engine} sent a response that is not readable JSON ({exc})") from exc
    if not isinstance(payload, dict):
        raise RuntimeError(f"{engine} sent a {type(payload).__name__} where a JSON object was expected")
    return payload


def auth_preference(section: dict[str, Any], modes: tuple[str, ...] = AUTH_MODES) -> str:
    """``voice.<engine>.auth`` among the engine's ``modes``; unset or unknown means ``auto``."""
    raw = str(section.get("auth") or "").strip().lower().replace("-", "_")
    return raw if raw in modes else AUTH_AUTO


def kinds(preference: str) -> tuple[str, ...]:
    """The credential kinds ``preference`` tries, in order."""
    return _ORDER[preference]


def ordered(preference: str, subscription: Optional[LiveCredential], api_key: Optional[LiveCredential],
            nous: Optional[LiveCredential] = None) -> list[LiveCredential]:
    """The credentials to try, in ``preference`` order, skipping the ones that do not exist."""
    by_kind = {KIND_SUBSCRIPTION: subscription, KIND_API_KEY: api_key, KIND_NOUS: nous}
    return [cred for kind in _ORDER[preference] if (cred := by_kind[kind]) and cred.bearer]


def access_status(access: EngineAccess, preference: str, subscription: Optional[LiveCredential],
                  api_key: Optional[LiveCredential], missing_reason: str,
                  nous: Optional[LiveCredential] = None) -> dict[str, Any]:
    """The non-secret status fields every engine reports: the preference, which credentials exist,
    the one the next call starts on, and why none can when none can. An engine with a Nous route
    also reports ``credentials.nous``."""
    candidates = ordered(preference, subscription, api_key, nous)
    has_sub = bool(subscription and subscription.bearer)
    has_key = bool(api_key and api_key.bearer)
    held = {"subscription": has_sub, "api_key": has_key}
    if access.nous:
        held["nous"] = bool(nous and nous.bearer)
    if candidates:
        reason = None
    elif preference == AUTH_NOUS:
        reason = (f"{access.engine} is set to use your Nous credits: sign in to a Nous account with paid "
                  f"access (hermes auth add nous), or set {access.config_key} to auto")
    elif preference == AUTH_SUBSCRIPTION:
        reason = (f"{access.engine} is set to use your {access.account} sign-in: sign in "
                  f"({access.sign_in})" + (f", or set {access.config_key} to api_key to use your {access.vendor} "
                                           "API key" if has_key else ""))
    elif preference == AUTH_API_KEY:
        reason = (f"{access.engine} is set to use an {access.vendor} API key: add one"
                  + (f", or set {access.config_key} to auto to use your {access.account} sign-in" if has_sub else ""))
    else:
        reason = missing_reason
    return {
        "available": bool(candidates),
        "reason": reason,
        "source": candidates[0].source if candidates else None,
        "auth": preference,
        "credentials": held,
    }


def vendor_reason(body: str) -> str:
    """The vendor's own sentence in an error body: ``detail``/``error`` as text or as an object's
    ``message`` (ElevenLabs, OpenAI, xAI and Google shapes), else the body itself."""
    try:
        parsed = json.loads(body)
    except ValueError:
        return body.strip()
    nodes = (parsed.get("detail"), parsed.get("error"), parsed) if isinstance(parsed, dict) else ()
    for node in nodes:
        text = node.get("message") if isinstance(node, dict) else node
        if isinstance(text, str) and text.strip():
            return text.strip()
    return body.strip()


def rejects_key(status: int, body: str) -> bool:
    """A vendor's answer to a bad, revoked or under-scoped key: 401; xAI's and Google's 400 whose
    sentence is about the key; a 403 naming the key or its permissions that the shared classifier
    calls an auth failure (not billing, region, WAF or account policy)."""
    reason = vendor_reason(body)
    if status == 401:
        return True
    if status == 400:
        return bool(_KEY_WORDS.search(reason))
    return (status == 403 and bool(_KEY_OR_SCOPE_WORDS.search(reason))
            and classify_api_error(VendorRefusal(status, body)).is_auth)


class KeyRejected(RuntimeError):
    """A vendor refused the API key: the vendor's reason and the one place to replace it.

    ``key`` is that place (the env var the key was read from, or its ``voice.*`` config path); the
    dashboard route hands it to Desktop, whose Keys action opens that row."""

    def __init__(self, engine: str, vendor: str, status: int, reason: str, key: str):
        # The first sentence: OpenAI's goes on to "You can find your API key at <url>".
        said = re.split(r"(?<=[.!?])\s", reason.strip(), maxsplit=1)[0].rstrip(".")
        where = f"{key} in config.yaml" if key.startswith("voice.") else f"your {vendor} API key ({key}) in {KEYS_PAGE}"
        super().__init__(f"{engine}: {vendor} rejected the API key ({status}: {said}). Replace {where}.")
        self.key = key


def nous_refusal_message(access: EngineAccess, exc: VendorRefusal) -> str:
    """The Nous tool gateway refused the session: why, in the user's words, and the way out."""
    said = vendor_reason(exc.detail)
    what, way_out = {
        NOUS_NO_CREDITS: ("you are out of Nous credits",
                          f"Top up your Nous account, or add an {access.vendor} API key"),
        NOUS_NOT_ENTITLED: ("live voice on Nous credits needs a paid Nous subscription or purchased credits",
                            f"Upgrade your Nous plan, or add an {access.vendor} API key"),
        NOUS_TOO_MANY: ("your Nous account has too many live calls open",
                        "Hang up another live call and try again"),
        NOUS_LOGIN_REFUSED: ("Nous refused your login", "Sign in again (hermes auth add nous)"),
    }.get(exc.status, ("the Nous tool gateway refused the call", "Try again in a moment"))
    return f"{access.engine}: {what} ({exc.status}: {said}). {way_out}."


def refusal_message(access: EngineAccess, preference: str, cred: LiveCredential, exc: VendorRefusal,
                    has_key: bool) -> str:
    """What the user reads when the call cannot start, naming the way out."""
    if cred.kind == KIND_NOUS:
        return nous_refusal_message(access, exc)
    if cred.kind != KIND_SUBSCRIPTION:
        return f"{access.engine} session creation failed ({exc.status}): {vendor_reason(exc.detail)}"
    what = (f"your {access.account} plan's voice allowance is used up" if exc.status in QUOTA_STATUSES
            else f"{access.vendor} refused your {access.account} sign-in for voice")
    if has_key and preference == AUTH_SUBSCRIPTION:
        way_out = (f"Set {access.engine} to use your {access.vendor} API key in Settings → Voice "
                   f"({access.config_key}: api_key)")
    else:
        way_out = f"Add an {access.vendor} API key to keep talking (billed per minute by {access.vendor})"
    return f"{access.engine}: {what} ({exc.status}: {exc.detail}). {way_out}."


T = TypeVar("T")


def open_with_fallback(access: EngineAccess, preference: str, candidates: list[LiveCredential],
                       attempt: Callable[[LiveCredential, float], T], *, api_key_exists: bool,
                       attempt_cap_s: float) -> tuple[T, Optional[dict[str, Any]]]:
    """Run ``attempt(cred, timeout_s)`` with each credential in turn (``candidates`` is never
    empty): under ``auto`` any failure moves on to the next credential (``_moves_on``) while at
    least ``MIN_ATTEMPT_S`` of the start's ``STARTUP_BUDGET_S`` is left; each attempt gets
    ``min(attempt_cap_s, budget left)`` for its request. The last one's failure, a failure with too
    little budget left, or any failure under an explicit pick raises ``RuntimeError``
    (``KeyRejected`` for a rejected key, else ``refusal_message``). Returns the result and, when the
    call moved on, ``{"reason": "quota" | "refused", "status", "detail", "from", "to"}`` (the
    credential kinds of the last move) for the user's notice. ``api_key_exists`` covers a key
    ``preference`` left out, so the message can point at it."""
    deadline = time.monotonic() + STARTUP_BUDGET_S

    def timeout_s() -> float:
        return min(attempt_cap_s, deadline - time.monotonic())

    fallback: Optional[dict[str, Any]] = None
    *earlier, last = candidates
    for cred, following in zip(earlier, candidates[1:]):
        try:
            return attempt(cred, timeout_s()), fallback
        except VendorRefusal as exc:
            if not _moves_on(preference) or deadline - time.monotonic() < MIN_ATTEMPT_S:
                raise _refused(access, preference, cred, exc, api_key_exists) from exc
            quota = exc.status == NOUS_NO_CREDITS if cred.kind == KIND_NOUS else exc.status in QUOTA_STATUSES
            detail = exc.detail if cred.kind == KIND_SUBSCRIPTION else vendor_reason(exc.detail)
            fallback = {"reason": "quota" if quota else "refused", "status": exc.status or None,
                        "detail": detail, "from": cred.kind, "to": following.kind}
            logger.warning("%s: the %s answered %s; this call uses the %s",
                           access.engine, cred.source, exc.status, following.source)
    try:
        return attempt(last, timeout_s()), fallback
    except VendorRefusal as exc:
        raise _refused(access, preference, last, exc, api_key_exists) from exc


def _moves_on(preference: str) -> bool:
    """Whether a failed credential hands the call to the next one: under ``auto`` every failure does
    (a refusal, a spent allowance, a rejected key, a server error, no answer at all), since the user
    asked for whichever credential can take the call; an explicit pick never does. Only ever asked
    about a credential that has a next one."""
    return preference == AUTH_AUTO


def _refused(access: EngineAccess, preference: str, cred: LiveCredential, exc: VendorRefusal,
             api_key_exists: bool) -> RuntimeError:
    logger.warning("%s session creation failed (%s): %s %s", access.engine, cred.source, exc.status, exc.detail)
    if isinstance(exc, VendorUnreachable):
        where = {KIND_NOUS: "the Nous tool gateway", KIND_SUBSCRIPTION: access.account}.get(cred.kind, access.vendor)
        return RuntimeError(f"{access.engine}: could not reach {where} ({exc.detail}). "
                            "Check your connection and try again.")
    if cred.kind == KIND_API_KEY and rejects_key(exc.status, exc.detail):
        return KeyRejected(access.engine, access.vendor, exc.status, vendor_reason(exc.detail), cred.key_name)
    return RuntimeError(refusal_message(access, preference, cred, exc, api_key_exists))
