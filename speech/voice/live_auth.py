"""Which credential a live voice engine runs on: the user's subscription sign-in or an API key.

``voice.<engine>.auth`` (``gpt_live`` and ``grok_live``; Gemini Live has no subscription path):

* ``auto`` (default) — the subscription sign-in first, because the user already pays for it, then
  the API key when the plan refuses the call or its voice allowance is used up;
* ``subscription`` — the sign-in only; a refusal says how to switch to the key instead;
* ``api_key`` — the key only, the sign-in is never tried.

Every engine shares this order and this copy; each engine module only says how to read its two
credentials and how to open a session with one (``open_with_fallback``'s ``attempt``).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Callable, Optional, TypeVar

logger = logging.getLogger(__name__)

AUTH_AUTO = "auto"
AUTH_SUBSCRIPTION = "subscription"
AUTH_API_KEY = "api_key"
AUTH_MODES = (AUTH_AUTO, AUTH_SUBSCRIPTION, AUTH_API_KEY)

KIND_SUBSCRIPTION = "subscription"
KIND_API_KEY = "api_key"

# A plan answers a call it does not cover (expired or revoked sign-in, no voice on the plan) with
# 400/401/403 (xAI says 400 "Incorrect API key provided" for a bad bearer), a spent allowance with 429.
REFUSED_STATUSES = frozenset({400, 401, 403})
QUOTA_STATUSES = frozenset({429})

_ORDER = {
    AUTH_AUTO: (KIND_SUBSCRIPTION, KIND_API_KEY),
    AUTH_SUBSCRIPTION: (KIND_SUBSCRIPTION,),
    AUTH_API_KEY: (KIND_API_KEY,),
}


@dataclass(frozen=True)
class LiveCredential:
    bearer: str
    base_url: str
    kind: str  # KIND_SUBSCRIPTION | KIND_API_KEY
    source: str  # what status shows ("ChatGPT subscription", "xAI API key"); never the credential


@dataclass(frozen=True)
class EngineAccess:
    """How an engine's two credential kinds are named to the user."""

    engine: str  # "GPT-Live"
    account: str  # the sign-in: "ChatGPT", "your xAI account (SuperGrok / X Premium+)"
    vendor: str  # whose API key: "OpenAI"
    config_key: str  # "voice.gpt_live.auth"
    sign_in: str  # the CLI sign-in: "hermes auth add openai-codex"


class VendorRefusal(Exception):
    """The vendor answered a session request with an HTTP error."""

    def __init__(self, status: int, detail: str):
        super().__init__(f"{status}: {detail}")
        self.status = status
        self.detail = detail


def auth_preference(section: dict[str, Any]) -> str:
    """``voice.<engine>.auth``; unset or unknown means ``auto``."""
    raw = str(section.get("auth") or "").strip().lower().replace("-", "_")
    return raw if raw in AUTH_MODES else AUTH_AUTO


def ordered(preference: str, subscription: Optional[LiveCredential],
            api_key: Optional[LiveCredential]) -> list[LiveCredential]:
    """The credentials to try, in ``preference`` order, skipping the ones that do not exist."""
    by_kind = {KIND_SUBSCRIPTION: subscription, KIND_API_KEY: api_key}
    return [cred for kind in _ORDER[preference] if (cred := by_kind[kind]) and cred.bearer]


def access_status(access: EngineAccess, preference: str, subscription: Optional[LiveCredential],
                  api_key: Optional[LiveCredential], missing_reason: str) -> dict[str, Any]:
    """The non-secret status fields every engine reports: the preference, which credentials exist,
    the one the next call starts on, and why none can when none can."""
    candidates = ordered(preference, subscription, api_key)
    has_sub = bool(subscription and subscription.bearer)
    has_key = bool(api_key and api_key.bearer)
    if candidates:
        reason = None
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
        "credentials": {"subscription": has_sub, "api_key": has_key},
    }


def refusal_message(access: EngineAccess, preference: str, cred: LiveCredential, exc: VendorRefusal,
                    has_key: bool) -> str:
    """What the user reads when the call cannot start, naming the way out."""
    if cred.kind != KIND_SUBSCRIPTION:
        return f"{access.engine} session creation failed ({exc.status}): {exc.detail}"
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
                       attempt: Callable[[LiveCredential], T], *,
                       api_key_exists: bool) -> tuple[T, Optional[dict[str, Any]]]:
    """Run ``attempt`` with each credential in turn (``candidates`` is never empty): a subscription
    the plan refuses or has spent moves on to the API key (``auto`` lists both); anything else, or
    the last one, raises ``RuntimeError`` with ``refusal_message``. Returns the result and, when the
    call moved off the subscription, ``{"reason": "quota" | "refused", "status", "detail"}`` for the
    user's notice. ``api_key_exists`` covers a key ``preference`` left out, so the message can
    point at it."""
    fallback: Optional[dict[str, Any]] = None
    *earlier, last = candidates
    for cred, following in zip(earlier, candidates[1:]):
        try:
            return attempt(cred), fallback
        except VendorRefusal as exc:
            if cred.kind != KIND_SUBSCRIPTION or exc.status not in REFUSED_STATUSES | QUOTA_STATUSES:
                raise _refused(access, preference, cred, exc, api_key_exists) from exc
            fallback = {"reason": "quota" if exc.status in QUOTA_STATUSES else "refused",
                        "status": exc.status, "detail": exc.detail}
            logger.warning("%s: the %s answered %s; this call uses the %s",
                           access.engine, cred.source, exc.status, following.source)
    try:
        return attempt(last), fallback
    except VendorRefusal as exc:
        raise _refused(access, preference, last, exc, api_key_exists) from exc


def _refused(access: EngineAccess, preference: str, cred: LiveCredential, exc: VendorRefusal,
             api_key_exists: bool) -> RuntimeError:
    logger.warning("%s session creation failed (%s): %s %s", access.engine, cred.source, exc.status, exc.detail)
    return RuntimeError(refusal_message(access, preference, cred, exc, api_key_exists))
