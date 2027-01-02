"""PKCE browser sign-in coordination for the dashboard OAuth router.

A provider profile's ``start_pkce_login`` opens a loopback listener; the sign-in then finishes
either through that callback (the ``_profile_pkce_poller`` thread) or through a pasted code/URL
(``POST .../submit``). This module owns that lifecycle so ``web_routers/oauth.py`` keeps only
request validation and response shaping:

- every provider lookup, token exchange and credential save runs in the session's owning
  profile, the waits and the exchange under the lock-free ``_config_profile_scope`` (never the
  process-wide ``_profile_scope`` lock across blocking I/O) and the save under ``_profile_scope``;
- completion has ONE owner. The plugin session allows a single code exchange; whoever holds the
  resulting tokens settles the session (``approved``), exactly once. A duplicate ``/submit``, or a
  caller that loses the exchange to the other path, never writes the session: it waits for the
  owner's result and reports it. A submit that starts first reserves completion, which also stops
  the loopback wait;
- the owner claims the save under ``_oauth_sessions_lock`` but runs ``on_complete`` and provider
  activation with that lock released, so ``/poll`` and ``DELETE`` on other sessions never wait for
  a plugin's credential write. The session reads ``pending`` until the save settles it.

It also carries the account disconnect those provider plugins declare (``disconnect_account``).
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import re
import threading
import time
from typing import Any, Callable, Optional

from fastapi import HTTPException

from hermes_cli.web_deps import late
from hermes_cli.web_routers._common import sign_in_error
from hermes_cli.web_server_oauth import _new_oauth_session, _oauth_sessions_lock, _start_poller

_log = logging.getLogger("hermes_cli.web_server")

_profile_scope = late("_profile_scope", "hermes_cli.web_server_profiles")
_config_profile_scope = late("_config_profile_scope", "hermes_cli.web_server_profiles")
_profile_pkce_poller = late("_profile_pkce_poller", "hermes_cli.web_server_oauth")

ALREADY_EXCHANGED = "oauth_already_exchanged"
# Session keys (private: the poll route never reads them).
_CLAIM = "_pkce_claimed"   # "submit" once a manual submit reserved completion
_DEFERRED_FAILURE = "_pkce_deferred_failure"  # callback failure waiting for submit handoff
_DONE = "_pkce_done"       # threading.Event, set once the owner settled the session
_RESULT = "_pkce_result"   # the owner's /submit-shaped result
_SAVING = "_pkce_saving"   # True while the owner runs on_complete outside the sessions lock

# Optional Accounts-card presentation keys a provider profile may declare in ``account_card``;
# each passes through ``GET /api/providers/oauth`` only when set (and, for URLs, http(s)).
_CARD_TEXT_KEYS = (
    "description", "subtitle", "plan_notice", "connections_label", "sign_in_label", "sign_out_label",
    "sign_out_confirm", "disconnect_label", "disconnect_confirm",
)
_ENV_KEY_RE = re.compile(r"^[A-Z][A-Z0-9_]*$")
_SLUG_RE = re.compile(r"^[a-z0-9][a-z0-9._-]*$")
_VALID_CARD_FLOWS = frozenset({"api_key", "device_code", "pkce", "external"})


def _http_url(value: Any) -> Optional[str]:
    if isinstance(value, str) and value.strip().lower().startswith(("https://", "http://")):
        return value.strip()
    return None


def valid_env_key(value: Any) -> Optional[str]:
    """Return a normalized uppercase env-var name, or None if invalid."""
    if not isinstance(value, str):
        return None
    stripped = value.strip()
    return stripped if _ENV_KEY_RE.match(stripped) else None


def valid_card_after(value: Any) -> Optional[str]:
    """Return a normalized lowercase provider slug anchor for card ordering, or None if invalid."""
    if not isinstance(value, str):
        return None
    stripped = value.strip().lower()
    return stripped if _SLUG_RE.match(stripped) else None


def normalize_card_flow(value: Any, *, default: str) -> str:
    """Return a validated account-card flow name, falling back to *default*."""
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in _VALID_CARD_FLOWS:
            return normalized
    return default


def account_card_extras(card: dict[str, Any]) -> dict[str, Any]:
    """The validated optional presentation metadata from a profile's ``account_card`` (empty
    when it declares none, so cards without these keys are unchanged)."""
    extras: dict[str, Any] = {}
    if card.get("split_sign_out") is True:
        extras["split_sign_out"] = True
    for key in _CARD_TEXT_KEYS:
        value = card.get(key)
        if isinstance(value, str) and value.strip():
            extras[key] = value.strip()
    env_key = valid_env_key(card.get("env_key"))
    if env_key:
        extras["env_key"] = env_key
    after = valid_card_after(card.get("after"))
    if after:
        extras["after"] = after
    url = _http_url(card.get("connections_url"))
    if url:
        extras["connections_url"] = url
    links = [
        {"label": item["label"].strip(), "url": _http_url(item.get("url"))}
        for item in (card.get("links") if isinstance(card.get("links"), list) else [])
        if isinstance(item, dict) and isinstance(item.get("label"), str) and item["label"].strip()
        and _http_url(item.get("url"))
    ]
    if links:
        extras["links"] = links
    return extras


def pkce_login_profile(provider_id: str):
    """The registered provider profile that owns an in-app PKCE browser sign-in, or None."""
    from providers import get_provider_profile
    prof = get_provider_profile(provider_id)
    if prof is None or not callable(getattr(prof, "start_pkce_login", None)):
        return None
    return prof


async def start(provider_id: str, profile: Optional[str]) -> dict[str, Any]:
    """Start a profile-owned PKCE loopback sign-in, spawn its callback waiter, return the /start body."""
    def _begin():
        with _profile_scope(profile):
            prof = pkce_login_profile(provider_id)
            return (prof, prof.start_pkce_login()) if prof is not None else (None, None)

    prof, started = await asyncio.to_thread(_begin)
    if prof is None or not started:
        raise HTTPException(status_code=400, detail=f"Provider {provider_id} does not support PKCE flow")
    if isinstance(started, dict):
        pkce_session, on_complete = started["session"], started.get("on_complete")
    else:
        pkce_session, on_complete = started, None
    sid, sess = _new_oauth_session(provider_id, "pkce", profile=profile)
    expires_in = int(getattr(pkce_session, "expires_in", 600) or 600)
    poll_interval = int(getattr(pkce_session, "poll_interval", 2) or 2)
    with _oauth_sessions_lock:
        sess.update({
            "_provider_profile": prof, "_pkce_session": pkce_session, "_on_pkce_complete": on_complete,
            "expires_at": time.time() + expires_in, _DONE: threading.Event(),
        })
    _start_poller(_profile_pkce_poller, sid, prefix="oauth-pkce")
    return {
        "session_id": sid, "flow": "pkce", "auth_url": pkce_session.auth_url,
        "expires_in": expires_in, "poll_interval": poll_interval,
    }


def close(sess: dict[str, Any]) -> None:
    """Shut a cancelled session's loopback listener (best effort)."""
    pkce_session = sess.get("_pkce_session")
    if pkce_session is not None:
        with contextlib.suppress(Exception):
            pkce_session.close()


def _outcome(sess: dict[str, Any]) -> dict[str, Any]:
    """The session's current verdict as a /submit body. Caller holds ``_oauth_sessions_lock``."""
    status = sess.get("status")
    if status != "approved" and sess.get("cancelled"):
        status = "cancelled"  # a save that finished stays approved even if a cancel landed during it
    if status == "approved":
        return {"ok": True, "status": "approved", "account_email": sess.get("account_email")}
    message = sess.get("error_message") or (
        "OAuth session was cancelled." if status == "cancelled" else "Sign-in has not completed.")
    return {"ok": False, "status": status or "cancelled", "message": sign_in_error(message)}


def _publish(sess: dict[str, Any]) -> dict[str, Any]:
    """Record the owner's verdict and wake every waiter. Caller holds ``_oauth_sessions_lock``."""
    result = sess[_RESULT] = _outcome(sess)
    done = sess.get(_DONE)
    if done is not None:
        done.set()
    return result


def _settle_failure(sess: dict[str, Any], status: str, message: str, *, owner: str) -> dict[str, Any]:
    """Mark a still-pending session failed, unless another owner reserved completion or it settled."""
    with _oauth_sessions_lock:
        claimed = sess.get(_CLAIM)
        if (claimed and claimed != owner) or sess.get(_SAVING):
            if owner == "callback" and claimed == "submit" and not sess.get(_SAVING):
                # Callback won the exchange before submit noticed ALREADY_EXCHANGED; hand the
                # failure over so submit publishes it once it transfers ownership to "callback".
                sess[_DEFERRED_FAILURE] = (status, message)
            return _outcome(sess)
        if not sess.get("cancelled") and sess.get("status") == "pending":
            sess["status"] = status
            sess["error_message"] = message
        return _publish(sess)


def finish(sess: dict[str, Any], tokens: dict[str, Any]) -> dict[str, Any]:
    """Persist the exchanged tokens in the owning profile and approve the session, exactly once.

    Only the single successful exchanger reaches here. It claims the save under the sessions lock
    (a session cancelled before this point is never saved or activated), then runs ``on_complete``
    and activation under the owning profile's scope only, and re-takes the sessions lock to settle.
    """
    with _oauth_sessions_lock:
        if sess.get("cancelled") or sess.get("status") != "pending" or sess.get(_SAVING):
            if sess.get("cancelled") and sess.get("status") == "pending" and not sess.get(_SAVING):
                sess["status"] = "cancelled"
            return _publish(sess)
        sess[_SAVING] = True  # status stays "pending" for /poll until the save settles
    on_complete = sess.get("_on_pkce_complete")
    meta: dict[str, Any] = {}
    error: Optional[Exception] = None
    try:
        with _profile_scope(sess.get("profile")):
            meta = dict(on_complete(tokens) or {}) if callable(on_complete) else {}
            from hermes_cli.auth import mark_provider_active_if_unset

            mark_provider_active_if_unset(sess["provider"])
    except Exception as exc:  # health: allow BLE001 -- plugin save errors surface on the session
        _log.exception("oauth/pkce: %s credential save failed", sess.get("provider"))
        error = exc
    with _oauth_sessions_lock:
        sess.pop(_SAVING, None)
        if error is not None:
            sess["status"], sess["error_message"] = "error", str(error)
        else:
            email = meta.get("account_email") or meta.get("email")
            if email:
                sess["account_email"] = email
            sess["status"] = "approved"
            _log.info("oauth/pkce: %s login completed (session=%s)", sess.get("provider"), sess.get("session_id"))
        return _publish(sess)


def _await_owner(sess: dict[str, Any]) -> dict[str, Any]:
    """A caller that does not own completion: wait for the owner's verdict, never write the session."""
    with _oauth_sessions_lock:
        if sess.get(_RESULT) is not None:
            return dict(sess[_RESULT])
        if sess.get("status") != "pending" or (sess.get("cancelled") and not sess.get(_SAVING)):
            return _outcome(sess)
        done = sess.get(_DONE)
        remaining = max(1.0, float(sess.get("expires_at") or 0) - time.time())
    if done is not None:
        done.wait(timeout=remaining)
    with _oauth_sessions_lock:
        return dict(sess[_RESULT]) if sess.get(_RESULT) is not None else _outcome(sess)


def _error_code(exc: BaseException) -> str:
    return str(getattr(exc, "code", "") or "")


async def submit(sess: dict[str, Any], code: str) -> dict[str, Any]:
    """Finish a pending session from a pasted code or callback URL (the /submit body)."""
    with _oauth_sessions_lock:
        owner = not (sess.get(_CLAIM) or sess.get("cancelled") or sess.get("status") != "pending")
        if owner:
            sess[_CLAIM] = "submit"
    if not owner:
        return await asyncio.to_thread(_await_owner, sess)
    pkce_session = sess["_pkce_session"]

    def _exchange() -> dict[str, Any]:
        with _config_profile_scope(sess.get("profile")):
            return pkce_session.submit_code(code)

    try:
        tokens = await asyncio.to_thread(_exchange)
    except Exception as exc:  # health: allow BLE001 -- HTTP boundary surfaces plugin OAuth errors to UI
        if _error_code(exc) == ALREADY_EXCHANGED:  # the loopback callback won the exchange
            deferred: Optional[tuple[str, str]] = None
            with _oauth_sessions_lock:
                if sess.get(_CLAIM) == "submit":
                    sess[_CLAIM] = "callback"
                    deferred = sess.pop(_DEFERRED_FAILURE, None)
            if deferred is not None:
                return _settle_failure(sess, deferred[0], deferred[1], owner="callback")
            return await asyncio.to_thread(_await_owner, sess)
        _log.exception("oauth/submit: %s failed", sess.get("provider"))
        return _settle_failure(sess, "error", str(exc), owner="submit")
    return await asyncio.to_thread(finish, sess, tokens)


def wait_for_callback(session_id: str, sess: dict[str, Any]) -> bool:
    """``_profile_pkce_poller`` body: serve the loopback callback in the owning profile, then settle.

    Always returns False: this body settles the session itself, so the poller wrapper must not.
    """
    from hermes_cli.auth_oauth_pkce_plugin import OAuthLoginCancelled

    pkce_session = sess.get("_pkce_session")
    if pkce_session is None:
        return False

    def _stop() -> bool:
        with _oauth_sessions_lock:
            return bool(sess.get("cancelled") or sess.get("status") != "pending" or sess.get(_CLAIM))

    try:
        with _config_profile_scope(sess.get("profile")):
            tokens = pkce_session.wait_for_callback(cancelled=_stop)
    except OAuthLoginCancelled as exc:
        _settle_failure(sess, "denied", str(exc), owner="callback")
        return False
    except Exception as exc:  # health: allow BLE001 -- the poller thread has no caller; the UI reads status
        if _error_code(exc) == ALREADY_EXCHANGED:  # a manual submit won the exchange
            return False
        from hermes_cli.observability.shared_metrics_setup import note_oauth_failure
        _log.warning("provider-pkce callback failed (session=%s): %s", session_id, exc)
        note_oauth_failure(sess, exc)
        _settle_failure(sess, "error", str(exc), owner="callback")
        return False
    if tokens is None:
        with _oauth_sessions_lock:
            if sess.get("cancelled") and sess.get("status") == "pending":
                sess["status"] = "cancelled"
        return False
    finish(sess, tokens)
    return False


def disconnect_account(
    disconnect_fn: Callable[..., Any], provider_id: str, provider_name: str, mode: Optional[str], sub: Optional[str],
    *, http_error: Callable[[int, str], HTTPException],
) -> dict[str, Any]:
    """Run a provider profile's ``disconnect_account`` (``sign_out`` keeps the grant, ``disconnect``
    revokes it) and shape the DELETE body; ``http_error`` builds the router's 409/500 replies."""
    action_mode = str(mode or "disconnect").strip().lower()
    if action_mode not in ("disconnect", "sign_out"):
        raise HTTPException(400, f"Unsupported disconnect mode: {action_mode}")
    try:
        outcome = dict(disconnect_fn(mode=action_mode, sub=sub) or {})
    except HTTPException:
        raise
    except (OSError, RuntimeError, ValueError):
        _log.exception("disconnect %s failed", provider_id)
        raise http_error(500, provider_name)
    from hermes_cli.auth_plugin_providers import disconnect_refusal

    if refused := disconnect_refusal(outcome, provider_name):
        kind, message = refused
        raise HTTPException(400, message) if kind == "inherited_from_default" else http_error(409, provider_name)
    removed_subs = outcome.get("removed_subs") or []
    if revoke_error := outcome.get("revoke_error"):
        revoke_error = sign_in_error(revoke_error)
    _log.info("oauth/disconnect: %s (mode=%s, revoked=%s)", provider_id, action_mode, outcome.get("revoked"))
    return {
        "ok": True, "provider": provider_id, "mode": outcome.get("mode", action_mode),
        "revoked": bool(outcome.get("revoked", False)), "revoke_error": revoke_error,
        "connections_url": outcome.get("connections_url"), "removed_subs": list(removed_subs),
    }
