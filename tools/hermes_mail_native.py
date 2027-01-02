"""Native Hermes Mail client for CLI, TUI, and Desktop UIs.

Calls Nous Portal's bearer-authenticated ``POST /api/v1/hermes-mail/control``
route with the user's personal Nous OAuth access token. This module is used
exclusively by human-facing UIs (``hermes mail``, ``/mail`` TUI overlay, and
Hermes Desktop's Mail page) — never exposed as an LLM tool.

Every action except a read is a person's decision (approving drafts, releasing
held mail, changing outbound mode, verifying trusted senders), so it is refused
in a process a Hermes turn started (``agent.turn_lineage``), PTY or not. That
marker is lineage, not confinement: a command that strips it, or calls the
Portal with the stored token itself, is only stopped by a step-up on the Portal.
"""

from __future__ import annotations

import ssl
from dataclasses import dataclass
from typing import Any, Callable, Mapping

import requests
from urllib3.exceptions import NewConnectionError

from agent.turn_lineage import launched_by_hermes_turn
from hermes_cli.nous_account import resolve_nous_portal_base_url
from tools.managed_gateway_auth import read_nous_access_token

DEFAULT_TIMEOUT_SECONDS = 25.0

# The Portal contract's actions that change nothing, so a lost answer is safe to ask for again.
_READ_KINDS = frozenset({
    "status", "sync_state", "list_threads", "get_thread", "list_drafts", "access_list_list",
    "calendar_agenda", "smart_labels_get", "get_attachment_url", "subscribe_link",
})
# A proxy's answers (and the Portal's own ``outcome_unknown``) that do not say whether the action ran.
_AMBIGUOUS_STATUSES = frozenset({502, 503, 504})
_OUTCOME_UNKNOWN = (
    "Could not confirm whether Hermes Mail completed this action — "
    "check status or Sent mail before trying again."
)
AGENT_REFUSAL = (
    "Only a person can do this in Hermes Mail, and this command was started by a Hermes agent. "
    "Run `hermes mail` in your own terminal or open Mail in Hermes Desktop."
)
# A 404 whose body is not JSON is the Portal's catch-all not-found page rather than a typed
# refusal: the /api/v1/hermes-mail/* route family is not registered in the deployed build yet.
# Nothing the client can do fixes that, so report it as unavailable-for-now, not as a fault.
HERMES_MAIL_NOT_ENABLED = (
    "Hermes Mail is not available on this Portal deployment yet. "
    "It starts working once the Portal ships the Hermes Mail routes; nothing is wrong with your account."
)


class HermesMailError(RuntimeError):
    """Base error for native Hermes Mail operations."""


class HermesMailAuthError(HermesMailError):
    """User is not signed in to Nous Portal or the session is unauthorized."""


class HermesMailApiError(HermesMailError):
    """Typed refusal returned by the Portal Hermes Mail control route."""

    def __init__(self, code: str, message: str, *, status: int) -> None:
        super().__init__(message)
        self.code = code
        self.status = status


class HermesMailUnavailableError(HermesMailError):
    """Network or transport failure talking to the Portal control route."""


class HermesMailTimeoutError(HermesMailUnavailableError):
    """No usable answer to an action that may already have been processed; never replay it blindly."""


@dataclass(frozen=True)
class HermesMailControlResponse:
    """Normalized answer from ``POST /api/v1/hermes-mail/control``."""

    view: dict[str, Any] | None = None
    links: dict[str, Any] | None = None
    expires_at: str | None = None
    sync_state: dict[str, int] | None = None


def _default_origin() -> str:
    return resolve_nous_portal_base_url().rstrip("/")


def _default_token() -> str | None:
    token = read_nous_access_token()
    return token.strip() if isinstance(token, str) and token.strip() else None


def _never_sent(exc: requests.RequestException) -> bool:
    """True when the connection itself failed, so the Portal cannot have seen the request."""
    if isinstance(exc, (requests.ConnectTimeout, requests.exceptions.ProxyError)):
        return True
    cause = exc.args[0] if exc.args else None
    reason = getattr(cause, "reason", cause)
    if isinstance(reason, NewConnectionError):
        return True
    # Only a rejected certificate: OpenSSL also reports a connection dropped mid-answer as an SSL error.
    return any(isinstance(arg, ssl.SSLCertVerificationError) for arg in getattr(reason, "args", ()))


def _transport_error(exc: requests.RequestException, *, is_read: bool) -> HermesMailUnavailableError:
    lost_answer = isinstance(exc, (
        requests.Timeout, requests.ConnectionError,
        requests.exceptions.ChunkedEncodingError, requests.exceptions.ContentDecodingError,
    ))
    if lost_answer and not is_read and not _never_sent(exc):
        return HermesMailTimeoutError(_OUTCOME_UNKNOWN)
    return HermesMailUnavailableError(f"Could not reach Hermes Mail: {exc.__class__.__name__}")


def hermes_mail_control(
    action: Mapping[str, Any],
    *,
    timeout: float = DEFAULT_TIMEOUT_SECONDS,
    origin_resolver: Callable[[], str] = _default_origin,
    token_resolver: Callable[[], str | None] = _default_token,
    request_fn: Callable[..., Any] = requests.post,
    allow_inherited_turn_env: bool = False,
) -> HermesMailControlResponse:
    """Dispatch one Hermes Mail control action on behalf of the signed-in human."""
    is_read = action.get("kind") in _READ_KINDS
    if not is_read and not allow_inherited_turn_env and launched_by_hermes_turn():
        raise HermesMailApiError("human_required", AGENT_REFUSAL, status=403)
    token = token_resolver()
    if not token:
        raise HermesMailAuthError("Sign in to Nous first (`hermes login`) to use Hermes Mail.")

    url = f"{origin_resolver().rstrip('/')}/api/v1/hermes-mail/control"
    headers = {
        "Authorization": f"Bearer {token}",
        "Content-Type": "application/json",
        "Accept": "application/json",
    }
    try:
        response = request_fn(url, headers=headers, json=dict(action), timeout=timeout)
    except requests.RequestException as exc:
        raise _transport_error(exc, is_read=is_read) from exc

    status = int(getattr(response, "status_code", 0) or 0)
    try:
        payload = response.json()
    except ValueError:
        payload = None

    if status == 401:
        raise HermesMailAuthError("Your Nous session expired. Run `hermes login` to sign in again.")

    unreadable_answer = status < 400 and not isinstance(payload, dict)
    structured_code = payload.get("code") if isinstance(payload, dict) else None
    ambiguous_gateway_status = status in _AMBIGUOUS_STATUSES and (
        not isinstance(payload, dict) or structured_code == "outcome_unknown"
    )
    if not is_read and (ambiguous_gateway_status or unreadable_answer):
        raise HermesMailTimeoutError(_OUTCOME_UNKNOWN)

    if status >= 400:
        if isinstance(payload, dict):
            code = str(payload.get("code") or payload.get("error") or f"http_{status}")
            message = str(payload.get("error") or payload.get("error_description") or f"Hermes Mail returned HTTP {status}.")
            raise HermesMailApiError(code, message, status=status)
        if status == 404:
            # An unparsed 404 body is the catch-all page, not a missing resource or a typed refusal.
            raise HermesMailApiError("not_enabled", HERMES_MAIL_NOT_ENABLED, status=status)
        raise HermesMailApiError(f"http_{status}", f"Hermes Mail returned HTTP {status}.", status=status)

    if not isinstance(payload, dict):
        raise HermesMailUnavailableError("Hermes Mail returned an unexpected response.")

    view = payload.get("view") if isinstance(payload.get("view"), dict) else None
    links = payload.get("links") if isinstance(payload.get("links"), dict) else None
    expires_at = payload.get("expiresAt") if isinstance(payload.get("expiresAt"), str) else None
    sync_state = payload.get("syncState") if isinstance(payload.get("syncState"), dict) else None
    return HermesMailControlResponse(
        view=view,
        links=links,
        expires_at=expires_at,
        sync_state=sync_state,
    )


def hermes_mail_status(**kwargs: Any) -> HermesMailControlResponse:
    """Fetch the user's complete Hermes Mail workspace status."""
    return hermes_mail_control({"kind": "status"}, **kwargs)


def hermes_mail_claim(username: str, **kwargs: Any) -> HermesMailControlResponse:
    """Claim the user's permanent Hermes Mail address."""
    return hermes_mail_control({"kind": "claim", "username": username.strip()}, **kwargs)
