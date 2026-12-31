"""Native Hermes Mail client for CLI, TUI, and Desktop UIs.

Calls Nous Portal's bearer-authenticated ``POST /api/v1/hermes-mail/control``
route with the user's personal Nous OAuth access token. This module is used
exclusively by human-facing UIs (``hermes mail``, ``/mail`` TUI overlay, and
Hermes Desktop's Mail page) — never exposed as an LLM tool — so human-verified
controls (approving drafts, releasing held mail, changing outbound mode,
verifying trusted senders) stay outside the prompt-injection boundary while
eliminating any need to open the Portal website.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Mapping

import requests

from hermes_cli.nous_account import resolve_nous_portal_base_url
from tools.managed_gateway_auth import read_nous_access_token

DEFAULT_TIMEOUT_SECONDS = 25.0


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
    """Read timed out after sending a request; the action may have been processed."""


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


def hermes_mail_control(
    action: Mapping[str, Any],
    *,
    timeout: float = DEFAULT_TIMEOUT_SECONDS,
    origin_resolver: Callable[[], str] = _default_origin,
    token_resolver: Callable[[], str | None] = _default_token,
    request_fn: Callable[..., Any] = requests.post,
) -> HermesMailControlResponse:
    """Dispatch one Hermes Mail control action on behalf of the signed-in human."""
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
    except requests.ReadTimeout as exc:
        raise HermesMailTimeoutError(
            "Hermes Mail timed out; the action may already have been processed. Refresh status before retrying."
        ) from exc
    except requests.RequestException as exc:
        raise HermesMailUnavailableError(f"Could not reach Hermes Mail: {exc.__class__.__name__}") from exc

    status = int(getattr(response, "status_code", 0) or 0)
    try:
        payload = response.json()
    except ValueError:
        payload = None

    if status == 401:
        raise HermesMailAuthError("Your Nous session expired. Run `hermes login` to sign in again.")

    if status >= 400:
        if isinstance(payload, dict):
            code = str(payload.get("code") or payload.get("error") or f"http_{status}")
            message = str(payload.get("error") or payload.get("error_description") or f"Hermes Mail returned HTTP {status}.")
            raise HermesMailApiError(code, message, status=status)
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
