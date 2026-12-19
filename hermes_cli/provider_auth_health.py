"""Single source of truth for OAuth provider auth health (Codex, Anthropic/Claude, Nous).

Evaluates and restores OAuth grant health into a frozen ``ProviderAuthHealth`` value so every
surface (gateway, Desktop, Ink TUI, classic CLI) projects one canonical state instead of
reimplementing expiry checks, 401 tracking, or refresh probes.

Refresh writes always delegate to each provider's existing locked refresh path, preserving
single-use refresh-token safety across processes and profiles.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from enum import StrEnum
from typing import Any, Optional

logger = logging.getLogger(__name__)

WATCHED_OAUTH_PROVIDERS: tuple[str, ...] = ("openai-codex", "anthropic", "nous")
_PROBE_TIMEOUT_SECONDS = 8.0


class AuthHealthStatus(StrEnum):
    HEALTHY = "healthy"
    REFRESHING = "refreshing"
    STALE = "stale"
    ABSENT = "absent"


class StaleReason(StrEnum):
    REFRESH_REJECTED = "refresh_rejected"
    EXPIRED_NO_REFRESH = "expired_no_refresh"
    API_REJECTED_401 = "api_rejected_401"
    EXTERNAL_REMOVED = "external_removed"
    MISSING_TOKENS = "missing_tokens"


_PROVIDER_FLOW: dict[str, str] = {
    "openai-codex": "device_code",
    "anthropic": "external",
    "nous": "device_code",
}


@dataclass(frozen=True, slots=True)
class ProviderAuthHealth:
    """Frozen auth-health snapshot for one OAuth provider under one profile."""

    provider: str
    provider_label: str
    status: AuthHealthStatus
    reason: Optional[StaleReason] = None
    detail: str = ""
    flow: str = "external"
    cli_command: str = ""
    checked_at: float = 0.0
    profile: Optional[str] = None

    def to_payload(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "provider": self.provider,
            "provider_label": self.provider_label,
            "status": self.status.value,
            "flow": self.flow,
            "cli_command": self.cli_command,
            "checked_at": self.checked_at,
        }
        if self.reason is not None:
            payload["reason"] = self.reason.value
        if self.detail:
            payload["detail"] = self.detail
        if self.profile:
            payload["profile"] = self.profile
        return payload


def _provider_meta(provider: str) -> tuple[str, str, str]:
    from agent.turn_failure_copy import oauth_relogin_command, provider_label_for

    label = provider_label_for(provider) or provider
    flow = _PROVIDER_FLOW.get(provider, "external")
    cli_cmd = oauth_relogin_command(provider)
    return label, flow, cli_cmd


def make_health(
    provider: str,
    status: AuthHealthStatus,
    *,
    reason: Optional[StaleReason] = None,
    detail: str = "",
    profile: Optional[str] = None,
    checked_at: Optional[float] = None,
) -> ProviderAuthHealth:
    label, flow, cli_cmd = _provider_meta(provider)
    return ProviderAuthHealth(
        provider=provider,
        provider_label=label,
        status=status,
        reason=reason,
        detail=detail.strip(),
        flow=flow,
        cli_command=cli_cmd,
        checked_at=time.time() if checked_at is None else checked_at,
        profile=profile,
    )


def _clear_dead_pool_rows(provider: str) -> int:
    """Clear dead/cooldown flags on pool entries after a verified refresh or fresh login."""
    try:
        from agent.credential_pool import load_pool

        pool = load_pool(provider)
        if not pool or not pool.has_credentials():
            return 0
        cleared = 0
        for entry in pool.entries():
            if getattr(entry, "last_status", None) in ("dead", "exhausted", "error"):
                if pool.reset_status(entry.id) is not None:
                    cleared += 1
        return cleared
    except Exception:
        logger.debug("Failed to reset pool status for %s", provider, exc_info=True)
        return 0


def _evaluate_codex(*, attempt_refresh: bool, profile: Optional[str]) -> ProviderAuthHealth:
    from hermes_cli.auth import AuthError, _load_auth_store, _load_provider_state, read_credential_pool
    from hermes_cli.auth_codex import (
        CODEX_ACCESS_TOKEN_REFRESH_SKEW_SECONDS,
        _codex_access_token_is_expiring,
        resolve_codex_runtime_credentials,
    )

    store = _load_auth_store()
    state = _load_provider_state(store, "openai-codex")
    pool_rows = [r for r in read_credential_pool("openai-codex") if isinstance(r, dict) and r.get("auth_type") == "oauth"]
    if not state and not pool_rows:
        return make_health("openai-codex", AuthHealthStatus.ABSENT, profile=profile)

    last_err = state.get("last_auth_error") if isinstance(state, dict) else None
    if isinstance(last_err, dict) and last_err.get("relogin_required"):
        detail = str(last_err.get("message") or "Codex OAuth session expired.")
        return make_health(
            "openai-codex", AuthHealthStatus.STALE,
            reason=StaleReason.REFRESH_REJECTED, detail=detail, profile=profile,
        )

    tokens = state.get("tokens") if isinstance(state, dict) else None
    access = tokens.get("access_token") if isinstance(tokens, dict) else ""
    if access and not _codex_access_token_is_expiring(access, CODEX_ACCESS_TOKEN_REFRESH_SKEW_SECONDS):
        return make_health("openai-codex", AuthHealthStatus.HEALTHY, profile=profile)

    if not attempt_refresh:
        return make_health(
            "openai-codex", AuthHealthStatus.STALE,
            reason=StaleReason.EXPIRED_NO_REFRESH, detail="Codex access token expired.", profile=profile,
        )

    try:
        resolve_codex_runtime_credentials(timeout_seconds=_PROBE_TIMEOUT_SECONDS)
        return make_health("openai-codex", AuthHealthStatus.HEALTHY, profile=profile)
    except AuthError as exc:
        if exc.relogin_required:
            return make_health(
                "openai-codex", AuthHealthStatus.STALE,
                reason=StaleReason.REFRESH_REJECTED, detail=str(exc), profile=profile,
            )
        logger.debug("Transient Codex refresh error during health check: %s", exc)
        return make_health("openai-codex", AuthHealthStatus.HEALTHY, profile=profile)
    except Exception as exc:
        logger.debug("Codex health evaluation error: %s", exc, exc_info=True)
        return make_health("openai-codex", AuthHealthStatus.HEALTHY, profile=profile)


def _anthropic_has_oauth_grant() -> tuple[bool, Optional[dict[str, Any]], bool]:
    """Return ``(has_oauth, primary_creds, has_dead_only)`` without touching API-key-only setups."""
    from agent.anthropic_credentials import read_claude_code_credentials, read_hermes_oauth_credentials
    from hermes_cli.auth import read_credential_pool

    hermes_creds = read_hermes_oauth_credentials()
    claude_creds = read_claude_code_credentials()
    pool_oauth = [
        r for r in read_credential_pool("anthropic")
        if isinstance(r, dict) and r.get("auth_type") == "oauth"
    ]
    if not hermes_creds and not claude_creds and not pool_oauth:
        return False, None, False
    has_live_pool = any(r.get("last_status") != "dead" and r.get("access_token") for r in pool_oauth)
    has_dead_only = bool(pool_oauth) and not has_live_pool and not hermes_creds and not claude_creds
    return True, (hermes_creds or claude_creds), has_dead_only


def _evaluate_anthropic(*, attempt_refresh: bool, profile: Optional[str]) -> ProviderAuthHealth:
    from agent.anthropic_credentials import (
        is_claude_code_token_valid,
        is_terminal_anthropic_refresh_error,
        resolve_anthropic_token,
    )

    has_oauth, creds, has_dead_only = _anthropic_has_oauth_grant()
    if not has_oauth:
        return make_health("anthropic", AuthHealthStatus.ABSENT, profile=profile)
    if has_dead_only:
        return make_health(
            "anthropic", AuthHealthStatus.STALE,
            reason=StaleReason.REFRESH_REJECTED,
            detail="Anthropic OAuth grant requires sign-in again.",
            profile=profile,
        )
    if creds and is_claude_code_token_valid(creds):
        return make_health("anthropic", AuthHealthStatus.HEALTHY, profile=profile)
    if not attempt_refresh:
        return make_health(
            "anthropic", AuthHealthStatus.STALE,
            reason=StaleReason.EXPIRED_NO_REFRESH,
            detail="Anthropic OAuth access token expired.",
            profile=profile,
        )
    try:
        token = resolve_anthropic_token()
        if token:
            return make_health("anthropic", AuthHealthStatus.HEALTHY, profile=profile)
        return make_health(
            "anthropic", AuthHealthStatus.STALE,
            reason=StaleReason.EXPIRED_NO_REFRESH,
            detail="Anthropic OAuth token could not be refreshed.",
            profile=profile,
        )
    except Exception as exc:
        if is_terminal_anthropic_refresh_error(exc):
            return make_health(
                "anthropic", AuthHealthStatus.STALE,
                reason=StaleReason.REFRESH_REJECTED, detail=str(exc), profile=profile,
            )
        logger.debug("Transient Anthropic refresh error during health check: %s", exc, exc_info=True)
        return make_health("anthropic", AuthHealthStatus.HEALTHY, profile=profile)


def _evaluate_nous(*, attempt_refresh: bool, profile: Optional[str]) -> ProviderAuthHealth:
    from hermes_cli.anon_auth import is_guest_state
    from hermes_cli.auth import AuthError, get_provider_auth_state
    from hermes_cli.auth_nous import get_nous_auth_status_local, resolve_nous_runtime_credentials

    state = get_provider_auth_state("nous")
    if not state or is_guest_state(state):
        return make_health("nous", AuthHealthStatus.ABSENT, profile=profile)
    status = get_nous_auth_status_local()
    if status.get("relogin_required"):
        return make_health(
            "nous", AuthHealthStatus.STALE,
            reason=StaleReason.REFRESH_REJECTED,
            detail=str(status.get("last_error") or "Nous Portal sign-in expired."),
            profile=profile,
        )
    if status.get("logged_in") and not status.get("expiring"):
        return make_health("nous", AuthHealthStatus.HEALTHY, profile=profile)
    if not attempt_refresh:
        return make_health(
            "nous", AuthHealthStatus.STALE,
            reason=StaleReason.EXPIRED_NO_REFRESH,
            detail="Nous Portal OAuth token expired.",
            profile=profile,
        )
    try:
        resolve_nous_runtime_credentials(timeout_seconds=_PROBE_TIMEOUT_SECONDS)
        return make_health("nous", AuthHealthStatus.HEALTHY, profile=profile)
    except AuthError as exc:
        if exc.relogin_required:
            return make_health(
                "nous", AuthHealthStatus.STALE,
                reason=StaleReason.REFRESH_REJECTED, detail=str(exc), profile=profile,
            )
        return make_health("nous", AuthHealthStatus.HEALTHY, profile=profile)
    except Exception:
        logger.debug("Transient Nous refresh error during health check", exc_info=True)
        return make_health("nous", AuthHealthStatus.HEALTHY, profile=profile)


def evaluate_provider_auth_health(
    provider: str,
    *,
    attempt_refresh: bool = True,
    profile: Optional[str] = None,
) -> ProviderAuthHealth:
    """Evaluate OAuth health for *provider* in the currently bound profile scope."""
    slug = (provider or "").strip().lower()
    if slug == "openai-codex":
        return _evaluate_codex(attempt_refresh=attempt_refresh, profile=profile)
    if slug == "anthropic":
        return _evaluate_anthropic(attempt_refresh=attempt_refresh, profile=profile)
    if slug == "nous":
        return _evaluate_nous(attempt_refresh=attempt_refresh, profile=profile)
    return make_health(slug, AuthHealthStatus.ABSENT, profile=profile)


def _probe_codex_active(access_token: str, base_url: str) -> tuple[bool, str]:
    from hermes_cli.auth_codex import _codex_http_client, _codex_usage_probe_url
    from hermes_cli.version_info import hermes_user_agent

    url = _codex_usage_probe_url(base_url)
    try:
        with _codex_http_client(timeout=_PROBE_TIMEOUT_SECONDS) as client:
            resp = client.get(
                url,
                headers={
                    "Authorization": f"Bearer {access_token}",
                    "Accept": "application/json",
                    "User-Agent": hermes_user_agent(),
                },
            )
        if resp.status_code in (401, 403):
            return False, f"Codex rejected the token (HTTP {resp.status_code}). Sign in again."
        return True, ""
    except Exception as exc:
        logger.debug("Codex active probe transport error (treating as non-terminal): %s", exc, exc_info=True)
        return True, ""


def _probe_anthropic_active(access_token: str) -> tuple[bool, str]:
    import httpx

    try:
        with httpx.Client(timeout=_PROBE_TIMEOUT_SECONDS) as client:
            resp = client.get(
                "https://api.anthropic.com/v1/models",
                headers={
                    "Authorization": f"Bearer {access_token}",
                    "anthropic-version": "2023-06-01",
                    "anthropic-beta": "oauth-2025-04-20",
                    "Accept": "application/json",
                },
            )
        if resp.status_code in (401, 403):
            return False, f"Anthropic rejected the OAuth token (HTTP {resp.status_code}). Sign in again."
        return True, ""
    except Exception as exc:
        logger.debug("Anthropic active probe transport error (treating as non-terminal): %s", exc, exc_info=True)
        return True, ""


def verify_and_restore_provider_auth(
    provider: str,
    *,
    newly_minted: bool = False,
    profile: Optional[str] = None,
) -> ProviderAuthHealth:
    """Hybrid verification used by manual ``provider.auth.refresh`` and post-OAuth completion.

    - ``newly_minted=True`` (in-app sign-in just completed): clear dead pool flags and return
      healthy immediately without an extra network round-trip.
    - ``newly_minted=False`` (manual Refresh click): re-read store, refresh if due, run a
      lightweight read-only active probe so a server-revoked token never false-greens, and
      clear dead pool flags only when accepted.
    """
    slug = (provider or "").strip().lower()
    if newly_minted:
        _clear_dead_pool_rows(slug)
        return make_health(slug, AuthHealthStatus.HEALTHY, profile=profile)

    if slug == "openai-codex":
        from hermes_cli.auth import AuthError
        from hermes_cli.auth_codex import resolve_codex_runtime_credentials

        try:
            creds = resolve_codex_runtime_credentials(timeout_seconds=_PROBE_TIMEOUT_SECONDS)
        except AuthError as exc:
            return make_health(
                slug, AuthHealthStatus.STALE,
                reason=StaleReason.REFRESH_REJECTED if exc.relogin_required else StaleReason.API_REJECTED_401,
                detail=str(exc), profile=profile,
            )
        ok, err = _probe_codex_active(creds["api_key"], creds.get("base_url") or "")
        if not ok:
            return make_health(slug, AuthHealthStatus.STALE, reason=StaleReason.API_REJECTED_401, detail=err, profile=profile)
        _clear_dead_pool_rows(slug)
        return make_health(slug, AuthHealthStatus.HEALTHY, profile=profile)

    if slug == "anthropic":
        from agent.anthropic_credentials import resolve_anthropic_token

        has_oauth, _, _ = _anthropic_has_oauth_grant()
        if not has_oauth:
            return make_health(slug, AuthHealthStatus.ABSENT, profile=profile)
        token = (resolve_anthropic_token() or "").strip()
        if not token:
            return make_health(
                slug, AuthHealthStatus.STALE,
                reason=StaleReason.MISSING_TOKENS,
                detail="No usable Anthropic OAuth token found. Sign in again.",
                profile=profile,
            )
        ok, err = _probe_anthropic_active(token)
        if not ok:
            return make_health(slug, AuthHealthStatus.STALE, reason=StaleReason.API_REJECTED_401, detail=err, profile=profile)
        _clear_dead_pool_rows(slug)
        return make_health(slug, AuthHealthStatus.HEALTHY, profile=profile)

    if slug == "nous":
        health = _evaluate_nous(attempt_refresh=True, profile=profile)
        if health.status == AuthHealthStatus.HEALTHY:
            _clear_dead_pool_rows(slug)
        return health

    return evaluate_provider_auth_health(slug, attempt_refresh=True, profile=profile)
