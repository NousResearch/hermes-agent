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
from typing import Any, Literal, Optional

logger = logging.getLogger(__name__)

WATCHED_OAUTH_PROVIDERS: tuple[str, ...] = ("openai-codex", "anthropic", "nous")
_PROBE_TIMEOUT_SECONDS = 8.0
_MAX_DETAIL_CHARS = 240

ProbeOutcome = Literal["accepted", "rejected", "unknown"]


class TransientAuthEvalError(RuntimeError):
    """Raised when background health evaluation hits a transient I/O or network failure."""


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
    PROBE_UNREACHABLE = "probe_unreachable"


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


def _bound_detail(text: str) -> str:
    clean = " ".join((text or "").strip().split())
    if len(clean) <= _MAX_DETAIL_CHARS:
        return clean
    return clean[: _MAX_DETAIL_CHARS - 1] + "…"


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
    norm_profile = (profile or "").strip()
    if norm_profile == "default":
        norm_profile = ""
    return ProviderAuthHealth(
        provider=provider,
        provider_label=label,
        status=status,
        reason=reason,
        detail=_bound_detail(detail),
        flow=flow,
        cli_command=cli_cmd,
        checked_at=time.time() if checked_at is None else checked_at,
        profile=norm_profile or None,
    )


def _evaluate_codex(
    *, attempt_refresh: bool, profile: Optional[str], raise_on_transient: bool = False
) -> ProviderAuthHealth:
    from agent.credential_pool import AUTH_TYPE_OAUTH
    from hermes_cli.auth import AuthError, _load_auth_store, _load_provider_state, read_credential_pool
    from hermes_cli.auth_codex import (
        CODEX_ACCESS_TOKEN_REFRESH_SKEW_SECONDS,
        _codex_access_token_is_expiring,
        resolve_codex_runtime_credentials,
    )

    store = _load_auth_store()
    state = _load_provider_state(store, "openai-codex")
    pool_rows = [
        r for r in read_credential_pool("openai-codex")
        if isinstance(r, dict) and r.get("auth_type") == AUTH_TYPE_OAUTH
    ]
    if not state and not pool_rows:
        return make_health("openai-codex", AuthHealthStatus.ABSENT, profile=profile)

    last_err = state.get("last_auth_error") if isinstance(state, dict) else None
    if isinstance(last_err, dict) and last_err.get("relogin_required"):
        detail = str(last_err.get("message") or "Codex OAuth session expired.")
        return make_health(
            "openai-codex", AuthHealthStatus.STALE,
            reason=StaleReason.REFRESH_REJECTED, detail=detail, profile=profile,
        )

    # Read-only check honors both singleton tokens and pool-only Codex OAuth rows.
    try:
        ro_creds = resolve_codex_runtime_credentials(refresh_if_expiring=False, read_only=True)
        access = str(ro_creds.get("api_key") or "").strip()
        if access and not _codex_access_token_is_expiring(access, CODEX_ACCESS_TOKEN_REFRESH_SKEW_SECONDS):
            return make_health("openai-codex", AuthHealthStatus.HEALTHY, profile=profile)
    except AuthError as exc:
        if exc.relogin_required:
            return make_health(
                "openai-codex", AuthHealthStatus.STALE,
                reason=StaleReason.REFRESH_REJECTED, detail=str(exc), profile=profile,
            )
        # Non-relogin AuthError (e.g. quota exhaustion) is NOT an expired sign-in.
        return make_health("openai-codex", AuthHealthStatus.HEALTHY, profile=profile)

    if not attempt_refresh:
        # Expiring-but-refreshable access token is not yet a terminal sign-in failure.
        return make_health("openai-codex", AuthHealthStatus.HEALTHY, profile=profile)

    try:
        resolve_codex_runtime_credentials(refresh_if_expiring=True)
        return make_health("openai-codex", AuthHealthStatus.HEALTHY, profile=profile)
    except AuthError as exc:
        if exc.relogin_required:
            return make_health(
                "openai-codex", AuthHealthStatus.STALE,
                reason=StaleReason.REFRESH_REJECTED, detail=str(exc), profile=profile,
            )
        logger.debug("Transient Codex refresh error during health check: %s", exc)
        if raise_on_transient:
            raise TransientAuthEvalError(str(exc)) from exc
        return make_health("openai-codex", AuthHealthStatus.HEALTHY, profile=profile)
    except Exception as exc:
        logger.debug("Codex health evaluation error: %s", exc, exc_info=True)
        if raise_on_transient:
            raise TransientAuthEvalError(str(exc)) from exc
        return make_health("openai-codex", AuthHealthStatus.HEALTHY, profile=profile)


def _entry_is_unexpired(entry: Any) -> bool:
    expires_ms = getattr(entry, "expires_at_ms", None)
    if not isinstance(expires_ms, (int, float)) or expires_ms <= 0:
        return True
    return float(expires_ms) > time.time() * 1000.0


def _anthropic_hermes_oauth_state() -> tuple[bool, Optional[dict[str, Any]], Optional[str], bool]:
    """Return ``(has_oauth, hermes_creds, live_pool_token, has_dead_only)`` for Hermes-owned OAuth grants.

    Excludes borrowed ``claude_code`` entries so Hermes never burns another CLI's single-use refresh token
    on background polling.
    """
    from agent.anthropic_credentials import _anthropic_pool_token_from_entries, read_hermes_oauth_credentials
    from agent.credential_pool import AUTH_TYPE_OAUTH, load_pool

    hermes_creds = read_hermes_oauth_credentials()
    pool_entries: list[Any] = []
    try:
        pool = load_pool("anthropic")
        if pool:
            pool_entries = [
                e for e in pool.entries()
                if getattr(e, "auth_type", None) == AUTH_TYPE_OAUTH and getattr(e, "source", None) != "claude_code"
            ]
    except Exception as exc:
        logger.debug("Failed to read Anthropic pool entries", exc_info=True)
        if not hermes_creds:
            raise TransientAuthEvalError("Could not read Anthropic credential pool") from exc

    if not hermes_creds and not pool_entries:
        return False, None, None, False

    unexpired_entries = [e for e in pool_entries if _entry_is_unexpired(e)]
    live_pool_token = _anthropic_pool_token_from_entries(unexpired_entries, skip_borrowed=True)
    has_dead_only = (
        bool(pool_entries)
        and all(getattr(e, "last_status", None) == "dead" for e in pool_entries)
        and not hermes_creds
    )
    return True, hermes_creds, live_pool_token, has_dead_only


def _refresh_hermes_anthropic_pkce(creds: dict[str, Any]) -> Optional[str]:
    """Refresh Hermes's own PKCE OAuth grant via the pool's locked transaction (never Claude Code)."""
    from agent.anthropic_credentials import (
        _write_hermes_oauth_credentials,
        is_claude_code_token_valid,
        read_hermes_oauth_credentials,
        refresh_anthropic_oauth_pure,
    )
    from agent.credential_pool import AUTH_TYPE_OAUTH, load_pool

    pre_refresh_token = str(creds.get("refreshToken") or "").strip()

    # Prefer the pool's locked refresh transaction (handles cross-process lock, peer rotation, and sidecar).
    # Never fall back to replaying pre_refresh_token if a pool entry existed and already attempted rotation.
    pool = load_pool("anthropic")
    if pool:
        pool_entry = next(
            (
                entry
                for entry in pool.entries()
                if getattr(entry, "auth_type", None) == AUTH_TYPE_OAUTH
                and getattr(entry, "source", None) != "claude_code"
                and getattr(entry, "refresh_token", None)
            ),
            None,
        )
        if pool_entry is not None:
            try:
                updated = pool._refresh_entry(pool_entry, force=True)
                tok = str(getattr(updated, "access_token", "") or "").strip() if updated is not None else ""
                if tok:
                    return tok
                return None
            except Exception:
                # If the pool rotated and persisted a new token before raising, adopt it; never replay the old RT.
                reread = read_hermes_oauth_credentials()
                if (
                    reread
                    and str(reread.get("refreshToken") or "").strip() != pre_refresh_token
                    and is_claude_code_token_valid(reread)
                ):
                    tok = str(reread.get("accessToken") or "").strip()
                    if tok:
                        return tok
                raise

    if not pre_refresh_token:
        return None
    refreshed = refresh_anthropic_oauth_pure(pre_refresh_token, use_json=True)
    access_token = str(refreshed.get("access_token") or "").strip()
    new_refresh = str(refreshed.get("refresh_token") or pre_refresh_token).strip()
    expires_at_ms = int(refreshed.get("expires_at_ms") or 0)
    if not access_token:
        return None
    _write_hermes_oauth_credentials(access_token, new_refresh, expires_at_ms)
    return access_token


def _resolve_anthropic_oauth_bearer_only(*, allow_refresh: bool) -> str:
    """Resolve a Hermes-owned Anthropic OAuth bearer without touching ``ANTHROPIC_API_KEY`` or Claude Code."""
    from agent.anthropic_credentials import is_claude_code_token_valid

    _, creds, live_pool_token, _ = _anthropic_hermes_oauth_state()
    if creds and is_claude_code_token_valid(creds):
        return str(creds.get("accessToken") or "").strip()
    if creds and allow_refresh:
        refreshed = _refresh_hermes_anthropic_pkce(creds)
        if refreshed:
            return refreshed
    return (live_pool_token or "").strip()


def _evaluate_anthropic(
    *, attempt_refresh: bool, profile: Optional[str], raise_on_transient: bool = False
) -> ProviderAuthHealth:
    from agent.anthropic_credentials import (
        is_claude_code_token_valid,
        is_terminal_anthropic_refresh_error,
    )

    try:
        has_oauth, creds, live_pool_token, has_dead_only = _anthropic_hermes_oauth_state()
    except TransientAuthEvalError:
        if raise_on_transient:
            raise
        return make_health("anthropic", AuthHealthStatus.HEALTHY, profile=profile)
    if not has_oauth:
        return make_health("anthropic", AuthHealthStatus.ABSENT, profile=profile)
    if has_dead_only:
        return make_health(
            "anthropic", AuthHealthStatus.STALE,
            reason=StaleReason.REFRESH_REJECTED,
            detail="Anthropic OAuth grant requires sign-in again.",
            profile=profile,
        )
    if (creds and is_claude_code_token_valid(creds)) or (not creds and live_pool_token):
        return make_health("anthropic", AuthHealthStatus.HEALTHY, profile=profile)
    if not attempt_refresh:
        return make_health("anthropic", AuthHealthStatus.HEALTHY, profile=profile)
    try:
        token = _resolve_anthropic_oauth_bearer_only(allow_refresh=True)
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
        if raise_on_transient:
            raise TransientAuthEvalError(str(exc)) from exc
        return make_health("anthropic", AuthHealthStatus.HEALTHY, profile=profile)


def _evaluate_nous(
    *, attempt_refresh: bool, profile: Optional[str], raise_on_transient: bool = False
) -> ProviderAuthHealth:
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
            detail=str(status.get("error") or "Nous Portal sign-in expired."),
            profile=profile,
        )
    if status.get("logged_in") and not status.get("grant_expiring") and not status.get("expiring"):
        return make_health("nous", AuthHealthStatus.HEALTHY, profile=profile)
    if not attempt_refresh:
        return make_health("nous", AuthHealthStatus.HEALTHY, profile=profile)
    try:
        resolve_nous_runtime_credentials(timeout_seconds=_PROBE_TIMEOUT_SECONDS)
        return make_health("nous", AuthHealthStatus.HEALTHY, profile=profile)
    except AuthError as exc:
        if exc.relogin_required:
            return make_health(
                "nous", AuthHealthStatus.STALE,
                reason=StaleReason.REFRESH_REJECTED, detail=str(exc), profile=profile,
            )
        if raise_on_transient:
            raise TransientAuthEvalError(str(exc)) from exc
        return make_health("nous", AuthHealthStatus.HEALTHY, profile=profile)
    except Exception as exc:
        logger.debug("Transient Nous refresh error during health check", exc_info=True)
        if raise_on_transient:
            raise TransientAuthEvalError(str(exc)) from exc
        return make_health("nous", AuthHealthStatus.HEALTHY, profile=profile)


def evaluate_provider_auth_health(
    provider: str,
    *,
    attempt_refresh: bool = True,
    profile: Optional[str] = None,
    raise_on_transient: bool = False,
) -> ProviderAuthHealth:
    """Evaluate OAuth health for *provider* in the currently bound profile scope."""
    slug = (provider or "").strip().lower()
    if slug == "openai-codex":
        return _evaluate_codex(attempt_refresh=attempt_refresh, profile=profile, raise_on_transient=raise_on_transient)
    if slug == "anthropic":
        return _evaluate_anthropic(
            attempt_refresh=attempt_refresh, profile=profile, raise_on_transient=raise_on_transient
        )
    if slug == "nous":
        return _evaluate_nous(attempt_refresh=attempt_refresh, profile=profile, raise_on_transient=raise_on_transient)
    return make_health(slug, AuthHealthStatus.ABSENT, profile=profile)


def _probe_codex_active(access_token: str, base_url: str) -> tuple[ProbeOutcome, str]:
    from agent.codex_headers import codex_account_headers
    from hermes_cli.auth_codex import _codex_http_client, _codex_usage_probe_url
    from hermes_cli.version_info import hermes_user_agent

    url = _codex_usage_probe_url(base_url)
    try:
        headers = {
            "Authorization": f"Bearer {access_token}",
            "Accept": "application/json",
            "User-Agent": hermes_user_agent(),
            **codex_account_headers(access_token),
        }
        with _codex_http_client(timeout=_PROBE_TIMEOUT_SECONDS) as client:
            resp = client.get(url, headers=headers)
        if 200 <= resp.status_code < 300:
            return "accepted", ""
        if resp.status_code in (401, 403):
            return "rejected", f"Codex rejected the token (HTTP {resp.status_code}). Sign in again."
        return "unknown", f"Could not verify Codex token (HTTP {resp.status_code}). Click Refresh to retry."
    except Exception as exc:
        logger.debug("Codex active probe transport error: %s", exc, exc_info=True)
        return "unknown", "Could not reach Codex to verify token. Click Refresh to retry."


def _probe_anthropic_active(access_token: str) -> tuple[ProbeOutcome, str]:
    import httpx
    from agent.anthropic_adapter import _OAUTH_ONLY_BETAS

    try:
        with httpx.Client(timeout=_PROBE_TIMEOUT_SECONDS) as client:
            resp = client.get(
                "https://api.anthropic.com/v1/models",
                headers={
                    "Authorization": f"Bearer {access_token}",
                    "anthropic-version": "2023-06-01",
                    "anthropic-beta": ",".join(_OAUTH_ONLY_BETAS),
                    "Accept": "application/json",
                },
            )
        if 200 <= resp.status_code < 300:
            return "accepted", ""
        if resp.status_code in (401, 403):
            return "rejected", f"Anthropic rejected the OAuth token (HTTP {resp.status_code}). Sign in again."
        return "unknown", f"Could not verify Anthropic token (HTTP {resp.status_code}). Click Refresh to retry."
    except Exception as exc:
        logger.debug("Anthropic active probe transport error: %s", exc, exc_info=True)
        return "unknown", "Could not reach Anthropic to verify token. Click Refresh to retry."


def verify_and_restore_provider_auth(
    provider: str,
    *,
    newly_minted: bool = False,
    profile: Optional[str] = None,
) -> ProviderAuthHealth:
    """Hybrid verification used by manual ``provider.auth.refresh`` and post-OAuth completion."""
    slug = (provider or "").strip().lower()
    if newly_minted:
        return make_health(slug, AuthHealthStatus.HEALTHY, profile=profile)

    if slug == "openai-codex":
        from hermes_cli.auth import AuthError
        from hermes_cli.auth_codex import resolve_codex_runtime_credentials

        try:
            creds = resolve_codex_runtime_credentials(refresh_if_expiring=True)
        except AuthError as exc:
            reason = StaleReason.REFRESH_REJECTED if exc.relogin_required else StaleReason.PROBE_UNREACHABLE
            return make_health(slug, AuthHealthStatus.STALE, reason=reason, detail=str(exc), profile=profile)
        except Exception as exc:
            logger.debug("Codex manual refresh transport error: %s", exc, exc_info=True)
            return make_health(
                slug, AuthHealthStatus.STALE,
                reason=StaleReason.PROBE_UNREACHABLE,
                detail="Could not reach Codex to verify token. Click Refresh to retry.",
                profile=profile,
            )
        outcome, err = _probe_codex_active(creds["api_key"], creds.get("base_url") or "")
        if outcome == "accepted":
            return make_health(slug, AuthHealthStatus.HEALTHY, profile=profile)
        reason = StaleReason.API_REJECTED_401 if outcome == "rejected" else StaleReason.PROBE_UNREACHABLE
        return make_health(slug, AuthHealthStatus.STALE, reason=reason, detail=err, profile=profile)

    if slug == "anthropic":
        from agent.anthropic_credentials import is_terminal_anthropic_refresh_error

        try:
            has_oauth, _, _, _ = _anthropic_hermes_oauth_state()
        except TransientAuthEvalError as exc:
            return make_health(
                slug, AuthHealthStatus.STALE,
                reason=StaleReason.PROBE_UNREACHABLE, detail=str(exc), profile=profile,
            )
        if not has_oauth:
            return make_health(slug, AuthHealthStatus.ABSENT, profile=profile)
        try:
            token = _resolve_anthropic_oauth_bearer_only(allow_refresh=True)
        except Exception as exc:
            if is_terminal_anthropic_refresh_error(exc):
                return make_health(
                    slug, AuthHealthStatus.STALE,
                    reason=StaleReason.REFRESH_REJECTED, detail=str(exc), profile=profile,
                )
            logger.debug("Anthropic manual refresh transport error: %s", exc, exc_info=True)
            return make_health(
                slug, AuthHealthStatus.STALE,
                reason=StaleReason.PROBE_UNREACHABLE,
                detail="Could not reach Anthropic to verify token. Click Refresh to retry.",
                profile=profile,
            )
        if not token:
            return make_health(
                slug, AuthHealthStatus.STALE,
                reason=StaleReason.MISSING_TOKENS,
                detail="No usable Anthropic OAuth token found. Sign in again.",
                profile=profile,
            )
        outcome, err = _probe_anthropic_active(token)
        if outcome == "accepted":
            return make_health(slug, AuthHealthStatus.HEALTHY, profile=profile)
        reason = StaleReason.API_REJECTED_401 if outcome == "rejected" else StaleReason.PROBE_UNREACHABLE
        return make_health(slug, AuthHealthStatus.STALE, reason=reason, detail=err, profile=profile)

    if slug == "nous":
        from hermes_cli.anon_auth import is_guest_state
        from hermes_cli.auth import AuthError, get_provider_auth_state
        from hermes_cli.auth_nous import resolve_nous_runtime_credentials

        state = get_provider_auth_state("nous")
        if not state or is_guest_state(state):
            return make_health(slug, AuthHealthStatus.ABSENT, profile=profile)
        try:
            resolve_nous_runtime_credentials(timeout_seconds=_PROBE_TIMEOUT_SECONDS, force_refresh=True)
            return make_health(slug, AuthHealthStatus.HEALTHY, profile=profile)
        except AuthError as exc:
            reason = StaleReason.REFRESH_REJECTED if exc.relogin_required else StaleReason.PROBE_UNREACHABLE
            return make_health(slug, AuthHealthStatus.STALE, reason=reason, detail=str(exc), profile=profile)
        except Exception as exc:
            logger.debug("Nous manual refresh probe failed: %s", exc, exc_info=True)
            return make_health(
                slug, AuthHealthStatus.STALE,
                reason=StaleReason.PROBE_UNREACHABLE,
                detail="Could not verify Nous Portal token. Click Refresh to retry.",
                profile=profile,
            )

    return evaluate_provider_auth_health(slug, attempt_refresh=True, profile=profile)
