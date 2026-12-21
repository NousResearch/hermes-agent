"""Single source of truth for OAuth provider auth health (Codex, Anthropic/Claude, Nous).

Evaluates and restores OAuth grant health into a frozen ``ProviderAuthHealth`` value so every
surface (gateway, Desktop, Ink TUI, classic CLI) projects one canonical state instead of
reimplementing expiry checks, 401 tracking, or refresh probes.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from enum import StrEnum
from functools import partial
from typing import Any, Callable, Literal, Optional

logger = logging.getLogger(__name__)

WATCHED_OAUTH_PROVIDERS: tuple[str, ...] = ("openai-codex", "anthropic", "nous")
_PROBE_TIMEOUT_SECONDS = 8.0
_MAX_DETAIL_CHARS = 240

ProbeOutcome = Literal["accepted", "rejected", "unknown"]


class TransientAuthEvalError(RuntimeError):
    """Raised when background health evaluation hits a transient I/O or network failure."""


class AuthHealthStatus(StrEnum):
    HEALTHY = "healthy"
    STALE = "stale"
    ABSENT = "absent"


class StaleReason(StrEnum):
    REFRESH_REJECTED = "refresh_rejected"
    EXPIRED_NO_REFRESH = "expired_no_refresh"
    API_REJECTED_401 = "api_rejected_401"
    MISSING_TOKENS = "missing_tokens"
    PROBE_UNREACHABLE = "probe_unreachable"


@dataclass(frozen=True, slots=True)
class ProviderAuthHealth:
    """Frozen auth-health snapshot for one OAuth provider under one profile."""

    provider: str
    provider_label: str
    status: AuthHealthStatus
    reason: Optional[StaleReason] = None
    detail: str = ""
    cli_command: str = ""
    checked_at: float = 0.0
    profile: Optional[str] = None

    def to_payload(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "provider": self.provider,
            "provider_label": self.provider_label,
            "status": self.status.value,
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
    return clean if len(clean) <= _MAX_DETAIL_CHARS else clean[: _MAX_DETAIL_CHARS - 1] + "…"


def make_health(
    provider: str,
    status: AuthHealthStatus,
    *,
    reason: Optional[StaleReason] = None,
    detail: str = "",
    profile: Optional[str] = None,
    checked_at: Optional[float] = None,
) -> ProviderAuthHealth:
    from agent.turn_failure_copy import oauth_relogin_command, provider_label_for

    norm_profile = (profile or "").strip()
    if norm_profile == "default":
        norm_profile = ""
    return ProviderAuthHealth(
        provider=provider,
        provider_label=provider_label_for(provider) or provider,
        status=status,
        reason=reason,
        detail=_bound_detail(detail),
        cli_command=oauth_relogin_command(provider),
        checked_at=time.time() if checked_at is None else checked_at,
        profile=norm_profile or None,
    )


def _health_from_probe(
    provider: str, outcome: ProbeOutcome, err: str, profile: Optional[str]
) -> ProviderAuthHealth:
    if outcome == "accepted":
        return make_health(provider, AuthHealthStatus.HEALTHY, profile=profile)
    reason = StaleReason.API_REJECTED_401 if outcome == "rejected" else StaleReason.PROBE_UNREACHABLE
    return make_health(provider, AuthHealthStatus.STALE, reason=reason, detail=err, profile=profile)


def _handle_transient(
    exc: Exception, provider: str, profile: Optional[str], *, raise_on_transient: bool
) -> ProviderAuthHealth:
    if raise_on_transient:
        raise TransientAuthEvalError(str(exc)) from exc
    return make_health(provider, AuthHealthStatus.HEALTHY, profile=profile)


def _evaluate_codex(
    *, attempt_refresh: bool, profile: Optional[str], raise_on_transient: bool = False
) -> ProviderAuthHealth:
    from agent.credential_pool import AUTH_TYPE_OAUTH
    from hermes_cli.auth import AuthError, get_provider_auth_state, read_credential_pool
    from hermes_cli.auth_codex import (
        CODEX_ACCESS_TOKEN_REFRESH_SKEW_SECONDS,
        _codex_access_token_is_expiring,
        resolve_codex_runtime_credentials,
    )

    mk = partial(make_health, "openai-codex", profile=profile)
    state = get_provider_auth_state("openai-codex")
    pool_rows = [
        r for r in read_credential_pool("openai-codex")
        if isinstance(r, dict) and r.get("auth_type") == AUTH_TYPE_OAUTH
    ]
    if not state and not pool_rows:
        return mk(AuthHealthStatus.ABSENT)

    last_err = state.get("last_auth_error") if isinstance(state, dict) else None
    if isinstance(last_err, dict) and last_err.get("relogin_required"):
        return mk(
            AuthHealthStatus.STALE,
            reason=StaleReason.REFRESH_REJECTED,
            detail=str(last_err.get("message") or "Codex OAuth session expired."),
        )

    try:
        ro_creds = resolve_codex_runtime_credentials(refresh_if_expiring=False, read_only=True)
        access = str(ro_creds.get("api_key") or "").strip()
        if access and not _codex_access_token_is_expiring(access, CODEX_ACCESS_TOKEN_REFRESH_SKEW_SECONDS):
            return mk(AuthHealthStatus.HEALTHY)
    except AuthError as exc:
        if exc.relogin_required:
            return mk(AuthHealthStatus.STALE, reason=StaleReason.REFRESH_REJECTED, detail=str(exc))
        return mk(AuthHealthStatus.HEALTHY)

    if not attempt_refresh:
        return mk(AuthHealthStatus.HEALTHY)

    try:
        resolve_codex_runtime_credentials(refresh_if_expiring=True)
        return mk(AuthHealthStatus.HEALTHY)
    except AuthError as exc:
        if exc.relogin_required:
            return mk(AuthHealthStatus.STALE, reason=StaleReason.REFRESH_REJECTED, detail=str(exc))
        logger.debug("Transient Codex refresh error during health check: %s", exc)
        return _handle_transient(exc, "openai-codex", profile, raise_on_transient=raise_on_transient)
    except Exception as exc:
        logger.debug("Codex health evaluation error: %s", exc, exc_info=True)
        return _handle_transient(exc, "openai-codex", profile, raise_on_transient=raise_on_transient)


def _entry_is_unexpired(entry: Any) -> bool:
    expires_ms = getattr(entry, "expires_at_ms", None)
    return not isinstance(expires_ms, (int, float)) or expires_ms <= 0 or float(expires_ms) > time.time() * 1000.0


def _load_anthropic_owned_state() -> tuple[Any, Optional[dict[str, Any]], list[Any], Optional[str], bool]:
    """Single-pass load of Hermes-owned Anthropic OAuth credentials (excludes borrowed ``claude_code``)."""
    from agent.anthropic_credentials import _anthropic_pool_token_from_entries, read_hermes_oauth_credentials
    from agent.credential_pool import AUTH_TYPE_OAUTH, load_pool

    hermes_creds = read_hermes_oauth_credentials()
    pool = None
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

    usable = [e for e in pool_entries if getattr(e, "last_status", None) != "dead"]
    live_pool_token = _anthropic_pool_token_from_entries(
        [e for e in usable if _entry_is_unexpired(e)], skip_borrowed=True
    )
    has_dead_only = bool(pool_entries) and not usable and not hermes_creds
    return pool, hermes_creds, usable, live_pool_token, has_dead_only


def _refresh_hermes_anthropic_pkce(
    creds: Optional[dict[str, Any]] = None,
    *,
    pool: Any = None,
    usable_entries: Optional[list[Any]] = None,
) -> Optional[str]:
    """Refresh Hermes's own PKCE OAuth grant exclusively via the pool's locked transaction.

    Never touches borrowed ``claude_code`` or ``dead`` entries and never runs an unlocked direct POST.
    Raises ``TransientAuthEvalError`` when the pool swallows a transport failure into ``None`` without
    marking the attempted entry ``dead``.
    """
    from agent.anthropic_credentials import is_claude_code_token_valid, read_hermes_oauth_credentials
    from agent.credential_pool import AUTH_TYPE_OAUTH, load_pool

    pre_refresh_token = str((creds or {}).get("refreshToken") or "").strip()
    if pool is None:
        pool = load_pool("anthropic")
    if not pool:
        return None
    candidates = usable_entries if usable_entries is not None else [
        e for e in pool.entries()
        if getattr(e, "auth_type", None) == AUTH_TYPE_OAUTH
        and getattr(e, "source", None) != "claude_code"
        and getattr(e, "last_status", None) != "dead"
    ]
    refreshable = [e for e in candidates if getattr(e, "refresh_token", None)]
    if not refreshable:
        return None

    last_exc: Optional[Exception] = None
    saw_transient_none = False
    for pool_entry in refreshable:
        entry_id = getattr(pool_entry, "id", None)
        try:
            updated = pool._refresh_entry(pool_entry, force=True)
            tok = str(getattr(updated, "access_token", "") or "").strip() if updated is not None else ""
            if tok:
                return tok
            # Pool translates both terminal rejections and transport errors into None; distinguish by row status.
            reread_entry = next(
                (e for e in pool.entries() if entry_id is not None and getattr(e, "id", None) == entry_id),
                pool_entry,
            )
            if getattr(reread_entry, "last_status", None) != "dead":
                saw_transient_none = True
        except Exception as exc:
            logger.debug("Anthropic pool refresh attempt failed", exc_info=True)
            last_exc = exc
            reread = read_hermes_oauth_credentials()
            if (
                reread
                and pre_refresh_token
                and str(reread.get("refreshToken") or "").strip() != pre_refresh_token
                and is_claude_code_token_valid(reread)
            ):
                tok = str(reread.get("accessToken") or "").strip()
                if tok:
                    return tok
    if last_exc is not None:
        raise last_exc
    if saw_transient_none:
        raise TransientAuthEvalError("Could not reach Anthropic to refresh sign-in.")
    return None


def _resolve_anthropic_oauth_bearer_only(
    *,
    allow_refresh: bool,
    state: Optional[tuple[Any, Optional[dict[str, Any]], list[Any], Optional[str], bool]] = None,
) -> str:
    """Resolve a Hermes-owned Anthropic OAuth bearer without touching ``ANTHROPIC_API_KEY`` or Claude Code."""
    from agent.anthropic_credentials import is_claude_code_token_valid

    pool, creds, usable, live_pool_token, _ = state if state is not None else _load_anthropic_owned_state()
    if creds and is_claude_code_token_valid(creds):
        return str(creds.get("accessToken") or "").strip()
    if live_pool_token:
        return live_pool_token.strip()
    if allow_refresh:
        return _refresh_hermes_anthropic_pkce(creds, pool=pool, usable_entries=usable) or ""
    return ""


def _evaluate_anthropic(
    *, attempt_refresh: bool, profile: Optional[str], raise_on_transient: bool = False
) -> ProviderAuthHealth:
    from agent.anthropic_credentials import is_claude_code_token_valid, is_terminal_anthropic_refresh_error

    mk = partial(make_health, "anthropic", profile=profile)
    try:
        state = _load_anthropic_owned_state()
    except TransientAuthEvalError as exc:
        return _handle_transient(exc, "anthropic", profile, raise_on_transient=raise_on_transient)
    _, creds, usable, live_pool_token, has_dead_only = state
    if not creds and not usable and not has_dead_only:
        return mk(AuthHealthStatus.ABSENT)
    if has_dead_only:
        return mk(
            AuthHealthStatus.STALE,
            reason=StaleReason.REFRESH_REJECTED,
            detail="Anthropic OAuth grant requires sign-in again.",
        )
    if (creds and is_claude_code_token_valid(creds)) or (not creds and live_pool_token) or not attempt_refresh:
        return mk(AuthHealthStatus.HEALTHY)
    try:
        token = _resolve_anthropic_oauth_bearer_only(allow_refresh=True, state=state)
        if token:
            return mk(AuthHealthStatus.HEALTHY)
        return mk(
            AuthHealthStatus.STALE,
            reason=StaleReason.EXPIRED_NO_REFRESH,
            detail="Anthropic OAuth token could not be refreshed.",
        )
    except TransientAuthEvalError as exc:
        return _handle_transient(exc, "anthropic", profile, raise_on_transient=raise_on_transient)
    except Exception as exc:
        if is_terminal_anthropic_refresh_error(exc):
            return mk(AuthHealthStatus.STALE, reason=StaleReason.REFRESH_REJECTED, detail=str(exc))
        logger.debug("Transient Anthropic refresh error during health check: %s", exc, exc_info=True)
        return _handle_transient(exc, "anthropic", profile, raise_on_transient=raise_on_transient)


def _evaluate_nous(
    *, attempt_refresh: bool, profile: Optional[str], raise_on_transient: bool = False
) -> ProviderAuthHealth:
    from hermes_cli.anon_auth import is_guest_state
    from hermes_cli.auth import AuthError, get_provider_auth_state
    from hermes_cli.auth_nous import get_nous_auth_status_local, resolve_nous_runtime_credentials

    mk = partial(make_health, "nous", profile=profile)
    state = get_provider_auth_state("nous")
    if not state or is_guest_state(state):
        return mk(AuthHealthStatus.ABSENT)
    status = get_nous_auth_status_local()
    if status.get("relogin_required"):
        return mk(
            AuthHealthStatus.STALE,
            reason=StaleReason.REFRESH_REJECTED,
            detail=str(status.get("error") or "Nous Portal sign-in expired."),
        )
    if (status.get("logged_in") and not status.get("grant_expiring") and not status.get("expiring")) or not attempt_refresh:
        return mk(AuthHealthStatus.HEALTHY)
    try:
        resolve_nous_runtime_credentials(timeout_seconds=_PROBE_TIMEOUT_SECONDS)
        return mk(AuthHealthStatus.HEALTHY)
    except AuthError as exc:
        if exc.relogin_required:
            return mk(AuthHealthStatus.STALE, reason=StaleReason.REFRESH_REJECTED, detail=str(exc))
        return _handle_transient(exc, "nous", profile, raise_on_transient=raise_on_transient)
    except Exception as exc:
        logger.debug("Transient Nous refresh error during health check", exc_info=True)
        return _handle_transient(exc, "nous", profile, raise_on_transient=raise_on_transient)


def _probe_oauth_endpoint(
    label: str,
    url: str,
    headers: dict[str, str],
    *,
    client_factory: Optional[Callable[[], Any]] = None,
) -> tuple[ProbeOutcome, str]:
    import httpx

    try:
        ctx = client_factory() if client_factory is not None else httpx.Client(timeout=_PROBE_TIMEOUT_SECONDS)
        with ctx as client:
            resp = client.get(url, headers=headers)
        if 200 <= resp.status_code < 300:
            return "accepted", ""
        if resp.status_code in (401, 403):
            return "rejected", f"{label} rejected the token (HTTP {resp.status_code}). Sign in again."
        return "unknown", f"Could not verify {label} token (HTTP {resp.status_code}). Click Refresh to retry."
    except Exception as exc:
        logger.debug("%s active probe transport error: %s", label, exc, exc_info=True)
        return "unknown", f"Could not reach {label} to verify token. Click Refresh to retry."


def _probe_codex_active(access_token: str, base_url: str) -> tuple[ProbeOutcome, str]:
    from agent.codex_headers import codex_account_headers
    from hermes_cli.auth_codex import _codex_http_client, _codex_usage_probe_url
    from hermes_cli.version_info import hermes_user_agent

    return _probe_oauth_endpoint(
        "Codex",
        _codex_usage_probe_url(base_url),
        {
            "Authorization": f"Bearer {access_token}",
            "Accept": "application/json",
            "User-Agent": hermes_user_agent(),
            **codex_account_headers(access_token),
        },
        client_factory=lambda: _codex_http_client(timeout=_PROBE_TIMEOUT_SECONDS),
    )


def _probe_anthropic_active(access_token: str) -> tuple[ProbeOutcome, str]:
    from agent.anthropic_adapter import _OAUTH_ONLY_BETAS

    return _probe_oauth_endpoint(
        "Anthropic",
        "https://api.anthropic.com/v1/models",
        {
            "Authorization": f"Bearer {access_token}",
            "anthropic-version": "2023-06-01",
            "anthropic-beta": ",".join(_OAUTH_ONLY_BETAS),
            "Accept": "application/json",
        },
    )


def _verify_codex(*, profile: Optional[str]) -> ProviderAuthHealth:
    from hermes_cli.auth import AuthError
    from hermes_cli.auth_codex import resolve_codex_runtime_credentials

    mk = partial(make_health, "openai-codex", profile=profile)
    try:
        creds = resolve_codex_runtime_credentials(refresh_if_expiring=True)
    except AuthError as exc:
        reason = StaleReason.REFRESH_REJECTED if exc.relogin_required else StaleReason.PROBE_UNREACHABLE
        return mk(AuthHealthStatus.STALE, reason=reason, detail=str(exc))
    except Exception as exc:
        logger.debug("Codex manual refresh transport error: %s", exc, exc_info=True)
        return mk(
            AuthHealthStatus.STALE,
            reason=StaleReason.PROBE_UNREACHABLE,
            detail="Could not reach Codex to verify token. Click Refresh to retry.",
        )
    outcome, err = _probe_codex_active(creds["api_key"], creds.get("base_url") or "")
    return _health_from_probe("openai-codex", outcome, err, profile)


def _verify_anthropic(*, profile: Optional[str]) -> ProviderAuthHealth:
    from agent.anthropic_credentials import is_terminal_anthropic_refresh_error

    mk = partial(make_health, "anthropic", profile=profile)
    try:
        state = _load_anthropic_owned_state()
    except TransientAuthEvalError as exc:
        return mk(AuthHealthStatus.STALE, reason=StaleReason.PROBE_UNREACHABLE, detail=str(exc))
    _, creds, usable, _, has_dead_only = state
    if not creds and not usable and not has_dead_only:
        return mk(AuthHealthStatus.ABSENT)
    try:
        token = _resolve_anthropic_oauth_bearer_only(allow_refresh=True, state=state)
    except TransientAuthEvalError as exc:
        return mk(AuthHealthStatus.STALE, reason=StaleReason.PROBE_UNREACHABLE, detail=str(exc))
    except Exception as exc:
        if is_terminal_anthropic_refresh_error(exc):
            return mk(AuthHealthStatus.STALE, reason=StaleReason.REFRESH_REJECTED, detail=str(exc))
        logger.debug("Anthropic manual refresh transport error: %s", exc, exc_info=True)
        return mk(
            AuthHealthStatus.STALE,
            reason=StaleReason.PROBE_UNREACHABLE,
            detail="Could not reach Anthropic to verify token. Click Refresh to retry.",
        )
    if not token:
        return mk(
            AuthHealthStatus.STALE,
            reason=StaleReason.MISSING_TOKENS,
            detail="No usable Anthropic OAuth token found. Sign in again.",
        )
    outcome, err = _probe_anthropic_active(token)
    return _health_from_probe("anthropic", outcome, err, profile)


def _verify_nous(*, profile: Optional[str]) -> ProviderAuthHealth:
    from hermes_cli.anon_auth import is_guest_state
    from hermes_cli.auth import AuthError, get_provider_auth_state
    from hermes_cli.auth_nous import resolve_nous_runtime_credentials

    mk = partial(make_health, "nous", profile=profile)
    state = get_provider_auth_state("nous")
    if not state or is_guest_state(state):
        return mk(AuthHealthStatus.ABSENT)
    try:
        resolve_nous_runtime_credentials(timeout_seconds=_PROBE_TIMEOUT_SECONDS, force_refresh=True)
        return mk(AuthHealthStatus.HEALTHY)
    except AuthError as exc:
        reason = StaleReason.REFRESH_REJECTED if exc.relogin_required else StaleReason.PROBE_UNREACHABLE
        return mk(AuthHealthStatus.STALE, reason=reason, detail=str(exc))
    except Exception as exc:
        logger.debug("Nous manual refresh probe failed: %s", exc, exc_info=True)
        return mk(
            AuthHealthStatus.STALE,
            reason=StaleReason.PROBE_UNREACHABLE,
            detail="Could not verify Nous Portal token. Click Refresh to retry.",
        )


_PROVIDER_HANDLERS: dict[str, tuple[Any, Any]] = {
    "openai-codex": (_evaluate_codex, _verify_codex),
    "anthropic": (_evaluate_anthropic, _verify_anthropic),
    "nous": (_evaluate_nous, _verify_nous),
}


def evaluate_provider_auth_health(
    provider: str,
    *,
    attempt_refresh: bool = True,
    profile: Optional[str] = None,
    raise_on_transient: bool = False,
) -> ProviderAuthHealth:
    """Evaluate OAuth health for *provider* in the currently bound profile scope."""
    slug = (provider or "").strip().lower()
    entry = _PROVIDER_HANDLERS.get(slug)
    if entry is None:
        return make_health(slug, AuthHealthStatus.ABSENT, profile=profile)
    return entry[0](attempt_refresh=attempt_refresh, profile=profile, raise_on_transient=raise_on_transient)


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
    entry = _PROVIDER_HANDLERS.get(slug)
    if entry is None:
        return make_health(slug, AuthHealthStatus.ABSENT, profile=profile)
    return entry[1](profile=profile)
