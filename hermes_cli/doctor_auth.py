"""Relevance rules for the OAuth rows in ``hermes doctor`` and ``hermes status --full``.

Both surfaces are refresh-free, read-only diagnostics. An optional OAuth provider is relevant when
it is selected in routing (derived from the shared runtime route inventory in
``left_core_migration.provider_use`` with runtime alias resolution), has stored non-anonymous state
(an auth-store provider state or a credential-pool row), reports an auth error while
configured/stored, or is already logged in. Unconfigured providers stay silent; the auto-created
anonymous Nous free-tier entry is not a credential.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

# OAuth providers with a status row. Doctor renders the first four; status also renders Qwen.
OAUTH_PROVIDERS = ("nous", "openai-codex", "minimax-oauth", "xai-oauth", "qwen-oauth")

_ANONYMOUS_AUTH_METHOD = "anonymous"
_ANONYMOUS_ACCOUNT_TIER = "anonymous"


def _canonical_oauth_provider(value: Any) -> str:
    """Canonical OAuth provider id for a provider name/alias, or ``""`` when it names none."""
    if not isinstance(value, str):
        return ""
    try:
        from hermes_cli.auth import canonical_provider_id

        name = canonical_provider_id(value)
    except Exception:
        name = value.strip().lower()
    return name if name in OAUTH_PROVIDERS else ""


def configured_oauth_providers(home: Path | None = None) -> set[str]:
    """OAuth provider ids selected by *home*'s shared runtime route inventory.

    Uses ``left_core_migration.provider_use.route_provider_ids``: every configured ``model`` /
    fallback / ``auxiliary`` (including per-task ``fallback_chain``) / ``delegation`` (including
    backend routes) / MoA / cron route, the auth-store ``active_provider``, and
    ``HERMES_INFERENCE_PROVIDER`` from the home's dotenv/scope/process env, canonicalized with the
    runtime alias table.
    """
    if home is None:
        try:
            from hermes_cli.config import get_hermes_home

            home = get_hermes_home()
        except Exception:
            return set()
    try:
        from hermes_cli.left_core_migration.provider_use import route_provider_ids

        return route_provider_ids(Path(home), process_env=True) & set(OAUTH_PROVIDERS)
    except Exception:
        return set()


def _is_anonymous_nous_state(state: Any) -> bool:
    return isinstance(state, Mapping) and (
        state.get("auth_method") == _ANONYMOUS_AUTH_METHOD
        or state.get("account_tier") == _ANONYMOUS_ACCOUNT_TIER
    )


def _has_stored_provider_state(provider_id: str) -> bool:
    try:
        from hermes_cli.auth import get_provider_auth_state

        state = get_provider_auth_state(provider_id)
    except Exception:
        return False
    if not isinstance(state, Mapping) or not state:
        return False
    if provider_id == "nous" and _is_anonymous_nous_state(state):
        return False
    return True


def _has_stored_pool_entry(provider_id: str) -> bool:
    try:
        from hermes_cli.auth import read_credential_pool

        entries = read_credential_pool(provider_id)
    except Exception:
        return False
    if not isinstance(entries, list):
        return False
    for entry in entries:
        if not isinstance(entry, Mapping):
            continue
        if provider_id == "nous" and _is_anonymous_nous_state(entry):
            continue
        return True
    return False


def has_stored_oauth_state(provider_id: str) -> bool:
    """True when a non-anonymous auth-store state or credential-pool row is stored for the provider."""
    return _has_stored_provider_state(provider_id) or _has_stored_pool_entry(provider_id)


def _status_is_anonymous_nous(provider_id: str, status: Mapping[str, Any]) -> bool:
    return provider_id == "nous" and (
        bool(status.get("free_tier"))
        or status.get("account_tier") == _ANONYMOUS_ACCOUNT_TIER
    )


def status_is_logged_in(provider_id: str, status: Any) -> bool:
    """True for a genuine login; anonymous Nous free-tier state is never a login."""
    if not isinstance(status, Mapping) or not status.get("logged_in"):
        return False
    return not _status_is_anonymous_nous(provider_id, status)


def oauth_provider_should_show(
    provider_id: str,
    status: Any,
    *,
    configured: set[str] | None = None,
) -> bool:
    """Whether doctor/status should render the OAuth row for *provider_id* given its status snapshot.

    Unconfigured providers with no stored state stay hidden even though their status getter
    reports a generic "No ... credentials stored" error: that is the absence of a login, not a
    broken one. A configured provider or one with stored state still shows its not-logged-in row
    and any auth error hint carried by *status*.
    """
    canonical = _canonical_oauth_provider(provider_id) or provider_id
    if canonical not in OAUTH_PROVIDERS:
        return True
    if status_is_logged_in(canonical, status):
        return True
    if configured is None:
        configured = configured_oauth_providers()
    if canonical in configured:
        return True
    if has_stored_oauth_state(canonical):
        return True
    return False
