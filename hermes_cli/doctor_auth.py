"""Relevance rules for the OAuth rows in ``hermes doctor``'s Auth Providers section.

Doctor is a refresh-free, read-only diagnostic. An optional OAuth provider is relevant when it is
selected in routing config, has stored non-anonymous state (an auth-store provider state or a
credential-pool row), reports an auth error while configured/stored, or is already logged in.
Unconfigured providers stay silent; the auto-created anonymous Nous free-tier entry is not a
credential.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

OAUTH_DOCTOR_PROVIDERS = ("nous", "openai-codex", "minimax-oauth", "xai-oauth")

# Runtime-only aliases (``hermes_cli.auth._PROVIDER_ALIASES``) that ``normalize_provider`` does not
# carry. API-key siblings (``minimax``, ``xai``, ``openai``) intentionally never map to OAuth rows.
_EXTRA_OAUTH_ALIASES = {
    "minimax-portal": "minimax-oauth",
    "minimax-global": "minimax-oauth",
    "minimax_oauth": "minimax-oauth",
    "nous-portal": "nous",
    "nousresearch": "nous",
}
_ANONYMOUS_AUTH_METHOD = "anonymous"
_ANONYMOUS_ACCOUNT_TIER = "anonymous"


def _canonical_oauth_provider(value: Any) -> str:
    """Canonical OAuth provider id for a config value, or ``""`` when it names none of the four."""
    if not isinstance(value, str):
        return ""
    name = value.strip().lower()
    if not name or name == "auto":
        return ""
    try:
        from hermes_cli.providers import normalize_provider

        name = normalize_provider(name)
    except Exception:
        pass
    name = _EXTRA_OAUTH_ALIASES.get(name, name)
    return name if name in OAUTH_DOCTOR_PROVIDERS else ""


def _declared_fallback_providers(raw: Any):
    """Provider names in a declared fallback chain, tolerating entries normalization drops."""
    try:
        from hermes_cli.fallback_config import get_fallback_chain

        for entry in get_fallback_chain({"fallback_providers": raw}):
            if isinstance(entry, Mapping):
                yield entry.get("provider")
    except Exception:
        pass
    # An explicitly declared entry that is malformed (e.g. missing ``model``) still names a
    # provider the user cares about; never silently hide its OAuth row.
    entries = [raw] if isinstance(raw, Mapping) else raw if isinstance(raw, list) else []
    for entry in entries:
        if isinstance(entry, Mapping):
            yield entry.get("provider")


def configured_oauth_providers(config: Mapping[str, Any] | None = None) -> set[str]:
    """OAuth provider ids selected anywhere in the profile's routing config.

    Reads the merged config read-only (``load_config()``) when *config* is not supplied: main
    ``model.provider``, the effective top-level fallback chain, every ``auxiliary.<task>.provider``,
    and ``delegation.provider`` / ``delegation.fallback_providers`` plus ``delegation.backends``
    routes that declare a provider.
    """
    if config is None:
        try:
            from hermes_cli.config import load_config

            config = load_config()
        except Exception:
            return set()
    if not isinstance(config, Mapping):
        return set()

    selected: set[str] = set()

    def add(value: Any) -> None:
        canonical = _canonical_oauth_provider(value)
        if canonical:
            selected.add(canonical)

    def add_slot(slot: Any) -> None:
        if isinstance(slot, Mapping):
            add(slot.get("provider"))

    def add_fallbacks(raw: Any) -> None:
        for provider in _declared_fallback_providers(raw):
            add(provider)

    model = config.get("model")
    if isinstance(model, Mapping):
        add(model.get("provider"))

    # Effective top-level fallback chain (fallback_providers + legacy fallback_model).
    try:
        from hermes_cli.fallback_config import get_fallback_chain

        config_dict = dict(config) if not isinstance(config, dict) else config
        for entry in get_fallback_chain(config_dict):
            add_slot(entry)
    except Exception:
        pass

    auxiliary = config.get("auxiliary")
    if isinstance(auxiliary, Mapping):
        for slot in auxiliary.values():
            add_slot(slot)

    delegation = config.get("delegation")
    if isinstance(delegation, Mapping):
        add(delegation.get("provider"))
        add_fallbacks(delegation.get("fallback_providers"))
        backends = delegation.get("backends")
        if isinstance(backends, Mapping):
            for backend in backends.values():
                if not isinstance(backend, Mapping):
                    continue
                add(backend.get("provider"))
                add_fallbacks(backend.get("fallback_providers"))
                options = backend.get("options")
                if isinstance(options, list):
                    for option in options:
                        if isinstance(option, Mapping):
                            add(option.get("provider"))
                            add_fallbacks(option.get("fallback_providers"))

    return selected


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
    """Whether doctor should render the OAuth row for *provider_id* given its status snapshot.

    Unconfigured providers with no stored state stay hidden even though their status getter
    reports a generic "No ... credentials stored" error: that is the absence of a login, not a
    broken one. A configured provider or one with stored state still shows its not-logged-in row
    and any auth error hint carried by *status*.
    """
    canonical = _canonical_oauth_provider(provider_id) or provider_id
    if canonical not in OAUTH_DOCTOR_PROVIDERS:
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
