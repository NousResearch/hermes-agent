"""Internal binding between a live inference route and its allowance. Never sent over RPC."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from urllib.parse import urlsplit

from hermes_constants import OPENROUTER_BASE_URL
from hermes_cli.auth_constants import DEFAULT_CODEX_BASE_URL, DEFAULT_NOUS_INFERENCE_URL


def endpoint_id(provider: str, base_url: str | None) -> str:
    """Canonical defaults share the legacy slot. Hash other endpoints (URLs can contain secrets)."""
    url = str(base_url or "").strip().rstrip("/")
    if not url or (provider == "openrouter" and url == OPENROUTER_BASE_URL):
        return ""
    if provider == "openai-codex":
        from agent.account_usage import _codex_backend_urls
        url = _codex_backend_urls(url)[0]
        if url == _codex_backend_urls(DEFAULT_CODEX_BASE_URL)[0]:
            return ""
    if provider == "anthropic" and url in ("https://api.anthropic.com", "https://api.anthropic.com/v1"):
        return ""
    return hashlib.sha256(url.encode()).hexdigest()


def ambient_endpoint(provider: str) -> str | None:
    """Preview the same single-entry route as inference, never load/select a live pool."""
    if provider not in ("openrouter", "openai-codex"):
        return None
    from agent.credential_pool import PooledCredential
    from hermes_cli.auth import read_credential_pool
    from hermes_cli.config_store import without_config_backups

    with without_config_backups():
        entries = read_credential_pool().get(provider, [])
        entry = PooledCredential.from_dict(provider, entries[0]) if len(entries) == 1 else None
        if provider == "openai-codex":
            from hermes_cli.auth_codex import _codex_pool_route_base_url
            return _codex_pool_route_base_url(entry.runtime_base_url if entry else None)
        from hermes_cli.runtime_provider_backends import openrouter_usage_route
        return openrouter_usage_route(entry)[1]


def native_ambient_route(provider: str) -> bool:
    """Do not infer a singleton grant's destination from a profile-wide override."""
    try:
        return not endpoint_id(provider, ambient_endpoint(provider))
    except Exception:  # health: allow BLE001 -- unknown endpoint, withhold the gauge
        return False


def _native_grant(provider: str, token: str) -> bool:
    if provider == "openrouter":
        from hermes_cli.runtime_provider_backends import openrouter_usage_route
        key, base = openrouter_usage_route()
        return key == token and not endpoint_id(provider, base)
    if provider == "openai-codex":
        from hermes_cli.auth import get_provider_auth_state
        state = get_provider_auth_state(provider) or {}
        return ((state.get("tokens") or {}).get("access_token") == token
                and not endpoint_id(provider, state.get("base_url")))
    return False


def _declared_mirror(provider: str, url: str, token: str) -> bool:
    from hermes_cli.config_store import ConfigStore
    from hermes_cli.runtime_provider_custom import declared_endpoint_key

    config = ConfigStore.active().read(readonly=True, backup=False)
    model = config.get("model") or {}
    if not isinstance(model, dict) or model.get("provider") != provider:
        return False
    candidates = [url]
    if provider == "openai-codex":
        candidates.append(url.removesuffix("/codex") if url.endswith("/codex") else url + "/codex")
    return any(declared_endpoint_key(candidate, config) == token for candidate in candidates)


def destination_bound(provider: str, base_url: str | None, token: str) -> bool:
    """A resumed route can override either endpoint. Prove the pair in both directions."""
    from hermes_cli.auth import read_credential_pool

    try:
        url = str(base_url or "").strip().rstrip("/")
        parsed = urlsplit(url)
        if not token or parsed.scheme != "https" or not parsed.hostname or parsed.username is not None or parsed.query or parsed.fragment:
            return False
        endpoint = endpoint_id(provider, url)
        rows = read_credential_pool().get(provider, [])
        if any(row.get("access_token") == token and endpoint_id(provider, row.get("base_url")) == endpoint
               and str(row.get("source") or "").startswith("manual") for row in rows):
            return True
        return _declared_mirror(provider, url, token) if endpoint else _native_grant(provider, token)
    except Exception:  # health: allow BLE001 -- no usable declaration means no automatic request
        return False


@dataclass(frozen=True, repr=False)
class SessionUsageRoute:
    """Server-only snapshot; an unprovable live route is distinct from an ambient picker."""

    provider: str
    base_url: str = field(repr=False)
    credential: str = field(repr=False)

    @classmethod
    def capture(cls, provider, base_url, credential, *, default_query=None):
        # Never call a token provider or coerce it into a string for telemetry.
        url = base_url.strip().rstrip("/") if isinstance(base_url, str) else ""
        key = credential.strip() if isinstance(credential, str) and not default_query else ""
        return cls(str(provider or "").strip().lower(), url, key)

    def proven(self) -> bool:
        if not self.credential or not self.base_url:
            return False
        try:
            parsed = urlsplit(self.base_url)
            if (not parsed.hostname or parsed.scheme not in ("http", "https") or parsed.username is not None
                    or parsed.query or parsed.fragment or parsed.port == 0):
                return False
        except ValueError:
            return False
        if self.provider == "anthropic":
            from agent.account_usage import _is_oauth_token
            return not endpoint_id(self.provider, self.base_url) and _is_oauth_token(self.credential)
        if self.provider == "nous":
            return self.matches_portal()
        # Plugin hooks may ignore explicit arguments and read a different ambient account.
        return self.provider in ("openrouter", "openai-codex") and destination_bound(
            self.provider, self.base_url, self.credential)

    def matches_portal(self) -> bool:
        """Portal usage is never fetched with an arbitrary agent key. Require the same stored grant."""
        from hermes_cli.auth import get_provider_auth_state

        try:
            state = get_provider_auth_state("nous") or {}
        except Exception:  # health: allow BLE001 -- an unreadable Portal grant cannot attest a session
            return False
        endpoint = str(state.get("inference_base_url") or DEFAULT_NOUS_INFERENCE_URL).rstrip("/")
        return bool(self.credential and self.credential in (state.get("agent_key"), state.get("access_token"))
                    and self.base_url == endpoint)
