"""Internal binding between a live inference route and its allowance. Never sent over RPC."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from urllib.parse import urlsplit

from hermes_constants import OPENROUTER_BASE_URL
from hermes_cli.auth_constants import DEFAULT_CODEX_BASE_URL, DEFAULT_NOUS_INFERENCE_URL
from hermes_cli.nous_auth.stored_url import usable_inference_url
from hermes_cli.runtime_provider_backends import current_env_binding as _current_env_binding


def endpoint_id(provider: str, base_url: str | None) -> str:
    """Canonical defaults share the legacy slot. Hash other endpoints (URLs can contain secrets)."""
    url = str(base_url or "").strip().rstrip("/")
    if not url or (provider == "openrouter" and url == OPENROUTER_BASE_URL):
        return ""
    if provider == "xai-oauth":  # usage has one address, whichever xAI host serves the chat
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
        key, base = openrouter_usage_route(entry)
        if key is None:
            raise ValueError("Unconfirmed OpenRouter grant")
        return base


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


def _declared_mirror(provider: str, url: str) -> str | None:
    from hermes_cli.config_store import ConfigStore
    from hermes_cli.runtime_provider_custom import declared_endpoint_key

    config = ConfigStore.active().read(on_error="raise", readonly=True, backup=False)
    return declared_endpoint_key(provider, url, config)


def _pool_grant(provider: str, endpoint: str, token: str, row: dict) -> bool:
    """Check the persisted binding, not a route override or a stale env-token copy."""
    source = str(row.get("source") or "")
    base = row.get("base_url")
    if endpoint_id(provider, base) != endpoint:
        return False
    if source == "manual" or source.startswith("manual:"):
        return row.get("access_token") == token
    # Resolver-seeded grants are native only. Neither a missing URL nor a custom
    # destination proves that a restored automatic row is safe to replay.
    if endpoint or not str(base or "").strip():
        return False
    if provider == "openai-codex":
        return (source == "device_code" and row.get("auth_type") == "oauth"
                and row.get("access_token") == token)
    if provider != "openrouter" or row.get("auth_type") != "api_key":
        return False
    if not re.fullmatch(r"env:OPENROUTER_API_KEY(?:_(?:[2-9]|[1-9][0-9]+))?", source):
        return False
    from hermes_cli.runtime_provider import has_usable_secret
    from hermes_cli.runtime_provider_backends import openrouter_usage_route

    # The seeder always records the native URL, even under a mirror override.
    return (has_usable_secret(token) and _current_env_binding(source.removeprefix("env:"), token)
            and not endpoint_id(provider, openrouter_usage_route()[1]))


def destination_bound(provider: str, base_url: str | None, token: str) -> bool:
    """A resumed route can override either endpoint. Prove the pair in both directions."""
    from hermes_cli.auth import read_credential_pool

    try:
        url = str(base_url or "").strip().rstrip("/")
        parsed = urlsplit(url)
        if not token or parsed.scheme != "https" or not parsed.hostname or parsed.username is not None or parsed.query or parsed.fragment:
            return False
        endpoint = endpoint_id(provider, url)
        if endpoint:
            declared = _declared_mirror(provider, url)
            if declared is not None:
                return declared == token
        rows = read_credential_pool().get(provider, [])
        if any(_pool_grant(provider, endpoint, token, row) for row in rows):
            return True
        return not endpoint and _native_grant(provider, token)
    except Exception:  # health: allow BLE001 -- no usable declaration means no automatic request
        return False


PROVABLE_USAGE_PROVIDERS = frozenset({"anthropic", "nous", "openrouter", "openai-codex", "xai-oauth"})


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

    def provable(self) -> bool:
        """Only built-in usage readers can bind a session's credential to its destination."""
        return self.provider in PROVABLE_USAGE_PROVIDERS

    def proven(self) -> bool:
        if not self.provable() or not self.credential or not self.base_url:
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
        if self.provider == "xai-oauth":
            return self.matches_grok_login()
        # Plugin hooks may ignore explicit arguments and read a different ambient account.
        return destination_bound(self.provider, self.base_url, self.credential)

    def matches_grok_login(self) -> bool:
        """Grok usage is read from xAI only. Require a chat on xAI whose login this profile still stores."""
        from hermes_cli.auth import get_provider_auth_state, read_credential_pool
        from hermes_cli.auth_xai import _xai_url_problem

        if _xai_url_problem(self.base_url, allow_grok_proxy=True)[0] is not None:
            return False
        try:
            state = get_provider_auth_state("xai-oauth") or {}
            rows = read_credential_pool().get("xai-oauth", [])
        except Exception:  # health: allow BLE001 -- an unreadable login store cannot attest a session
            return False
        stored = [(state.get("tokens") or {}).get("access_token"), *(row.get("access_token") for row in rows)]
        return self.credential in stored

    def matches_portal(self) -> bool:
        """Portal usage is never fetched with an arbitrary agent key. Require the same stored grant."""
        from hermes_cli.auth import get_provider_auth_state

        try:
            state = get_provider_auth_state("nous") or {}
        except Exception:  # health: allow BLE001 -- an unreadable Portal grant cannot attest a session
            return False
        stored = str(state.get("inference_base_url") or DEFAULT_NOUS_INFERENCE_URL)
        endpoints = {url.rstrip("/") for url in (stored, usable_inference_url(state)) if url}
        return bool(self.credential and self.credential in (state.get("agent_key"), state.get("access_token"))
                    and self.base_url in endpoints)
