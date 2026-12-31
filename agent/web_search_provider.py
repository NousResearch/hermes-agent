"""Web Search Provider ABC.

The single plugin-facing surface every web provider (brave-free, ddgs, searxng,
exa, parallel, tavily, keenable, firecrawl) implements; registered via
``PluginContext.register_web_search_provider()`` and selected by
``web.search_backend`` / ``web.extract_backend`` / ``web.backend``.

Response shapes (legacy contract, the tool wrapper does not translate)::

    search:  {"success": True, "data": {"web": [{"title", "url", "description", "position"}, ...]}}
    extract: {"success": True, "data": [{"url", "title", "content", "raw_content", "metadata"}, ...]}
    failure: {"success": False, "error": str}
"""

from __future__ import annotations

import abc
import os
from dataclasses import dataclass, field
from ipaddress import ip_address
from urllib.parse import urlsplit

import requests
from typing import Any, Dict, List

from agent.provider_base import ProviderBase


def get_provider_env(name: str) -> str:
    """Config-aware env lookup (``os.environ`` first, then ``~/.hermes/.env``) so
    credentials set through the config layer are visible in gateway sessions /
    delegate children / subprocess runs. Stripped value, or ``""`` when unset.

    Falls back to a bare ``os.getenv`` when the config module is unavailable (stripped installs, early
    import contexts). See #40190. Never when a profile secret scope is bound: a scoped miss means the
    served profile has no key, and ``os.environ`` holds the LAUNCH profile's — a routed profile without
    an Exa/Parallel key must be refused, not search on another profile's key.
    """
    try:
        from hermes_cli.config import get_env_value

        val = get_env_value(name)
    except Exception as exc:
        try:
            from agent.secret_scope import UnscopedSecretError
        except ImportError:
            UnscopedSecretError = ()  # type: ignore[assignment,misc]
        if isinstance(exc, UnscopedSecretError):
            raise
        val = None
    scope_bound, multiplex_active = _secret_scope_state()
    if val is None and multiplex_active and not scope_bound:
        from agent.secret_scope import UnscopedSecretError

        raise UnscopedSecretError(name, f"get_provider_env({name!r}) called with no active profile scope")
    if val is None and not scope_bound:
        val = os.getenv(name, "")
    return (val or "").strip()


def _secret_scope_state() -> tuple[bool, bool]:
    try:
        from agent.secret_scope import current_secret_scope, is_multiplex_active
    except Exception:
        return False, False
    return current_secret_scope() is not None, is_multiplex_active()


@dataclass(frozen=True)
class SearchGateway:
    base_url: str
    model: str
    api_key: str = field(repr=False)


def _is_loopback(host: str) -> bool:
    if host == "localhost":
        return True
    try:
        return ip_address(host).is_loopback
    except ValueError:
        return False


def _gateway_base_url(url: str, label: str) -> str:
    try:
        parsed = urlsplit(url)
        host = parsed.hostname or ""
        port = parsed.port
        # Match the actual request parser, without performing I/O or resolving DNS.
        requests.Request("POST", f"{url}/responses").prepare()
    except (ValueError, requests.RequestException):
        raise ValueError(f"{label}.base_url must be a valid absolute HTTPS URL") from None
    if not host or port == 0 or "\\" in url or any(ord(c) <= 32 or ord(c) == 127 for c in url):
        raise ValueError(f"{label}.base_url must be a valid absolute HTTPS URL")
    if "@" in parsed.netloc or "?" in url or "#" in url:
        raise ValueError(f"{label}.base_url must not include credentials, a query or a fragment")
    if parsed.scheme == "https" or (parsed.scheme == "http" and _is_loopback(host)):
        # Carry the validated, normalized scheme into the transport's direct-loopback check.
        return parsed.geturl()
    raise ValueError(f"{label}.base_url must use HTTPS unless it targets loopback")


def resolve_search_gateway(
    config: dict, section_name: str, *, official_env: str, official_providers: tuple[str, ...],
) -> SearchGateway:
    """Resolve a caller-selected Responses gateway using only its dedicated, scoped key."""
    from agent.custom_entry_pool import named_custom_entry  # health: allow PLC0415 -- custom-entry loading imports provider discovery
    from hermes_cli.profile_env import is_global_env  # health: allow PLC0415 -- CLI env classification at runtime, not provider discovery

    label = f"{section_name}.gateway"
    section = config.get(section_name)
    gateway = section.get("gateway") if isinstance(section, dict) else None
    if not isinstance(gateway, dict):
        raise ValueError(f"{label} must be a mapping with base_url, key_env, and model")
    base_url, key_env, model = (gateway.get(field) for field in ("base_url", "key_env", "model"))
    if not all(isinstance(v, str) and v.strip() for v in (base_url, key_env, model)):
        raise ValueError(f"{label} requires base_url, key_env, and model")
    key_env = key_env.strip()
    protected = {official_env.upper()}
    for provider in official_providers:
        _, entry = named_custom_entry(provider, config) or ("", {})
        protected.update(str(entry.get(name) or "").strip().upper() for name in ("key_env", "api_key_env"))
    if not key_env.isascii() or not key_env.isidentifier() or is_global_env(key_env.upper()) or key_env.upper() in protected:
        raise ValueError(f"{label}.key_env must name a dedicated gateway environment variable, not an official or global key")
    base_url = _gateway_base_url(base_url.strip().rstrip("/"), label)
    api_key = get_provider_env(key_env)
    if not api_key:
        raise RuntimeError(f"{label} key is missing from {key_env}")
    if any(not 33 <= ord(c) <= 126 for c in api_key):
        raise ValueError(f"{label} key must be a printable ASCII bearer token without whitespace")
    return SearchGateway(base_url, model.strip(), api_key)


class WebSearchProvider(ProviderBase):
    """Abstract base class for a web search/extract backend: implement :meth:`is_available`
    and at least one of :meth:`search` / :meth:`extract`; the ``supports_*`` flags route each capability."""

    @abc.abstractmethod
    def is_available(self) -> bool:
        """True when this provider can service calls. Cheap check only (env var, importable
        dep, instance URL) — NO network; runs at tool registration and on every ``hermes tools`` paint."""

    def supports_search(self) -> bool:
        """True if this provider implements :meth:`search`."""
        return True

    def is_keyless_available(self) -> bool:
        """True when this provider can serve calls WITHOUT credentials (public anonymous
        free tiers such as Exa / Parallel MCP); used only when NO provider is configured or
        keyed. Must never make :meth:`is_available` True, or the legacy preference walk would
        route keyed users onto a higher-priority backend's free tier. Cheap, no network."""
        return False

    def supports_extract(self) -> bool:
        """True if this provider implements :meth:`extract` (sync or ``async def`` —
        the dispatcher awaits coroutine functions)."""
        return False

    def search(self, query: str, limit: int = 5) -> dict[str, Any]:
        """Execute a web search. Callers gate on :meth:`supports_search`."""
        raise NotImplementedError(
            f"{self.name} does not support search (override supports_search)"
        )

    def extract(self, urls: list[str], **kwargs: Any) -> Any:
        """Extract content from URLs (callers gate on :meth:`supports_extract`); may be ``async def``.
        Returns ``[{"url", "title", "content", "raw_content", "metadata"?, "error"?}, ...]`` (``error``
        only on per-URL failure). Ignore unknown ``kwargs`` (``format``, ``include_raw``, ``max_chars``)."""
        raise NotImplementedError(
            f"{self.name} does not support extract (override supports_extract)"
        )
