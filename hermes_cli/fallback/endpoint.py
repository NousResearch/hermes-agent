"""A fallback entry without a key of its own runs on its provider's stored key, so its ``base_url`` must not be
another provider's endpoint (left over when the entry's provider was changed but its URL was kept)."""
from __future__ import annotations

import functools
import logging
from typing import Any

from agent.model_metadata import _infer_provider_from_url
from hermes_cli.auth import PROVIDER_REGISTRY
from hermes_cli.fallback_config import get_fallback_chain, resolve_entry_api_key
from hermes_cli.models import normalize_provider
from hermes_cli.models_catalog_static import provider_group_for_slug
from hermes_cli.route_identity import provider_owns_route
from hermes_cli.runtime_provider import _is_other_provider_inference_host
from hermes_cli.runtime_provider_custom import expand_direct_api_alias
from hermes_constants import hermes_home_key
from providers import list_providers
from utils import base_url_hostname

logger = logging.getLogger(__name__)

# The wire was saved for the URL, so it goes with it (as in ``route_identity.drop_stale_model_route``).
_ENDPOINT_KEYS = frozenset({"base_url", "api_mode", "transport"})
_ADVICE = ("it is another provider's endpoint and the entry has no key of its own, so the entry runs on its "
           "provider's own endpoint. Remove base_url, or add key_env to the entry to use that endpoint.")


def _same_vendor(provider: str, url: str, host: str) -> bool:
    """Whether ``host`` is served by ``provider``'s own vendor: one registered domain, or one picker group
    (Kimi global/China, MiniMax global/China/OAuth, the DashScope plans, xAI key/OAuth). Those endpoints
    share accounts or keys, so a URL that crosses them can be deliberate."""
    slug = normalize_provider(provider)
    rows = [(pc.id, base_url_hostname(pc.inference_base_url or "")) for pc in PROVIDER_REGISTRY.values()]
    rows += [(p.name, h) for p in list_providers() for h in (p.get_hostname(), base_url_hostname(p.base_url or ""))]
    domain = host.split(".")[-2:]
    if any(row_host and row_host.split(".")[-2:] == domain for name, row_host in rows if name == slug):
        return True
    owners = {name for name, row_host in rows if row_host == host} | {_infer_provider_from_url(url, metadata=False)}
    group = provider_group_for_slug(slug)
    return bool(group) and any(provider_group_for_slug(owner or "") == group for owner in owners)


def _other_provider_host(entry: dict[str, Any]) -> str:
    """The host of ``entry``'s ``base_url`` when the entry has no key of its own and the host is a registered
    provider's of another vendor, else "". A proxy, relay or local server is never judged, nor is an entry whose
    provider is only a name for its URL (``custom``, ``local``, a bare ``openai``)."""
    provider = str(entry.get("provider") or "").strip().lower().removeprefix("custom:")
    url = str(entry.get("base_url") or "").strip()
    if not url or expand_direct_api_alias(provider, url)[0] == "custom":
        return ""
    if not _is_other_provider_inference_host(provider, url) or provider_owns_route(provider, url, metadata=False) is not False:
        return ""
    host = base_url_hostname(url).lower()
    return "" if _same_vendor(provider, url, host) or resolve_entry_api_key(entry) else host


@functools.lru_cache(maxsize=256)
def _warn_ignored(home: str, provider: str, host: str) -> None:
    """Once per profile, provider and host: the chain is walked on every fallback."""
    logger.warning("Ignoring base_url on %s of the %s fallback entry: %s", host, provider, _ADVICE)


def own_endpoint_entry(entry: dict[str, Any]) -> dict[str, Any]:
    """``entry`` as a fallback switch uses it: without its endpoint settings when a keyless entry names
    another provider's endpoint, so the provider's stored key stays on that provider's own endpoint."""
    host = _other_provider_host(entry)
    if not host:
        return entry
    _warn_ignored(hermes_home_key(), str(entry.get("provider")), host)
    return {key: value for key, value in entry.items() if key not in _ENDPOINT_KEYS}


def own_endpoint_chain(config: dict[str, Any] | None) -> list[dict[str, Any]]:
    """:func:`get_fallback_chain` with every entry as a switch uses it."""
    return [own_endpoint_entry(entry) for entry in get_fallback_chain(config)]


def describe_other_provider_endpoints(chain: list[dict[str, Any]]) -> dict[int, str]:
    """``{chain index: text}`` for the entries whose ``base_url`` a switch ignores. Names the host only."""
    hosts = {index: _other_provider_host(entry) for index, entry in enumerate(chain)}
    return {index: f"base_url on {host} is ignored: {_ADVICE}" for index, host in hosts.items() if host}
