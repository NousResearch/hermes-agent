"""A fallback entry without a key of its own runs on its provider's stored key, so its ``base_url`` must not be
another provider's endpoint (left over when the entry's provider was changed but its URL was kept)."""
from __future__ import annotations

import functools
import logging
from typing import Any

from agent.auxiliary_client import (
    _EXPLICIT_PROVIDER_BRANCHES,
    _LOCAL_SERVER_ALIASES,
    _normalize_aux_provider,
    _resolve_moa_aggregator,
)
from agent.model_metadata import _infer_provider_from_url
from hermes_cli.auth import PROVIDER_REGISTRY, has_usable_secret
from hermes_cli.fallback_config import get_fallback_chain, resolve_entry_api_key
from hermes_cli.models_catalog_static import provider_group_for_slug
from hermes_cli.runtime_provider import _loopback_hostname
from hermes_cli.runtime_provider_custom import _get_named_custom_provider
from hermes_constants import hermes_home_key
from providers import list_providers
from utils import base_url_hostname

logger = logging.getLogger(__name__)

# The wire was saved for the URL, so it goes with it (as in ``route_identity.drop_stale_model_route``).
_ENDPOINT_KEYS = frozenset({"base_url", "api_mode", "transport"})
_ADVICE = ("it is another provider's endpoint and the entry has no key of its own, so the entry runs on its "
           "provider's own endpoint. Remove base_url, or add key_env to the entry to use that endpoint.")


def _stock_hosts() -> set[tuple[str, str]]:
    """``(registered provider, its stock host)``; the host is "" for a provider with no fixed one."""
    rows = {(pc.id, base_url_hostname(pc.inference_base_url or "")) for pc in PROVIDER_REGISTRY.values()}
    return rows | {(p.name, host) for p in list_providers() for host in (p.get_hostname(), base_url_hostname(p.base_url or ""))}


def _serving(url: str, stock: set[tuple[str, str]]) -> set[str]:
    """The registered providers that serve ``url``'s host, known regional hosts included; none for a proxy
    or this machine."""
    host = base_url_hostname(url)
    if not host or _loopback_hostname(host):
        return set()
    known = _infer_provider_from_url(url, metadata=False)
    return {name for name, stock_host in stock if stock_host == host} | ({known} if known else set())


def _same_vendor(names: set[str], hosts: set[str], owners: set[str], host: str) -> bool:
    """Whether ``host`` (served by ``owners``) and the entry's provider belong to one vendor: the same provider, one
    registered domain, or one picker group (Kimi and MiniMax global/China, the DashScope plans, xAI key/OAuth).
    Those endpoints share accounts or keys, so a URL that crosses them can be deliberate."""
    groups = {provider_group_for_slug(name) for name in names} - {""}
    return bool(names & owners or groups & {provider_group_for_slug(owner) for owner in owners}
                or host.split(".")[-2:] in [own.split(".")[-2:] for own in hosts if own])


def _has_credential(named: dict[str, Any]) -> bool:
    """Whether the config gives this ``providers:`` entry a credential; the customary ``api_key: ollama`` is none."""
    key = str(named.get("api_key") or "")
    return bool(has_usable_secret(key) and key.lower() not in _LOCAL_SERVER_ALIASES
                or any(named.get(k) for k in ("key_env", "key_cmd", "extra_headers")))


def _named(name: str) -> dict[str, Any] | str | None:
    """The ``providers:`` entry ``name`` selects. ``custom`` for a local server's name (``ollama``, ``vllm``, ...) whose
    entry has no credential: with no key to protect, the name still only stands for the fallback entry's URL."""
    named = _get_named_custom_provider(name, resolve_credentials=False)
    return "custom" if named and _normalize_aux_provider(name) == "custom" and not _has_credential(named) else named


def _client_pick(name: str, model: Any) -> dict[str, Any] | str:
    """The ``providers:`` entry or built-in whose key ``resolve_provider_client`` uses for ``name``, by its own lookup
    order: ``main`` is the active provider, a MoA preset its aggregator, and a built-in with a branch there is never
    replaced by an entry, but a local server's name is."""
    routed = _normalize_aux_provider(name)
    if routed == "moa" and (aggregator := _resolve_moa_aggregator(model)[0]):
        name = aggregator.strip().lower()
        routed = _normalize_aux_provider(name)
    if routed not in _EXPLICIT_PROVIDER_BRANCHES or name.removeprefix("custom:") in _LOCAL_SERVER_ALIASES:
        return _named(name) or _named(routed) or routed
    return routed


def _session_start_pick(name: str, _model: Any) -> dict[str, Any] | str:
    """The same for ``resolve_runtime_provider``; "" when it refuses the name, when the name only stands for the URL, and
    for a MoA preset, which has no key of its own there. ``custom:<local server>`` does run on the entry of that name, but
    the client pick already counts it. The exceptions are ``custom:local`` and ``custom:custom``: the client resolver never
    finds their entry, and without the URL it would move a turn to whichever provider has a key, so the URL is kept."""
    routed, by_entry = _normalize_aux_provider(name), name in ("main", "custom:main")
    if name == "moa" or (routed == "custom" and not by_entry):
        return ""
    return _named(name) or ("" if by_entry or name.startswith("custom:") else routed)


def _key_providers(entry: dict[str, Any], stock: set[tuple[str, str]]) -> list[tuple[set[str], set[str]]]:
    """``(registered names, hosts)`` of every provider whose stored key the entry can run on, none when its name only
    stands for its URL. Session start and the client resolver can pick different providers for one name: both count."""
    found, name = [], str(entry.get("provider") or "").strip().lower()
    for pick in (_client_pick, _session_start_pick):
        try:
            provider = pick(name, entry.get("model"))
        except Exception:  # health: allow BLE001 -- the resolver fails on this broken config too, so it sends no key
            logger.debug("Could not resolve the %s fallback entry", name, exc_info=True)
            continue
        if isinstance(provider, str):
            hosts = {stock_host for stock_name, stock_host in stock if stock_name == provider}
            if hosts and provider != "custom":
                found.append(({provider}, hosts))
        else:
            try:
                found.append((_serving(provider["base_url"], stock), {base_url_hostname(provider["base_url"])}))
            except ValueError:  # the entry's URL would still be used with this provider's key: no host suits it
                found.append((set(), set()))
    return found


def _judge(entry: dict[str, Any]) -> str:
    url = str(entry.get("base_url") or "").strip()
    stock, host = _stock_hosts(), base_url_hostname(url)
    owners = _serving(url, stock)
    if not owners or all(_same_vendor(names, hosts, owners, host) for names, hosts in _key_providers(entry, stock)):
        return ""
    return "" if resolve_entry_api_key(entry) else host


def _other_provider_host(entry: dict[str, Any]) -> str:
    """The host of ``entry``'s ``base_url`` when the entry has no key of its own and the host is a registered
    provider's of another vendor, else "". A proxy, relay or local server is never judged, nor is an entry whose
    provider is only a name for its URL (``custom``, a bare ``openai``, a local server whose entry has no key)."""
    try:
        return _judge(entry)
    except Exception:  # health: allow BLE001 -- a malformed URL or an unreadable key_env fails this entry when it resolves, not the chain
        logger.debug("Could not judge the base_url of the %s fallback entry", entry.get("provider"), exc_info=True)
        return ""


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
