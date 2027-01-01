"""Fail-closed URL identity normalization for model/provider routes."""

from __future__ import annotations

import logging
from typing import Any, Optional
from urllib.parse import urlsplit, urlunsplit

logger = logging.getLogger(__name__)


# ``model.*`` keys bound to one endpoint: an inline credential and a credential pointer. A route
# change clears them, and profile inheritance never copies them to another profile.
ENDPOINT_CREDENTIAL_KEYS = ("api_key", "api")
ENDPOINT_KEY_POINTER_KEYS = ("key_env", "api_key_env")


def normalize_route_base_url(base_url: Any) -> str:
    """Canonicalize only proven-equivalent endpoint URL components."""
    raw = str(base_url or "")
    if not raw:
        return ""
    if any(ord(char) <= 0x20 for char in raw):
        return raw
    had_query_delimiter = "?" in raw.split("#", 1)[0]
    try:
        parsed = urlsplit(raw)
        hostname = parsed.hostname
        if not parsed.scheme or not hostname:
            return raw
        scheme = parsed.scheme.lower()
        if "%" in hostname:
            address, zone = hostname.split("%", 1)
            host = f"{address.lower()}%{zone}"
        else:
            host = hostname.lower()
        port = parsed.port
    except (TypeError, ValueError):
        return raw
    route_host = parsed.netloc.rsplit("@", 1)[-1]
    if route_host.startswith("[") or ":" in host:
        host = f"[{host}]"
    if port is not None and (scheme, port) not in {("http", 80), ("https", 443)}:
        host = f"{host}:{port}"
    if "@" in parsed.netloc:
        host = f"{parsed.netloc.rsplit('@', 1)[0]}@{host}"
    path = parsed.path
    if path.endswith("/") and not had_query_delimiter:
        path = path[:-1]
    normalized = urlunsplit((scheme, host, path, parsed.query, ""))
    if had_query_delimiter and not parsed.query:
        normalized += "?"
    return normalized


def provider_owns_route(
    provider: Any, base_url: Any, config: Any = None, *, metadata: bool = True
) -> Optional[bool]:
    """Whether ``model.base_url`` is *provider*'s own endpoint.

    ``True``: the host is the provider's registry/plugin endpoint or the endpoint of a
    ``providers:``/``custom_providers:`` entry that resolves to *provider*, or *provider* is bare
    ``custom``/``local`` (the URL *is* the route). ``False``: the host is another known provider's
    stock endpoint, or *provider* names a user entry with a different endpoint. ``None``: unknown
    host (a proxy, a LAN server) — nothing here can say whose it is. Offline: the registry lookup
    never fetches the models.dev catalog. *config* is the one whose entries define ownership;
    ``None`` reads the active profile's, else a user entry's name would own every host.
    Set *metadata* to false to ignore catalog-only host claims without suppressing inference claims.
    """
    from hermes_cli.providers import (
        get_provider, normalize_host_provider, normalize_provider, resolve_custom_provider, resolve_user_provider)
    from utils import base_url_hostname

    if config is None:
        from hermes_cli.config import load_config_readonly
        config = load_config_readonly()

    host = base_url_hostname(str(base_url or ""))
    if not host:
        return None
    raw = str(provider or "").strip().lower()
    canonical = normalize_provider(raw)
    if canonical in ("custom", "local"):
        # Bare custom / local-server aliases are configured BY model.base_url (#14676, #27132);
        # resolve_custom_provider would also self-heal bare "custom" to the first entry (#17478).
        return True
    cfg = config if isinstance(config, dict) else {}
    user_pdef = resolve_user_provider(raw, cfg.get("providers") or {}) or resolve_custom_provider(
        raw, cfg.get("custom_providers"))
    if user_pdef is not None and user_pdef.base_url:
        return base_url_hostname(user_pdef.base_url) == host
    pdef = get_provider(canonical, allow_network=False)
    if pdef is not None and pdef.base_url and base_url_hostname(pdef.base_url) == host:
        return True
    if pdef is None and user_pdef is None:
        return True
    from agent.model_metadata import _infer_provider_from_url
    inferred = _infer_provider_from_url(str(base_url), metadata=metadata)
    if inferred is None:
        return None
    # The typed name counts too: a legacy typed ``openai`` normalizes to OpenRouter yet runs as
    # direct OpenAI (expand_direct_api_alias), so api.openai.com stays its own endpoint.
    return normalize_host_provider(inferred) in (canonical, raw)


def provider_bound_base_url(provider: Any, base_url: Any) -> Optional[str]:
    """*base_url* when a credential the router picks for *provider* may be sent there, else None.

    The provider's own (or regional) host, a bare ``custom``/``local`` route, or Actual's loopback
    local server (keyless by design). An unknown or foreign host gets None, so the router keeps its
    pool row's endpoint instead of pairing that row's key with an unrelated destination.
    """
    url = str(base_url or "").strip()
    if not url:
        return None
    from hermes_cli.auth import is_actual_local_base_url
    from hermes_cli.providers import is_actual_route

    if is_actual_route(str(provider or "")) and is_actual_local_base_url(url):
        return url
    return url if provider_owns_route(provider, url) else None


def drop_stale_model_route(model_cfg: Any, provider: Any, config: Any = None) -> tuple[dict[str, Any], bool]:
    """Pop the route keys (``base_url``, ``api_mode``) a previous provider left in ``model:``
    when the block is re-pointed at *provider* without a fresh route (``hermes config set
    model.provider``). Mirrors what a persisted ``/model`` switch writes: the route is synced to
    the target, never carried over. Returns ``(popped {key: old value}, unverified)`` where
    ``unverified`` is True when a base_url of unknown ownership was kept — the caller should say so.
    A base_url that belongs to *provider* is kept together with its api_mode; with no base_url the
    api_mode alone is wire state of the old route and goes."""
    if not isinstance(model_cfg, dict):
        return {}, False
    base_url = str(model_cfg.get("base_url") or "").strip()
    owned = provider_owns_route(provider, base_url, config) if base_url else False
    if owned:
        return {}, False
    if owned is None:
        return {}, True
    popped = {k: model_cfg.pop(k) for k in ("base_url", "api_mode") if model_cfg.get(k) not in (None, "")}
    return popped, False


def configured_model_base_url(config: dict[str, Any]) -> str:
    """The endpoint of config.yaml's main model: ``model.base_url``, else its named provider's; "" if unknown."""
    from agent.agent_init import _configured_default_base_url
    from hermes_cli.config import get_compatible_custom_providers
    model_cfg = config.get("model")
    return _configured_default_base_url(config, model_cfg if isinstance(model_cfg, dict) else {},
                                        get_compatible_custom_providers(config))


def pin_holds_for_sibling(pin: Any, configured_model: str, active_model: str, base_url: Any, provider: Any,
                          config: Any = None) -> bool:
    """Whether the default model's ``model.context_length`` also limits *active_model* on the same route.

    Only when the provider's catalog gives both models the same window and the pin does not exceed it:
    another window is another model's business, and a pin above the catalog corrects that one model.
    Nothing else the user configured may touch either window or the route: only the configured built-in
    provider counts, without a custom entry for its endpoint or a window override for either model.
    Offline, so a turn, its compaction and an idle meter agree.
    *config* is the one the pin came from; ``None`` reads the active profile's."""
    if not isinstance(pin, int) or pin <= 0 or not (configured_model and active_model):
        return False
    try:
        from agent import model_metadata
        from agent.context_default_record import last_defaulted_context_length
        from agent.model_metadata_http import offline
        from agent.models_dev import _default_override_context
        from hermes_cli.auth import resolve_provider
        from hermes_cli.config import get_compatible_custom_providers, load_config_readonly
        from hermes_cli.config_providers import _entries_for_route
        from hermes_cli.model_switch_providers import expand_default_alias
        url, name = str(base_url or ""), str(provider or "")
        if model_metadata._is_custom_endpoint(url) and not model_metadata._is_known_provider_base_url(url):
            return False
        config = expand_default_alias(config if isinstance(config, dict) else load_config_readonly())
        wanted = str(config["model"].get("provider") or "auto").strip().lower()
        if "auto" in (wanted, name or "auto") or not resolve_provider(wanted) == resolve_provider(name) != "custom":
            return False
        custom = get_compatible_custom_providers(config)
        if any(_entries_for_route(url, custom, config)):
            return False
        windows = set()
        with offline(config):
            if _default_override_context(name) is not None:
                return False
            for model in (configured_model, active_model):
                if model_metadata._config_override_context_length(model, url, name, custom) is not None:
                    return False
                windows.add(model_metadata.get_model_context_length(
                    model, base_url=url, provider=name, custom_providers=custom))
                if last_defaulted_context_length() is not None:  # nobody knows this model
                    return False
        return len(windows) == 1 and pin <= windows.pop()
    except Exception:  # fail closed, as should_clear_context_pin: an unreadable window drops the pin
        logger.debug("context limit check for sibling model %s failed", active_model, exc_info=True)
        return False


def should_clear_context_pin(configured_model: Any, active_model: Any, configured_base_url: Any, active_base_url: Any,
                             configured_provider: Any, active_provider: Any, pin: Any = None, config: Any = None) -> bool:
    """True when a configured ``model.context_length`` pin no longer matches its runtime route.
    Fail-closed: any error during route comparison returns ``True`` (drop the pin) so a stale window
    never silently inflates the compression threshold. With the *pin* itself (and the *config* it came
    from) a sibling model it still limits keeps it (:func:`pin_holds_for_sibling`)."""
    from hermes_cli.model_normalize import same_served_model
    sibling = bool(str(configured_model or "").strip()) and not same_served_model(configured_model, active_model, active_base_url)
    if sibling and pin is None:
        return True
    try:
        from agent.agent_init import _context_route_mismatch
        if _context_route_mismatch(configured_base_url, active_base_url, configured_provider, active_provider):
            return True
    except Exception:
        return True
    return sibling and not pin_holds_for_sibling(
        pin, str(configured_model), str(active_model or ""), active_base_url, active_provider, config)


async def should_clear_context_pin_async(*args: Any) -> bool:
    """``should_clear_context_pin`` on a worker thread so async gateway handlers never run it on the
    event loop — the resolution chain is cache-only (``allow_network=False``) but can still do
    cold-start disk I/O."""
    import asyncio
    return await asyncio.to_thread(should_clear_context_pin, *args)


def drop_credentials_of_other_route(model_cfg: dict[str, Any], prior_model_cfg: Any) -> dict[str, Any]:
    """Drop a stored key unless *model_cfg* still names the route it was entered for.

    A custom endpoint's ``model.api_key`` / ``key_env`` belongs to that ONE endpoint: when the user
    switches to another endpoint without typing a key, keeping it sends endpoint A's secret to B.
    Same rule as ``model_switch.model_selection_config_updates`` (same provider and base_url)."""
    from hermes_cli.config import clear_model_endpoint_credentials
    prior = prior_model_cfg if isinstance(prior_model_cfg, dict) else {}
    same_route = (
        str(prior.get("provider") or "").strip().lower() == str(model_cfg.get("provider") or "").strip().lower()
        and normalize_route_base_url(prior.get("base_url")) == normalize_route_base_url(model_cfg.get("base_url")))
    if not same_route:
        clear_model_endpoint_credentials(model_cfg, clear_api_mode=False)
    return model_cfg
