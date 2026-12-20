"""Fail-closed URL identity normalization for model/provider routes, and the ``CredentialRoute`` a
provider spelling's credentials follow."""

from __future__ import annotations

import dataclasses
from typing import Any, Optional
from urllib.parse import urlsplit, urlunsplit

from hermes_cli.urllib_security import require_tls_or_loopback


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


def should_clear_context_pin(configured_model: Any, active_model: Any, configured_base_url: Any, active_base_url: Any,
                             configured_provider: Any, active_provider: Any) -> bool:
    """True when a configured ``model.context_length`` pin no longer matches its runtime route.
    Fail-closed: any error during route comparison returns ``True`` (drop the pin) so a stale window
    never silently inflates the compression threshold."""
    configured_model = str(configured_model or "").strip()
    if configured_model and configured_model != str(active_model or "").strip():
        return True
    try:
        from agent.agent_init import _context_route_mismatch
        return _context_route_mismatch(configured_base_url, active_base_url, configured_provider, active_provider)
    except Exception:
        return True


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


@dataclasses.dataclass(frozen=True)
class CredentialRoute:
    """Which account a session's spelling of a registry API-key provider draws on, and where the
    provider's saved key may go for it.

    ``owner`` is the pool key holding the spelling's credentials. A ``separate`` account (an alias the
    user entered rows for) never has the provider's own key resolver or pool stand in for it: the
    provider's saved ``key`` (read from ``key_source``) is bound to ``base_url``, the endpoint the route
    calls, spelled as configured and completed as requests reach it. Any other spelling leaves them empty
    and resolves as the provider.
    """

    provider: str
    owner: str
    separate: bool = False
    base_url: str = ""
    key: str = dataclasses.field(default="", repr=False)
    key_source: str = ""
    # A pool row's derived credential (#154360): ``provenance`` "pool" (a string preparation hook's
    # result) or "pool_derived" (a typed PoolRuntimeCredential, whose key never leaves ``origins``,
    # the provider's declared endpoints). ``credential_id`` is the row; ``generation`` is opaque and
    # changes on every install and renewal.
    provenance: str = ""
    origins: frozenset = frozenset()
    credential_id: Optional[str] = None
    generation: str = ""

    def admits(self, url: Any) -> bool:
        """Whether the saved key may be sent to ``url``: TLS (plaintext only to loopback), no userinfo,
        and this route's own endpoint, origin and path however either spells them
        (``normalize_route_base_url``); a derived pool key only inside its declared ``origins``."""
        try:
            parts = urlsplit(require_tls_or_loopback(str(url or "")))
        except ValueError:
            return False
        return (bool(self.base_url) and parts.username is None and parts.password is None
                and normalize_route_base_url(url) == normalize_route_base_url(self.base_url)
                and (self.provenance != "pool_derived" or self.declares(url)))

    def declares(self, url: Any) -> bool:
        """Whether ``url``'s origin is one of the provider's declared ``origins``."""
        return bool(url) and route_origin(url) in {route_origin(origin) for origin in self.origins}


def route_origin(url: Any) -> str:
    """``scheme://host[:port]`` of ``url`` as ``normalize_route_base_url`` spells it."""
    parts = urlsplit(normalize_route_base_url(url))
    return f"{parts.scheme}://{parts.netloc}"


def carry_credential_route(runtime: Any, kwargs: dict) -> dict:
    """``kwargs`` copied by hand from a resolved ``runtime``, with the runtime's credential route."""
    if isinstance(runtime, dict) and runtime.get("credential_route") is not None:
        kwargs["credential_route"] = runtime["credential_route"]
    return kwargs
