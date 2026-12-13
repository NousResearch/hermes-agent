"""Auxiliary client for OAuth-shaped model-provider plugins (``auth_type`` oauth_external / oauth_device_code).

Built-in OAuth routes (nous, openai-codex, xai-oauth) have their own branches in ``auxiliary_client``.
A plugin OAuth provider reaches this one: its credential is the pooled row ``hermes auth add <name>``
wrote, and its transport comes from ``ProviderProfile.create_client``. ``CredentialPool.select()``
rotates an expiring row before leasing it, so compression and titling never send a dead bearer.
"""

from __future__ import annotations

from typing import Any


def _configured_endpoint(provider: str) -> str:
    """The endpoint the main runtime would use: ``model.base_url`` when ``model.provider`` is this
    provider (a relay / proxy override), else the registered profile's own."""
    from hermes_cli.auth import PROVIDER_REGISTRY
    from hermes_cli.runtime_provider import _config_base_url_for_provider, _get_model_config
    pconfig = PROVIDER_REGISTRY.get(provider)
    return _config_base_url_for_provider(_get_model_config(), provider) or (pconfig.inference_base_url if pconfig else "")


def resolve_plugin_oauth_client(req: Any) -> tuple[Any, Any]:
    """``(client, model)`` for ``req.provider``, or ``(None, None)`` when signed out or transport-less.

    An explicit key from the main runtime wins, so aux shares the session's bearer.
    """
    from agent import auxiliary_client as aux

    provider = req.provider
    api_key = aux._normalize_api_key(req.explicit_api_key)
    entry = None
    if not api_key:
        _exists, entry = aux._select_pool_entry(provider, req.model)
        api_key = str(getattr(entry, "runtime_api_key", "") or "") if entry is not None else ""
    base_url = (req.explicit_base_url or str(getattr(entry, "runtime_base_url", "") or "")
                or _configured_endpoint(provider)).strip().rstrip("/")
    client = aux._api_key_profile_supplied_client(provider, api_key=api_key, base_url=base_url) if api_key else None
    if client is None:
        aux._log_once_debug(aux._LOGGED_UNSUPPORTED_OAUTH_KEYS, provider,
                            "resolve_provider_client: OAuth provider %s has no signed-in credential or "
                            "plugin transport, try 'auto'", provider)
        return None, None
    model = aux._normalize_resolved_model(req.model or aux._get_aux_model_for_provider(provider), provider)
    return aux._route_client(req, client, model)


def mixed_aux_pool(provider: str, normalized: str, loader: Any, base_url: Any, api_key: Any,
                   model: Any = None) -> tuple[Any, Any]:
    """The aux pool scoped to the mixed-auth method for this call; returns (mode, pool)."""
    from agent import auxiliary_client as aux
    from hermes_cli.runtime_provider import auxiliary_mixed_auth

    pool = aux.pool_for_aux_provider(provider, normalized, loader, base_url)
    return auxiliary_mixed_auth(normalized, pool, base_url=base_url or "", api_key=api_key, model=model)


def cached_pool_api_key(provider: str, model: Any, base_url: Any, api_key: Any, runtime: Any) -> Any:
    """Pick a cached route's key without bypassing pool rotation or passing OAuth as an explicit PAT."""
    import contextlib

    from agent import auxiliary_client as aux
    from hermes_cli.runtime_provider import choose_pool_key

    normalized = aux._normalize_aux_provider(provider)
    if api_key or normalized == "anthropic":
        return api_key
    mode, pool = mixed_aux_pool(provider, normalized, lambda key: aux._load_pool_with_credentials(key, " (peek)"),
                                base_url, api_key, model)
    if mode == "oauth":
        return api_key
    with contextlib.suppress(Exception):  # An unreadable pool leaves the resolver's own key.
        if (row := aux.main_pool_row(provider, runtime, pool)) is not None:
            return aux._pool_runtime_api_key(row) or api_key
        resolved = aux._normalize_resolved_model(model, provider) if model else None
        if (key := choose_pool_key(pool, provider, model=resolved, mode="peek")) is not None:
            return key.api_key.strip() or api_key
    return api_key


def mixed_cache_hint(normalized: str, pool: Any, *, base_url: Any, api_key: Any, from_main: bool,
                     model: Any) -> tuple[Any, Any]:
    """Ready cache hint for a mixed-auth pool, else (None, scoped pool) so the caller derives its own."""
    from agent import auxiliary_client as aux
    from hermes_cli.runtime_provider import auxiliary_mixed_auth, mixed_auth_cache_stamp

    mode, pool = auxiliary_mixed_auth(normalized, pool, base_url=base_url or "", api_key=api_key,
                                      from_main=from_main, model=model)
    if mode == "oauth":
        return f"{normalized}:{mode}:{mixed_auth_cache_stamp(pool)}:{aux._pool_credential_digest(pool)}", pool
    if pool is None:
        return f"{normalized}:{mode}:empty", pool
    return None, pool


def oauth_main_runtime(provider: str, api_key: Any) -> Any:
    """Main-runtime dict for ``resolve_provider_client`` when *provider* is mixed-auth, else None."""
    from providers import get_provider_profile

    profile = get_provider_profile(provider)
    return {"provider": provider, "api_key": api_key} if profile and profile.oauth_base_url else None


def resolve_mixed_oauth_client(req: Any, provider: str, creds: Any) -> Any:
    """(client, model) from the OAuth rows of a mixed-auth pool, (None, None) to refuse, or None to fall through."""
    from agent import auxiliary_client as aux
    from providers import get_provider_profile

    profile = get_provider_profile(provider)
    if not profile or not profile.oauth_base_url:
        return None
    from hermes_cli.runtime_provider import auxiliary_mixed_auth, choose_pool_key

    explicit = aux._normalize_api_key(req.explicit_api_key)
    mode, scoped = auxiliary_mixed_auth(
        provider, aux.load_pool(provider), base_url=req.explicit_base_url or "", api_key=explicit,
        creds=creds, model=req.model, from_main=bool(
            explicit and req.main_runtime and req.main_runtime.get("api_key") == explicit))
    if mode == "refuse":
        return None, None
    if mode != "oauth":
        return None
    probe = aux._aux_probe_active()
    picked = (req.pool_choice.choose_oauth(scoped, provider, req.model, profile.oauth_base_url, read_only=probe)
              if req.pool_choice else choose_pool_key(scoped, provider, model=req.model,
                                                      mode="choose" if probe else "select"))
    if picked is None:
        return None, None
    headers = aux._endpoint_default_headers(profile.oauth_base_url, provider, is_vision=req.is_vision, xai=True)
    client = (aux._create_openai_client(api_key=picked.api_key, base_url=profile.oauth_base_url) if probe else
              aux._api_key_profile_supplied_client(provider, api_key=picked.api_key,
                                                   base_url=profile.oauth_base_url, default_headers=headers))
    return aux._route_client(req, client, aux._normalize_resolved_model(
        req.model or profile.default_aux_model, provider))


def bound_oauth_rungs(route: Any, first_err: Any, repairs: tuple, accept: Any):
    """Retry a gateway-bound OAuth row once — refresh its own row after a 401, else stop. False when unbound."""
    from agent import auxiliary_client as aux

    row_id = getattr(getattr(first_err.error, "request", None), "extensions", {}).get("hermes_bound_oauth")
    if not row_id:
        return False
    if first_err.verdict.status_code == 401:
        from hermes_cli.runtime_provider import refresh_bound_aux_oauth

        fresh = refresh_bound_aux_oauth(route.resolved_provider, row_id,
                                        aux._failure_sender(route, first_err).api_key)
        if fresh:
            step = aux._LadderStep("retry_same_provider",
                                   (route.resolved_provider, route.resolved_model, repairs, fresh))
            resp, err = yield from aux._rung(step, accept, route)
            return resp, err
    return None, first_err
