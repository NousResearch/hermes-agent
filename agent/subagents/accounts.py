"""Authorize per-child credentials *after* the backend and task model choose a provider."""
from __future__ import annotations

from dataclasses import replace


def _allowed(config, provider):
    grants = config.get("allowed_accounts")
    ids = grants.get(provider) if isinstance(grants, dict) else None
    return ids if isinstance(ids, list) else []


def account_routes(tasks, routes, config, parent):
    """Preserve only stable IDs for continue; never mutate a cached sibling route."""
    from hermes_cli.named_accounts import AccountError, _match, list_accounts

    for i, (task, route) in enumerate(zip(tasks, routes)):
        if route.error or task.get("account") is None:
            continue
        try:
            provider = route.creds.get("provider") or getattr(parent, "provider", None)
            allowed = _allowed(config, provider)
            if not isinstance(provider, str) or not allowed or route.profile_home is not None:
                raise AccountError("Account selection is not enabled for this delegated route.")
            selected = _match(list_accounts(provider), task["account"])
            if selected not in allowed:
                raise AccountError("This account is not authorized for delegation.")
            routes[i] = replace(route, request={**(route.request or {}), "account": selected})
        except AccountError as exc:
            routes[i] = replace(route, error=f"Task {i}: {exc}")
    return routes


def bind_account(runtime, account_id, config):
    """Use a new one-row pool for the first request, leases, refresh and retries."""
    from agent.credential_pool import load_pool
    from agent.subagents.config import _pool_serves_endpoint
    from hermes_cli.named_accounts import AccountError, account_view
    from hermes_cli.runtime_provider import choose_pool_key

    provider = runtime["provider"]
    if account_id not in _allowed(config, provider) or runtime.get("acp_command") or runtime.get("api_mode") == "codex_app_server":
        raise AccountError("Account selection is not authorized for this route.")
    pool = account_view(load_pool(provider), account_id)
    url = runtime["base_url"]
    if not url or not _pool_serves_endpoint(pool, provider, url):
        raise AccountError("The delegated account does not serve this endpoint.")
    entry = pool.entries()[0]
    if not entry.runtime_base_url:
        from hermes_cli.auth import PROVIDER_REGISTRY
        from hermes_cli.route_identity import normalize_route_base_url
        canonical = getattr(PROVIDER_REGISTRY.get(provider), "inference_base_url", None)
        if not canonical or normalize_route_base_url(canonical) != normalize_route_base_url(url):
            raise AccountError("The delegated account has no binding to this endpoint.")
    picked = choose_pool_key(pool, provider, model=runtime["model"], endpoint_url=url)
    if not picked:
        raise AccountError("The delegated account cannot serve this model.")
    runtime.update(api_key=picked.api_key, fallback_model=None)
    return pool
