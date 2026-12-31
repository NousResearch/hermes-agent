"""``model_alias`` delegation routes: core turns a ``model_aliases`` name into the child's model, provider, endpoint
and key when the child is spawned. The backend that named it never sees the key, and a later edit of the alias
reaches every route that names it. A route's plain ``model`` is never read as an alias."""

from __future__ import annotations

from typing import Any, Mapping

from agent.delegation_provider import DelegationRouteError
from agent.subagents.config import _resolve_delegation_credentials

#: What the alias decides. A route naming one of these beside it is ambiguous, so it is refused.
ALIAS_OWNED_KEYS = ("model", "provider", "base_url", "api_key")


def names_alias(route: Mapping[str, Any]) -> bool:
    return route.get("model_alias") not in (None, "")


def alias_credentials(route: Mapping[str, Any], parent_agent: Any) -> dict[str, Any]:
    """The child credential bundle for *route*'s alias, or :class:`DelegationRouteError` naming the alias."""
    from hermes_cli.config import load_config_readonly
    from hermes_cli.model_switch import direct_alias_runtime_request
    from hermes_cli.model_switch_providers import configured_alias
    from hermes_cli.plugin_sdk.adapters import _public_url

    name = route["model_alias"]
    if not isinstance(name, str):
        raise DelegationRouteError("this route's 'model_alias' must be a string.")
    if both := [key for key in ALIAS_OWNED_KEYS if route.get(key)]:
        raise DelegationRouteError(
            f"this route names the model alias {name!r} and also sets {', '.join(both)}. Use one or the other.")
    alias = configured_alias(name, dict(load_config_readonly() or {}))
    if alias is None:
        raise DelegationRouteError(
            f"Model alias {name!r} is not configured (model_aliases in config.yaml), so this task was not started.")
    provider, key = direct_alias_runtime_request(alias)
    resolved = {**route, "model": alias.model}
    if alias.base_url:  # the endpoint decides the provider and which key may go there
        resolved.update(base_url=alias.base_url, api_key=key)
    else:
        resolved["provider"] = provider
    try:
        creds = _resolve_delegation_credentials(
            resolved, parent_agent, **({"provider_api_key": key} if key and not alias.base_url else {}))
    except ValueError as exc:
        reason = str(exc)
        if alias.base_url:  # the URL may carry a credential, and this text reaches the model
            reason = reason.replace(alias.base_url.strip(), _public_url(alias.base_url) or "its endpoint")
        raise DelegationRouteError(f"Model alias {name!r} cannot run: {reason}") from exc
    return {**creds, "own_key": True} if key and creds["api_key"] == key else creds
