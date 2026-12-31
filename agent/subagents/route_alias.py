"""``model_alias`` delegation routes: core turns a ``model_aliases`` name into the child's model, provider, endpoint
and key when the child is spawned. The backend that named it never sees the key, and a later edit of the alias
reaches every route that names it. A route's plain ``model`` is never read as an alias."""

from __future__ import annotations

import re
from typing import Any, Mapping

from agent.delegation_provider import DelegationRouteError
from agent.subagents.config import _resolve_delegation_credentials

#: What the alias decides. A route naming one of these beside it is ambiguous, so it is refused.
ALIAS_OWNED_KEYS = ("model", "provider", "base_url", "api_key")


def names_alias(route: Mapping[str, Any]) -> bool:
    return route.get("model_alias") not in (None, "")


def _unset_key_reason(alias: Any) -> str:
    """Why an alias that declares a key of its own has none, or "" when it declares none: running it anyway would
    bill whichever key the provider or the parent has."""
    from hermes_cli.runtime_provider_missing_key import where_to_set_key

    raw = (alias.api_key or "").strip()
    variable = raw[2:-1].strip() if raw else (alias.key_env or "").strip()  # a literal key is never unset
    if variable:
        return f"it reads {variable}, which is not set for this profile. {where_to_set_key(variable)}"
    return f"its api_key {raw!r} names no variable." if raw else ""


def _without_url_credentials(text: str, url: str) -> str:
    """*text* with *url*, as configured or as the resolver respells it, reduced to its public parts."""
    from hermes_cli.plugin_sdk.adapters import _public_url
    from hermes_cli.route_identity import normalize_route_base_url

    raw = url.strip()
    spellings = sorted({raw.rstrip("/"), normalize_route_base_url(raw).rstrip("/")}, key=len, reverse=True)
    public = (_public_url(raw) or "its endpoint").rstrip("/")
    return re.sub("|".join(map(re.escape, spellings)), lambda _: public, text)


def alias_credentials(route: Mapping[str, Any], parent_agent: Any) -> dict[str, Any]:
    """The child credential bundle for *route*'s alias, or :class:`DelegationRouteError` naming the alias."""
    from hermes_cli.config import load_config_readonly
    from hermes_cli.model_switch import direct_alias_runtime_request
    from hermes_cli.model_switch_providers import configured_alias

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
    if key is None and (reason := _unset_key_reason(alias)):
        raise DelegationRouteError(f"Model alias {name!r} cannot run: {reason}")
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
            reason = _without_url_credentials(reason, alias.base_url)
        raise DelegationRouteError(f"Model alias {name!r} cannot run: {reason}") from exc
    return {**creds, "own_key": True} if key and creds["api_key"] == key else creds
