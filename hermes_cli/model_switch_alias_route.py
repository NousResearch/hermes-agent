"""Which provider a ``model_aliases`` entry with its own ``base_url`` routes as once ``/model`` adopts it.

Split out of ``hermes_cli/model_switch.py`` (at its line cap); its alias routing steps call it."""

from __future__ import annotations

from typing import Any

from hermes_cli.providers import resolve_provider_full
from hermes_cli.route_identity import normalize_route_base_url


def alias_endpoint_owner(st: Any, alias: Any) -> str:
    """``st.target_provider`` (a ``model_switch._Switch``), or bare ``custom`` when *alias* sends a
    configured endpoint provider elsewhere.

    A configured entry (``custom_providers`` / ``providers:``, or bare ``custom``, which takes its
    identity from ``model.base_url``) owns one endpoint and its credential. Kept as the route of an
    alias at another endpoint, every turn re-resolves the entry and sends the entry's endpoint or key,
    not the alias's (#161848). The alias endpoint is a bare endpoint route of its own instead."""
    from hermes_cli.runtime_provider import _resolves_to_custom

    provider = st.target_provider
    pdef = resolve_provider_full(provider, st.user_providers, st.custom_providers) if provider else None
    alias_url = normalize_route_base_url(getattr(alias, "base_url", ""))
    owns_endpoint = pdef is not None and bool(pdef.base_url) and (
        pdef.source == "user-config" or _resolves_to_custom(pdef.id))
    if not alias_url or not owns_endpoint:
        return provider
    return provider if alias_url == normalize_route_base_url(pdef.base_url) else "custom"
