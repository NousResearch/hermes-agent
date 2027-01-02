"""The route saved beside a usage anchor: what the provider reading was taken on, and who supplied its address."""
from __future__ import annotations

import logging
from typing import Any, Optional

logger = logging.getLogger(__name__)


def _route_origin(agent: Any) -> str:
    """Who supplied the address the agent runs on; unknown for a fallback, which is not the chat's own route."""
    try:
        from hermes_cli.runtime_provider_custom import route_origin
        return "" if agent._fallback_activated else route_origin(agent.provider, agent.requested_provider, agent.base_url)
    except Exception:
        logger.debug("route origin unknown", exc_info=True)
        return ""


def measured_route(agent: Any) -> Optional[dict[str, Any]]:
    """The route a provider reading was taken on, or None for a host that does not carry a whole one."""
    from agent.compaction import host_views
    from agent.compaction.context_accounting import _known_window, _text

    if not (isinstance(agent, host_views.ModelBound) and isinstance(agent, host_views.ProviderBound)
            and isinstance(agent, host_views.BaseUrlBound)):
        return None
    route: dict[str, Any] = {"model": agent.model, "provider": agent.provider, "base_url": agent.base_url}
    if not route["model"] or not all(isinstance(value, str) for value in route.values()):
        return None
    if window := _known_window(agent):
        route["context_length"] = window
    if origin := _route_origin(agent):
        route["route_origin"] = origin
    # Named providers and local servers run as a bare ``custom``: keep the name the turn asked for beside it.
    requested = _text(agent.requested_provider) if isinstance(agent, host_views.RequestedProviderBound) else None
    if requested not in (None, "", route["provider"]):
        route["requested_provider"] = requested
    return route
