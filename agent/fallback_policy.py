"""Fallback-entry request policy: ``service_tier_override``.

A ``fallback_providers`` entry may opt out of the premium service tier the session requests
(``service_tier_override: normal``) while that entry's route is active. The policy rides with the
route, never with the session's configured request overrides: the active entry's policy lives on
the agent as ``_active_fallback_service_tier_override`` (recorded in the ``_primary_runtime``
snapshot for a route selected before or during construction) and is applied to a deep copy of the
request overrides immediately before transport kwargs are built.
"""

from __future__ import annotations

import logging
from copy import deepcopy
from typing import Any, Literal, Mapping, NamedTuple, Optional

logger = logging.getLogger(__name__)

ServiceTierOverride = Literal["normal"]
# Premium selectors a ``normal`` route never sends, at the top level or inside ``extra_body``.
_TIER_FIELDS = ("service_tier", "speed")


def normalize_fallback_service_tier_override(value: Any) -> Optional[ServiceTierOverride]:
    """``None`` disables the policy; ``normal`` (any case, surrounding whitespace) enables it.
    Anything else raises ``ValueError``."""
    if value is None:
        return None
    if isinstance(value, str) and value.strip().lower() == "normal":
        return "normal"
    raise ValueError("service_tier_override must be 'normal' or null")


def _selected_policy(entry: Mapping[str, Any]) -> Optional[ServiceTierOverride]:
    """The entry's validated policy. An unsupported value warns without echoing the configured
    value into the log, and leaves the route's request policy unchanged."""
    try:
        return normalize_fallback_service_tier_override(entry.get("service_tier_override"))
    except ValueError:
        logger.warning("Ignoring unsupported fallback service_tier_override; supported value: normal")
        return None


def validated_fallback_entry(entry: dict[str, Any]) -> dict[str, Any]:
    """Freeze this rung's policy before resolving its endpoint or credentials."""
    if "service_tier_override" not in entry:
        return entry
    return {**entry, "service_tier_override": _selected_policy(entry)}


def runtime_with_fallback_service_tier_override(
    runtime: Mapping[str, Any], entry: Mapping[str, Any],
) -> dict[str, Any]:
    """``runtime`` (resolved for the fallback ``entry`` before any agent exists) carrying that
    entry's policy as ``fallback_service_tier_override``, for the agent constructor."""
    resolved = dict(runtime)
    resolved.pop("fallback_service_tier_override", None)
    if policy := _selected_policy(entry):
        resolved["fallback_service_tier_override"] = policy
    return resolved


def activate_fallback_service_tier_override(agent: Any, entry: Mapping[str, Any]) -> Optional[ServiceTierOverride]:
    """Make ``entry``'s policy the active one for ``agent``'s current route (replacing or clearing
    the previous route's)."""
    agent._active_fallback_service_tier_override = policy = _selected_policy(entry)
    return policy


def apply_fallback_service_tier_override(
    request_overrides: Optional[Mapping[str, Any]], active_override: Optional[str],
) -> dict[str, Any]:
    """The request overrides the active route sends: always a deep copy of ``request_overrides``;
    under ``normal`` without the premium tier selectors (top level and ``extra_body``), every other
    field preserved."""
    effective = deepcopy(dict(request_overrides or {}))
    if active_override != "normal":
        return effective
    for field in _TIER_FIELDS:
        effective.pop(field, None)
    extra_body = effective.get("extra_body")
    if isinstance(extra_body, dict):
        for field in _TIER_FIELDS:
            extra_body.pop(field, None)
    return effective


class FallbackDestination(NamedTuple):
    """The selected auxiliary route, including the policy to keep across credential refreshes."""

    provider: str
    base_url: str
    api_mode: Optional[str]
    model: Optional[str]
    service_tier_override: Optional[str] = None

    @classmethod
    def from_client(cls, client: Any) -> FallbackDestination | None:
        destination = getattr(client, "_hermes_fallback_destination", None)
        return destination if isinstance(destination, cls) else None

    @classmethod
    def carry(cls, source: Any, target: Any) -> None:
        if target is not None and (destination := cls.from_client(source)) is not None:
            target._hermes_fallback_destination = destination

    @classmethod
    def cacheable(cls, client: Any) -> bool:
        # Never cache an auto fallback under the unavailable primary's key.
        return client is not None and cls.from_client(client) is None

    @staticmethod
    def filter_request(kwargs: dict, destination: FallbackDestination | None, outer_tier: str | None = None) -> dict:
        """A virtual fallback (MoA) also constrains each physical request, including rebuilt retries."""
        if outer_tier == "normal" or (destination is not None and destination.service_tier_override == "normal"):
            return apply_fallback_service_tier_override(kwargs, "normal")
        return kwargs
