"""User-declared model prices: the opt-in ``pricing_overrides:`` list in config.yaml.

For reports only. A declared rate must never change what a request does: code that decides something from a
price reads ``get_pricing_entry`` or passes ``use_declared=False`` to ``estimate_usage_cost``.
"""

from __future__ import annotations

import logging
from decimal import Decimal
from typing import Any, Optional

from agent.usage_pricing import BillingRoute, PricingEntry, resolve_billing_route

logger = logging.getLogger(__name__)

_RATE_KEYS = ("input_per_million", "output_per_million", "cache_read_per_million", "cache_write_per_million", "request_cost")


def _entry_from_row(row: dict[str, Any]) -> Optional[PricingEntry]:
    """The row's rates, or None when a required one is missing or any is not a finite, non-negative number."""
    try:
        rates = {key: Decimal(str(row[key])) for key in _RATE_KEYS if row.get(key) is not None}
    except ArithmeticError:
        rates = {}
    if not {"input_per_million", "output_per_million"} <= rates.keys() or not all(
            rate.is_finite() and rate >= 0 for rate in rates.values()):
        logger.debug("Ignoring pricing_overrides entry for %s: rates missing or not usable", row.get("model"))
        return None
    source_url, version = row.get("source_url"), row.get("pricing_version")
    # Cached tokens without a rate of their own are ordinary input, not an unknown cost.
    base = rates["input_per_million"]
    return PricingEntry(
        input_cost_per_million=base, output_cost_per_million=rates["output_per_million"],
        cache_read_cost_per_million=rates.get("cache_read_per_million", base),
        cache_write_cost_per_million=rates.get("cache_write_per_million", base),
        request_cost=rates.get("request_cost"), source="user_override",
        source_url=str(source_url) if source_url else None, pricing_version=str(version) if version else None,
    )


def _model_matches(declared: str, model: str) -> bool:
    """Same id, or either side is the last path segment of the other."""
    return declared == model or declared.rsplit("/", 1)[-1] == model or declared == model.rsplit("/", 1)[-1]


def _provider_matches(declared: str, route: BillingRoute) -> bool:
    """*declared* names the billed provider (any alias), or the configured endpoint the call went to: a named
    custom provider is billed as plain ``custom``, so its name is recovered from the endpoint URL."""
    from hermes_cli.route_identity import normalize_route_base_url
    from hermes_cli.runtime_provider_custom import _get_named_custom_provider
    from providers import get_provider_profile

    def canonical(name: str) -> str:
        profile = get_provider_profile(name)
        return profile.name if profile else name

    if declared == route.provider:
        return True
    if not declared.startswith("custom:") and (
            canonical(resolve_billing_route(route.model, provider=declared).provider) == canonical(route.provider)):
        return True
    named = _get_named_custom_provider(declared, resolve_credentials=False) if declared and route.base_url else None
    return bool(named) and normalize_route_base_url(named["base_url"]) == normalize_route_base_url(route.base_url)


def declared_pricing_entry(route: BillingRoute) -> Optional[PricingEntry]:
    """The first usable ``pricing_overrides`` entry for *route*, else None."""
    from hermes_cli.config import load_config_readonly
    from hermes_cli.config_backend import ConfigBackendUnavailable

    try:
        rows = load_config_readonly().get("pricing_overrides")
    except (Exception, ConfigBackendUnavailable):  # health: allow BLE001 -- pricing is optional (the outage is a SystemExit)
        logger.debug("pricing_overrides unreadable; using published prices", exc_info=True)
        return None
    for row in rows if isinstance(rows, list) else ():
        if not isinstance(row, dict):
            continue
        provider, model = (str(row.get(key) or "").strip().lower() for key in ("provider", "model"))
        if not model or not _model_matches(model, route.model.lower()):
            continue
        entry = _entry_from_row(row)
        if entry and _provider_matches(provider, route):
            return entry
    return None
