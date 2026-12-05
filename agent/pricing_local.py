"""User-local pricing overrides and display currency (``pricing_local.json``).

Canonical token accounting stays USD; this file only overrides lookup rates and
the currency symbol shown by ``format_cost_label``. Missing file → no effect;
malformed file → one warning, ignored.
"""

from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass, fields, replace, fields, replace
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any, Optional

from hermes_constants import get_hermes_home

logger = logging.getLogger(__name__)

_ENV_PATH = "HERMES_PRICING_LOCAL_FILE"
_DEFAULT_NAME = "pricing_local.json"
_WARNED_MALFORMED = False

_UNSET = object()
_cached: Any = _UNSET


@dataclass(frozen=True)
class PricingOverride:
    provider: str
    model: str
    discount: Optional[Decimal] = None
    input_per_million: Optional[Decimal] = None
    output_per_million: Optional[Decimal] = None
    cache_read_per_million: Optional[Decimal] = None
    cache_write_per_million: Optional[Decimal] = None
    request_cost: Optional[Decimal] = None
    currency: str = "USD"
    source_url: Optional[str] = None
    pricing_version: Optional[str] = None


@dataclass(frozen=True)
class PricingLocalConfig:
    display_currency: str
    usd_to_local: Decimal
    overrides: dict[tuple[str, str], PricingOverride]

    def override_for(self, provider: str, model: str) -> Optional[PricingOverride]:
        key = (provider.strip().lower(), model.strip().lower())
        return self.overrides.get(key)


def pricing_local_config_path() -> Path:
    override = os.environ.get(_ENV_PATH, "").strip()
    if override:
        return Path(override)
    return get_hermes_home() / _DEFAULT_NAME


def reset_pricing_local_cache() -> None:
    global _cached, _WARNED_MALFORMED
    _cached = _UNSET
    _WARNED_MALFORMED = False


def _parse_decimal(value: Any, *, field: str) -> Optional[Decimal]:
    if value is None:
        return None
    try:
        d = Decimal(str(value))
    except (InvalidOperation, ValueError, TypeError):
        raise ValueError(f"invalid decimal for {field}") from None
    if not d.is_finite():
        raise ValueError(f"non-finite decimal for {field}")
    return d


def _parse_override(raw: Any) -> PricingOverride:
    if not isinstance(raw, dict):
        raise ValueError("override entry must be an object")
    provider = str(raw.get("provider") or "").strip().lower()
    model = str(raw.get("model") or "").strip().lower()
    if not provider or not model:
        raise ValueError("override needs provider and model")
    discount = _parse_decimal(raw.get("discount"), field="discount") if raw.get("discount") is not None else None
    has_abs = any(raw.get(k) is not None for k in (
        "input_per_million", "output_per_million", "cache_read_per_million",
        "cache_write_per_million", "request_cost",
    ))
    if discount is not None and has_abs:
        raise ValueError("override cannot combine discount with absolute rates")
    if discount is None and not has_abs:
        raise ValueError("override needs discount or absolute rates")
    if discount is not None and discount <= 0:
        raise ValueError("discount must be positive")
    return PricingOverride(
        provider=provider,
        model=model,
        discount=discount,
        input_per_million=_parse_decimal(raw.get("input_per_million"), field="input_per_million")
        if raw.get("input_per_million") is not None else None,
        output_per_million=_parse_decimal(raw.get("output_per_million"), field="output_per_million")
        if raw.get("output_per_million") is not None else None,
        cache_read_per_million=_parse_decimal(raw.get("cache_read_per_million"), field="cache_read_per_million")
        if raw.get("cache_read_per_million") is not None else None,
        cache_write_per_million=_parse_decimal(raw.get("cache_write_per_million"), field="cache_write_per_million")
        if raw.get("cache_write_per_million") is not None else None,
        request_cost=_parse_decimal(raw.get("request_cost"), field="request_cost")
        if raw.get("request_cost") is not None else None,
        currency=str(raw.get("currency") or "USD").strip().upper() or "USD",
        source_url=(str(raw["source_url"]).strip() or None) if raw.get("source_url") else None,
        pricing_version=(str(raw["pricing_version"]).strip() or None) if raw.get("pricing_version") else None,
    )


def _load_file(path: Path) -> Optional[PricingLocalConfig]:
    global _WARNED_MALFORMED
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    except Exception as exc:
        if not _WARNED_MALFORMED:
            logger.warning("Ignoring malformed pricing local config at %s: %s", path, exc)
            _WARNED_MALFORMED = True
        return None
    if not isinstance(payload, dict):
        if not _WARNED_MALFORMED:
            logger.warning("Ignoring malformed pricing local config at %s: root must be an object", path)
            _WARNED_MALFORMED = True
        return None
    try:
        display_currency = str(payload.get("display_currency") or "USD").strip().upper() or "USD"
        usd_to_local = _parse_decimal(payload.get("usd_to_local", "1"), field="usd_to_local") or Decimal(1)
        if usd_to_local <= 0:
            raise ValueError("usd_to_local must be positive")
        overrides_raw = payload.get("overrides") or []
        if not isinstance(overrides_raw, list):
            raise ValueError("overrides must be a list")
        table: dict[tuple[str, str], PricingOverride] = {}
        for item in overrides_raw:
            entry = _parse_override(item)
            table[(entry.provider, entry.model)] = entry
        return PricingLocalConfig(display_currency=display_currency, usd_to_local=usd_to_local, overrides=table)
    except Exception as exc:
        if not _WARNED_MALFORMED:
            logger.warning("Ignoring malformed pricing local config at %s: %s", path, exc)
            _WARNED_MALFORMED = True
        return None


def load_pricing_local_config() -> Optional[PricingLocalConfig]:
    """Loaded config, or ``None`` when the file is missing or unusable."""
    global _cached
    if _cached is not _UNSET:
        return _cached  # type: ignore[return-value]
    _cached = _load_file(pricing_local_config_path())
    return _cached  # type: ignore[return-value]


def display_currency_settings() -> tuple[str, Optional[Decimal]]:
    """``(currency_code, usd_to_local)``; USD with no FX when unset."""
    cfg = load_pricing_local_config()
    if cfg is None or cfg.display_currency == "USD":
        return "USD", None
    return cfg.display_currency, cfg.usd_to_local


def _rate_field_names() -> tuple[str, ...]:
    from agent.usage_pricing import PricingEntry

    return tuple(
        f.name for f in fields(PricingEntry)
        if "cost_per_million" in f.name or f.name == "request_cost"
    )


def _local_to_usd(value: Decimal, currency: str, fx: Decimal) -> Decimal:
    if currency == "USD":
        return value
    return value / fx


def _apply_discount(base, discount: Decimal, *, pricing_version: Optional[str] = None):
    updates = {
        name: (getattr(base, name) * discount if getattr(base, name) is not None else None)
        for name in _rate_field_names()
    }
    return replace(
        base, **updates, source="custom_contract",
        pricing_version=pricing_version or base.pricing_version or "local-discount",
    )


def _absolute_entry(override: PricingOverride, fx: Decimal):
    from agent.usage_pricing import PricingEntry

    cur = override.currency

    def usd_rate(local: Optional[Decimal]) -> Optional[Decimal]:
        return None if local is None else _local_to_usd(local, cur, fx)

    return PricingEntry(
        input_cost_per_million=usd_rate(override.input_per_million),
        output_cost_per_million=usd_rate(override.output_per_million),
        cache_read_cost_per_million=usd_rate(override.cache_read_per_million),
        cache_write_cost_per_million=usd_rate(override.cache_write_per_million),
        request_cost=usd_rate(override.request_cost),
        source="user_override",
        source_url=override.source_url,
        pricing_version=override.pricing_version,
    )


def apply_local_override(base, override: PricingOverride, fx: Decimal):
    if override.discount is not None:
        if base is None:
            return None
        return _apply_discount(base, override.discount, pricing_version=override.pricing_version)
    return _absolute_entry(override, fx)


def resolve_local_override(provider: str, model: str) -> tuple[Optional[PricingLocalConfig], Optional[PricingOverride]]:
    cfg = load_pricing_local_config()
    if cfg is None:
        return None, None
    return cfg, cfg.override_for(provider, model)