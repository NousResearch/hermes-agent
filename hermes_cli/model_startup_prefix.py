"""Explicit-provider ``provider/model`` decoding for startup routing (#175788).

Kept out of ``hermes_cli/model_switch.py`` (already at its line cap) so the
startup route can decode a configured prefix even when a provider was given
explicitly, without growing that module.
"""

from __future__ import annotations

from typing import Any, Optional

from hermes_cli.providers import normalize_provider


def _clean(value: Any) -> str:
    return str(value or "").strip()


def explicit_prefix_route(
    raw: str,
    explicit_provider: str,
    user_providers: Optional[dict] = None,
    custom_providers: Optional[list] = None,
) -> Optional[tuple[str, str]]:
    """Decode ``<prefix>/<model>`` when *prefix* names a configured provider
    whose canonical id matches *explicit_provider* (or its alias bucket).

    Returns ``(model, explicit_provider)`` or ``None`` when the prefix is
    unconfigured, mismatched, or there is no ``<prefix>/<model>`` shape —
    callers then keep the raw string for the downstream pipeline, so an
    aggregator-style ``vendor/model`` slug on an explicit provider is never
    consumed by accident.
    """
    if "/" not in raw:
        return None
    prefix, model = (part.strip() for part in raw.split("/", 1))
    if not prefix or not model:
        return None
    prefix_canonical = normalize_provider(prefix)
    if prefix_canonical != normalize_provider(explicit_provider) and (
        prefix.lower() != explicit_provider.strip().lower()
    ):
        return None
    configured = {
        str(name).strip().lower() for name in (user_providers or {}) if str(name).strip()
    }
    configured.update(
        str(entry.get("name") or "").strip().lower()
        for entry in (custom_providers or [])
        if isinstance(entry, dict) and _clean(entry.get("name"))
    )
    if prefix.lower() in configured or prefix_canonical.lower() in configured:
        return model, explicit_provider
    return None
