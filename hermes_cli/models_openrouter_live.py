"""OpenRouter live ``/v1/models`` row predicates.

Split out of ``hermes_cli.models``: which live catalog rows may enter the OpenRouter picker.
"""

from __future__ import annotations

from typing import Any


def _openrouter_model_supports_tools(item: Any) -> bool:
    """True when ``supported_parameters`` advertises ``tools`` (hermes-agent is tool-calling-first).
    Permissive when the field is absent/malformed: some OpenRouter-compatible gateways (Nous Portal,
    private mirrors) don't populate it, and the picker must not silently empty for them.

    Ported from Kilo-Org/kilocode#9068.
    """
    params = item.get("supported_parameters") if isinstance(item, dict) else None
    return "tools" in params if isinstance(params, list) else True


def _openrouter_live_free_tools(item: Any) -> bool:
    """Strict admission for a live-only row: a model the curated list does not name.

    Both price fields must be present and parse to zero, and ``supported_parameters`` must be a
    list naming ``tools``. The curated-row helpers default missing fields to free/permissive because
    somebody chose those ids; a row nobody curated gets no such benefit of the doubt.
    """
    pricing = item.get("pricing") if isinstance(item, dict) else None
    if not isinstance(pricing, dict) or not all(k in pricing for k in ("prompt", "completion")):
        return False
    try:
        if any(float(pricing[k]) != 0 for k in ("prompt", "completion")):
            return False
    except (TypeError, ValueError):
        return False
    params = item.get("supported_parameters")
    return isinstance(params, list) and "tools" in params
