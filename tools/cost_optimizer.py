#!/usr/bin/env python3
"""
Cost Optimizer Tool - Analyze and optimize API costs

Provides cost analysis, provider cost comparison, and optimization recommendations.
Uses agent/usage_pricing.py for route-aware, versioned pricing instead of a static table.
"""

import json
from typing import Any, Dict, List, Optional, Tuple


class _PricingUnavailable(RuntimeError):
    """agent.usage_pricing could not be imported; only then is the fallback table used."""


def _pricing_entry_to_rates(entry: Any, provider: Optional[str] = None) -> Optional[dict[str, Any]]:
    """Convert a usage_pricing.PricingEntry to the tool's rate dict, or None without input/output rates."""
    result: dict[str, Any] = {}
    if entry.input_cost_per_million is not None:
        result["input"] = float(entry.input_cost_per_million)
    if entry.output_cost_per_million is not None:
        result["output"] = float(entry.output_cost_per_million)
    if entry.cache_read_cost_per_million is not None:
        result["cache_read"] = float(entry.cache_read_cost_per_million)
    if entry.cache_write_cost_per_million is not None:
        result["cache_write"] = float(entry.cache_write_cost_per_million)
    if "input" not in result or "output" not in result:
        return None
    if provider:
        result["provider"] = provider
    source = getattr(entry, "source", None)
    if source:
        result["pricing_source"] = source
    version = getattr(entry, "pricing_version", None)
    if version:
        result["pricing_version"] = version
    return result


# Fallback catalog used ONLY when agent.usage_pricing cannot be imported (e.g. a stripped
# test harness). Normal lookups never fall back to it: an unpriceable model stays unknown.
_FALLBACK_RATES: dict[str, dict[str, Any]] = {
    "claude-sonnet-4-6": {"input": 3.0, "output": 15.0, "provider": "anthropic"},
    "claude-haiku-4-5": {"input": 1.0, "output": 5.0, "provider": "anthropic"},
    "gpt-4o": {"input": 2.5, "output": 10.0, "provider": "openai"},
    "gpt-4o-mini": {"input": 0.15, "output": 0.60, "provider": "openai"},
    "deepseek-v3": {"input": 0.27, "output": 1.10, "provider": "deepseek"},
    "gemini-2.5-flash": {"input": 0.075, "output": 0.30, "provider": "google"},
    "gemini-2.5-pro": {"input": 0.50, "output": 1.50, "provider": "google"},
}

# Provider priority when a bare model id appears in more than one catalog provider.
_PROVIDER_PRIORITY = (
    "anthropic", "openai", "google", "deepseek", "fireworks", "minimax", "minimax-cn", "bedrock", "openrouter",
)


def _official_catalog() -> list[dict[str, Any]]:
    """Every route-priced model from agent.usage_pricing's official snapshot.

    Raises _PricingUnavailable when usage_pricing cannot be imported, so callers can decide
    to use the tiny fallback; a normal import with no entry for a model is NOT an import error.
    """
    try:
        from agent.usage_pricing import _OFFICIAL_DOCS_PRICING
    except ImportError as exc:
        raise _PricingUnavailable(str(exc)) from exc
    rows: list[dict[str, Any]] = []
    for (prov, model), entry in sorted(_OFFICIAL_DOCS_PRICING.items()):
        rates = _pricing_entry_to_rates(entry, provider=prov)
        if rates is None:
            continue
        rows.append({"model": model, "provider": prov, **rates})
    return rows


def known_models() -> list[dict[str, Any]]:
    """Priced model rows from the existing usage_pricing catalog (fallback only on import failure)."""
    try:
        return _official_catalog()
    except _PricingUnavailable:
        return [
            {"model": name, **rates}
            for name, rates in sorted(_FALLBACK_RATES.items())
        ]


def _supported_providers() -> list[str]:
    """Providers present in the catalog, in priority order."""
    seen = {row["provider"] for row in known_models() if row.get("provider")}
    ordered = [p for p in _PROVIDER_PRIORITY if p in seen]
    return ordered + sorted(seen - set(ordered))


def _split_provider_prefix(model: str) -> tuple[Optional[str], str]:
    """'anthropic/claude-opus-4-6' -> ('anthropic', 'claude-opus-4-6'); bare ids unchanged."""
    if "/" in model:
        prefix, rest = model.split("/", 1)
        if prefix.strip().lower() in set(_PROVIDER_PRIORITY):
            return prefix.strip().lower(), rest
    return None, model


def _infer_provider(model: str) -> Optional[str]:
    """Infer a catalog provider for a bare model id (e.g. claude-opus-4-6 -> anthropic)."""
    lowered = model.strip().lower()
    providers = sorted(
        {row["provider"] for row in known_models() if row["model"].lower() == lowered and row.get("provider")},
        key=lambda p: _PROVIDER_PRIORITY.index(p) if p in _PROVIDER_PRIORITY else len(_PROVIDER_PRIORITY),
    )
    return providers[0] if providers else None


def _resolve_route(model: str, provider: Optional[str] = None) -> tuple[str, Optional[str]]:
    """Resolve the (model, provider) pair used for pricing lookup.

    An explicit *provider* is treated as the routed provider: keep the caller's model ID intact
    (e.g. provider="openrouter" + "anthropic/claude-sonnet-4.6" must look up the full metadata
    key). Without an explicit provider, infer it from a vendor prefix, the billing route, or the
    official catalog.
    """
    raw = model.strip()
    if provider and provider.strip():
        return raw, provider.strip().lower()
    prefix_provider, query_model = _split_provider_prefix(raw)
    if prefix_provider:
        return query_model, prefix_provider
    try:
        from agent.usage_pricing import resolve_billing_route
    except ImportError as exc:
        raise _PricingUnavailable(str(exc)) from exc
    route = resolve_billing_route(query_model)
    if route.provider and route.provider not in {"unknown", ""}:
        return route.model, route.provider
    return query_model, _infer_provider(query_model)


def _get_pricing(model: str, provider: Optional[str] = None) -> Optional[dict[str, Any]]:
    """Look up pricing via the existing usage_pricing module.

    Raises _PricingUnavailable only when agent.usage_pricing cannot be imported. Returns None
    when the pricing catalog genuinely has no entry for this route/model (never a fallback).
    When *provider* is omitted it is inferred from a 'provider/model' prefix, usage_pricing's
    billing route, or the official catalog (so claude-opus-4-6 resolves to anthropic).
    """
    try:
        from agent.usage_pricing import get_pricing_entry
    except ImportError as exc:
        raise _PricingUnavailable(str(exc)) from exc

    query_model, query_provider = _resolve_route(model, provider=provider)
    entry = get_pricing_entry(query_model, provider=query_provider)
    if entry is None and provider and provider.strip() and "/" in model.strip():
        # Direct provider given with a matching vendor prefix (anthropic/anthropic-...):
        # preserve the full ID first, then fall back to the bare ID for direct snapshots.
        prefix_provider, bare_model = _split_provider_prefix(model.strip())
        if prefix_provider == provider.strip().lower() and bare_model:
            entry = get_pricing_entry(bare_model, provider=query_provider)
    if entry is None:
        return None
    return _pricing_entry_to_rates(entry, provider=query_provider)


def _resolve_rates(model: str, provider: Optional[str] = None) -> Optional[dict[str, Any]]:
    """Resolve pricing for a model via usage_pricing; fallback ONLY when it is not importable."""
    try:
        pricing = _get_pricing(model, provider=provider)
    except _PricingUnavailable:
        return _fallback_rates(model)
    if pricing and "input" in pricing and "output" in pricing:
        resolved_provider = pricing.get("provider") or (provider.strip().lower() if provider else _infer_provider(model))
        if resolved_provider:
            pricing["provider"] = resolved_provider
        return pricing
    return None


def _fallback_rates(model: str) -> Optional[dict[str, Any]]:
    fb = _FALLBACK_RATES.get(model)
    return dict(fb) if fb else None


def _validate_tokens(value: Any, name: str) -> int:
    """Validate a token count is a non-negative integer."""
    try:
        v = int(value)
    except (TypeError, ValueError):
        return 0
    if v < 0:
        return 0
    return v


def _cost_for(rates: dict[str, Any], input_tokens: int, output_tokens: int) -> tuple[float, float, float]:
    input_cost = (input_tokens / 1_000_000) * rates["input"]
    output_cost = (output_tokens / 1_000_000) * rates["output"]
    return input_cost, output_cost, input_cost + output_cost


def _estimated_costs(
    model: str,
    provider: Optional[str],
    input_tokens: int,
    output_tokens: int,
    fallback_rates: Optional[dict[str, Any]] = None,
) -> Optional[tuple[float, float, float]]:
    """Canonical usage_pricing estimate (whole-request context tiers included).

    Falls back to the base-rate helper ONLY when agent.usage_pricing cannot be imported, matching
    the catalog fallback policy. Returns None when the route has no usable price.
    """
    try:
        from agent.usage_pricing import CanonicalUsage, estimate_usage_cost
    except ImportError as exc:
        if fallback_rates is None:
            raise _PricingUnavailable(str(exc)) from exc
        return _cost_for(fallback_rates, input_tokens, output_tokens)
    usage = CanonicalUsage(input_tokens=input_tokens, output_tokens=output_tokens)
    try:
        result = estimate_usage_cost(model, usage, provider=provider)
    except ImportError as exc:
        if fallback_rates is None:
            raise _PricingUnavailable(str(exc)) from exc
        return _cost_for(fallback_rates, input_tokens, output_tokens)
    if result.amount_usd is None:
        return None
    breakdown = dict(result.breakdown)
    input_cost = float(breakdown.get("input", 0))
    output_cost = float(breakdown.get("output", 0))
    return input_cost, output_cost, float(result.amount_usd)


def cost_optimizer(
    model: Optional[str] = None,
    input_tokens: int = 1000,
    output_tokens: int = 500,
    provider: Optional[str] = None,
    task_id: Optional[str] = None,
) -> str:
    """
    Analyze API costs and provide optimization recommendations.

    Args:
        model: Specific model to analyze (omit for all models comparison)
        input_tokens: Estimated input tokens (default 1000, must be >= 0)
        output_tokens: Estimated output tokens (default 500, must be >= 0)
        provider: Compare costs across specific provider (inferred for model lookups if omitted)

    Returns:
        JSON string with cost analysis and optimization recommendations
    """
    input_tokens = _validate_tokens(input_tokens, "input_tokens")
    output_tokens = _validate_tokens(output_tokens, "output_tokens")

    result: dict[str, Any] = {"success": True}
    catalog = known_models()

    if model:
        rates = _resolve_rates(model, provider=provider)
        if rates is None:
            return json.dumps({
                "success": False,
                "error": (
                    f"Unknown model: {model}"
                    f"{' for provider ' + provider if provider else ''}. "
                    "Try a full model ID like 'claude-sonnet-4-6', 'claude-opus-4-6', or 'gpt-4o' "
                    "(optionally as 'provider/model'), or pass provider explicitly."
                ),
            })
        try:
            query_model, query_provider = _resolve_route(model, provider=provider)
        except _PricingUnavailable:
            query_model, query_provider = _split_provider_prefix(model.strip())[1], rates.get("provider")
        costs = _estimated_costs(
            query_model, query_provider, input_tokens, output_tokens, fallback_rates=rates
        )
        if costs is None:
            return json.dumps({
                "success": False,
                "error": f"Could not price model: {model}{' for provider ' + provider if provider else ''}.",
            })
        input_cost, output_cost, total_cost = costs

        result["analysis"] = {
            "model": model,
            "provider": rates.get("provider"),
            "pricing_source": rates.get("pricing_source", "fallback"),
            "pricing_version": rates.get("pricing_version"),
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "costs": {
                "input_cost": round(input_cost, 6),
                "output_cost": round(output_cost, 6),
                "total_cost": round(total_cost, 6),
                "cost_per_1k_input": round(rates["input"] / 1000, 6),
                "cost_per_1k_output": round(rates["output"] / 1000, 6),
            },
        }

        alt_models = []
        seen_alt: set = set()
        for row in catalog:
            alt_name, alt_provider = row["model"], row.get("provider")
            anchor = (alt_name, alt_provider)
            if anchor in seen_alt:
                continue
            seen_alt.add(anchor)
            if alt_name == query_model and (not provider or alt_provider == query_provider):
                continue
            if provider and alt_provider != query_provider:
                continue
            alt_rates = _pricing_entry_to_rates_from_row(row)
            if alt_rates is None:
                continue
            alt_costs = _estimated_costs(
                alt_name, alt_provider, input_tokens, output_tokens, fallback_rates=alt_rates
            )
            if alt_costs is None:
                continue
            alt_total = alt_costs[2]
            savings = total_cost - alt_total
            if savings > 0.001:
                alt_models.append({
                    "model": alt_name,
                    "provider": alt_provider,
                    "total_cost": round(alt_total, 6),
                    "savings": round(savings, 6),
                    "savings_pct": round((savings / total_cost) * 100, 1) if total_cost > 0 else 0,
                })

        alt_models.sort(key=lambda x: x["total_cost"])
        if alt_models:
            result["alternatives"] = alt_models[:5]
            cheapest = alt_models[0]
            result["recommendation"] = (
                f"Switch to {cheapest['model']} ({cheapest['provider']}) to save ${cheapest['savings']:.4f} "
                f"({cheapest['savings_pct']}%) on this request."
            )

    else:
        comparisons = []
        provider_filter = provider.strip().lower() if provider else None
        if provider_filter and provider_filter not in _supported_providers():
            return json.dumps({
                "success": False,
                "error": (
                    f"Unknown provider: {provider}. Supported providers: "
                    + ", ".join(_supported_providers())
                ),
            })
        seen: set = set()
        for row in catalog:
            m_name, m_rates = row["model"], row
            m_provider = row.get("provider", "unknown")
            if provider_filter and m_provider != provider_filter:
                continue
            anchor = (m_name, m_provider)
            if anchor in seen:
                continue
            seen.add(anchor)
            costs = _estimated_costs(
                m_name, m_provider, input_tokens, output_tokens, fallback_rates=m_rates
            )
            if costs is None:
                continue
            input_cost, output_cost, total = costs
            comparisons.append({
                "model": m_name,
                "provider": m_provider,
                "total_cost": round(total, 6),
                "input_cost": round(input_cost, 6),
                "output_cost": round(output_cost, 6),
            })

        comparisons.sort(key=lambda x: x["total_cost"])
        result["comparison"] = comparisons

        if comparisons:
            cheapest = comparisons[0]
            most_expensive = comparisons[-1]
            ratio = most_expensive["total_cost"] / cheapest["total_cost"] if cheapest["total_cost"] > 0 else 1

            result["summary"] = {
                "models_compared": len(comparisons),
                "cheapest": {"model": cheapest["model"], "provider": cheapest["provider"], "cost": cheapest["total_cost"]},
                "most_expensive": {"model": most_expensive["model"], "provider": most_expensive["provider"], "cost": most_expensive["total_cost"]},
                "cost_ratio": round(ratio, 1),
            }

    return json.dumps(result, ensure_ascii=False)


def _pricing_entry_to_rates_from_row(row: dict[str, Any]) -> Optional[dict[str, Any]]:
    """Rate dict from a catalog row; None when input/output rates are missing."""
    if "input" not in row or "output" not in row:
        return None
    return row


def check_cost_optimizer_requirements() -> bool:
    return True


COST_OPTIMIZER_SCHEMA = {
    "name": "cost_optimizer",
    "description": (
        "Analyze API costs and provide optimization recommendations.\n\n"
        "Compare costs across models, identify savings opportunities,\n"
        "and get recommendations for cost-effective alternatives.\n\n"
        "Uses route-aware pricing from agent/usage_pricing.py (official provider pricing catalog);\n"
        "provider is inferred for bare model ids when omitted.\n\n"
        "Parameters:\n"
        "- model: Specific model to analyze (omit for all models comparison)\n"
        "- input_tokens: Estimated input tokens (default 1000, must be >= 0)\n"
        "- output_tokens: Estimated output tokens (default 500, must be >= 0)\n"
        "- provider: Filter by provider (or pin the route for a model)"
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "model": {
                "type": "string",
                "description": "Specific model to analyze (omit for all models)",
            },
            "input_tokens": {
                "type": "integer",
                "description": "Estimated input tokens (must be >= 0)",
                "default": 1000,
            },
            "output_tokens": {
                "type": "integer",
                "description": "Estimated output tokens (must be >= 0)",
                "default": 500,
            },
            "provider": {
                "type": "string",
                "description": "Filter by provider (or pin the route for a model lookup)",
            },
            "task_id": {
                "type": "string",
                "description": "Optional task ID for tracking",
            },
        },
    },
}


from tools.registry import registry

registry.register(
    name="cost_optimizer",
    toolset="cost",
    schema=COST_OPTIMIZER_SCHEMA,
    handler=lambda args, **kw: cost_optimizer(
        model=args.get("model"),
        input_tokens=args.get("input_tokens", 1000),
        output_tokens=args.get("output_tokens", 500),
        provider=args.get("provider"),
        task_id=kw.get("task_id"),
    ),
    check_fn=check_cost_optimizer_requirements,
    emoji="📊",
)
