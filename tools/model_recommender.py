#!/usr/bin/env python3
"""
Model Recommender Tool - Suggest optimal model per task based on cost and complexity

Analyzes task type and complexity, recommends cost-effective models, and supports
auto-downgrade for simple tasks.

Candidate models and prices come from the existing agent/usage_pricing.py catalog
(via tools.cost_optimizer.known_models()), not a private static model table.
"""

import json
from typing import Any, Dict, List, Optional, Tuple

from tools.cost_optimizer import _supported_providers, known_models


def _classify_task(prompt: str) -> tuple[str, float]:
    prompt_lower = prompt.lower()
    debug_kw = ["bug", "error", "fail", "crash", "fix", "issue", "wrong", "broken"]
    code_kw = ["write", "create", "implement", "add", "function", "class", "method"]
    review_kw = ["review", "check", "audit", "analyze", "quality"]
    test_kw = ["test", "unit test", "pytest", "coverage", "assert"]
    config_kw = ["config", "setting", "yaml", "json", "toml", "env"]
    search_kw = ["find", "search", "lookup", "query", "where"]
    doc_kw = ["document", "readme", "docs", "explain", "comment"]

    scores = {
        "debug": sum(1 for k in debug_kw if k in prompt_lower) * 3,
        "code-gen": sum(1 for k in code_kw if k in prompt_lower) * 2,
        "code-review": sum(1 for k in review_kw if k in prompt_lower) * 2,
        "test-write": sum(1 for k in test_kw if k in prompt_lower) * 2,
        "config": sum(1 for k in config_kw if k in prompt_lower),
        "search": sum(1 for k in search_kw if k in prompt_lower),
        "documentation": sum(1 for k in doc_kw if k in prompt_lower),
        "explain": 2 if len(prompt_lower.split()) > 50 else 0,
    }

    if not any(scores.values()):
        return "explain", 0.2

    best = max(scores, key=scores.get)
    complexity = min(1.0, (len(prompt_lower.split()) / 200) + (scores[best] / 10))
    return best, round(complexity, 2)


def _quality_proxy(avg_cost: float) -> float:
    """Capability proxy derived from catalog price: pricier models are generally stronger."""
    return 0.4 + 0.6 * (avg_cost / (avg_cost + 5.0)) if avg_cost >= 0 else 0.4


def _speed_proxy(avg_cost: float) -> float:
    """Latency proxy derived from catalog price: cheaper models are generally faster."""
    return 1.0 / (1.0 + avg_cost / 2.0) if avg_cost >= 0 else 0.5


# Task-type emphasis: (cost, quality, speed) weights before complexity/speed preferences.
_TASK_WEIGHTS: dict[str, tuple[float, float, float]] = {
    "debug": (0.25, 0.55, 0.20),
    "code-gen": (0.30, 0.45, 0.25),
    "code-review": (0.30, 0.50, 0.20),
    "test-write": (0.35, 0.40, 0.25),
    "config": (0.45, 0.30, 0.25),
    "search": (0.35, 0.25, 0.40),
    "documentation": (0.45, 0.30, 0.25),
    "explain": (0.40, 0.30, 0.30),
}
_SUPPORTED_TASK_TYPES = tuple(_TASK_WEIGHTS)


def _ranking_weights(task_type: str, complexity: float, prefer_speed: bool) -> tuple[float, float, float]:
    """Normalized (cost, quality, speed) weights for the task type, complexity and speed preference."""
    cost_w, quality_w, speed_w = _TASK_WEIGHTS.get(task_type, (0.4, 0.3, 0.3))
    cost_w *= max(0.0, 1.2 - complexity)
    quality_w *= 0.5 + complexity
    if prefer_speed:
        shift = 0.5 * (cost_w + quality_w)
        cost_w *= 0.5
        quality_w *= 0.5
        speed_w += shift
    total = cost_w + quality_w + speed_w
    if total <= 0:
        return 1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0
    return cost_w / total, quality_w / total, speed_w / total


def _find_current_model(catalog: list[dict[str, Any]], current_model: str) -> Optional[dict[str, Any]]:
    """Find the explicit current model row, accepting ``provider/model`` and bare IDs."""
    wanted = current_model.strip().lower()
    if not wanted:
        return None
    prefix = wanted.split("/", 1)[0] if "/" in wanted else None
    bare = wanted.split("/", 1)[1] if "/" in wanted else wanted
    candidates = [row for row in catalog if row.get("model", "").lower() in {wanted, bare}]
    if prefix:
        for row in candidates:
            if row.get("provider", "").lower() == prefix:
                return row
    return candidates[0] if candidates else None


def _schema_providers() -> list[str]:
    """Providers advertised in the schema enum, derived from the pricing catalog."""
    try:
        return _supported_providers()
    except Exception:
        return ["anthropic", "openai", "google", "deepseek"]


def model_recommend(
    prompt: str,
    preferred_provider: Optional[str] = None,
    max_cost_per_mtok: Optional[float] = None,
    prefer_speed: bool = False,
    current_model: Optional[str] = None,
    task_id: Optional[str] = None,
) -> str:
    task_type, complexity = _classify_task(prompt)

    catalog = known_models()
    providers = _supported_providers()
    provider_filter = preferred_provider.strip().lower() if preferred_provider else None
    if provider_filter and provider_filter not in providers:
        return json.dumps({
            "success": False,
            "error": (
                f"Unsupported preferred_provider '{preferred_provider}'. "
                f"Supported providers: {', '.join(providers)}"
            ),
        }, ensure_ascii=False)

    candidates = [
        row for row in catalog
        if row.get("provider") and "input" in row and "output" in row
        and (not provider_filter or row["provider"] == provider_filter)
    ]

    scored: list[dict[str, Any]] = []
    seen: set = set()
    cost_w, quality_w, speed_w = _ranking_weights(task_type, complexity, prefer_speed)
    for row in candidates:
        model, provider = row["model"], row["provider"]
        if (model, provider) in seen:
            continue
        seen.add((model, provider))
        avg_cost = (row["input"] + row["output"]) / 2
        speed_score = _speed_proxy(avg_cost)
        quality_score = _quality_proxy(avg_cost)
        cost_score = 1.0 / (1.0 + avg_cost)
        score = cost_score * cost_w + quality_score * quality_w + speed_score * speed_w

        if max_cost_per_mtok is not None and avg_cost > max_cost_per_mtok:
            continue

        scored.append({
            "model": model,
            "provider": provider,
            "avg_cost_per_mtok": avg_cost,
            "speed_score": round(speed_score, 3),
            "quality_score": round(quality_score, 3),
            "score": round(score, 3),
        })

    scored.sort(key=lambda x: x["score"], reverse=True)

    result: dict[str, Any] = {
        "success": True,
        "task_type": task_type,
        "complexity": complexity,
        "pricing_source": catalog[0].get("pricing_source", "fallback") if catalog else "none",
        "recommendations": scored[:5],
    }
    if provider_filter:
        result["provider"] = provider_filter
    if not scored:
        result["note"] = "No catalog models matched the provider/cost filter."
    elif provider_filter and len(catalog) and not any(row["provider"] == provider_filter for row in catalog):
        result["note"] = f"No {provider_filter} models for this task type."

    current_row = _find_current_model(catalog, current_model) if current_model else None
    if current_model:
        result["current_model"] = current_row["model"] if current_row is not None else current_model
    if complexity < 0.4 and scored and current_row is not None:
        current_avg = (current_row["input"] + current_row["output"]) / 2
        target = scored[0]
        diff = current_avg - target["avg_cost_per_mtok"]
        if diff > 0:
            result["auto_downgrade"] = {
                "from": current_row["model"],
                "to": target["model"],
                "savings_per_mtok": round(diff, 2),
                "reason": f"Task complexity is low ({complexity}). Cheaper model sufficient.",
            }

    if complexity < 0.4:
        result["tip"] = "Lower-cost catalog models are usually sufficient for simple tasks."

    return json.dumps(result, ensure_ascii=False)


def check_model_recommend_requirements() -> bool:
    return True


MODEL_RECOMMEND_SCHEMA = {
    "name": "model_recommend",
    "description": (
        "Recommend the most cost-effective model for a given task.\n\n"
        f"Analyzes task type ({', '.join(_SUPPORTED_TASK_TYPES)}) and complexity to suggest the optimal\n"
        "model balancing cost, speed, and quality.\n"
        "Supports auto-downgrade suggestions for simple tasks when current_model is provided.\n\n"
        "Candidates and pricing come from the agent's usage_pricing catalog; quality and speed\n"
        "are price-derived heuristics, so treat them as estimates and check provider docs.\n\n"
        "Parameters:\n"
        "- prompt: Task prompt to analyze\n"
        "- preferred_provider: Restrict to a provider from the pricing catalog\n"
        "- max_cost_per_mtok: Maximum acceptable cost per million tokens\n"
        "- prefer_speed: Prefer faster models over stronger ones (shifts ranking weights across all task types)\n"
        "- current_model: Model currently in use; enables a concrete auto-downgrade comparison for simple tasks"
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "prompt": {"type": "string", "description": "Task prompt to analyze"},
            "preferred_provider": {
                "type": "string", "description": "Preferred provider (from the pricing catalog)",
                "enum": _schema_providers(),
            },
            "max_cost_per_mtok": {"type": "number", "description": "Max cost per million tokens"},
            "prefer_speed": {"type": "boolean", "description": "Prefer faster models", "default": False},
            "current_model": {
                "type": "string",
                "description": "Currently used model; compare against the recommendation for simple tasks",
            },
            "task_id": {"type": "string", "description": "Optional task ID"},
        },
        "required": ["prompt"],
    },
}


from tools.registry import registry

registry.register(
    name="model_recommend",
    toolset="cost",
    schema=MODEL_RECOMMEND_SCHEMA,
    handler=lambda args, **kw: model_recommend(
        prompt=args.get("prompt", ""),
        preferred_provider=args.get("preferred_provider"),
        max_cost_per_mtok=args.get("max_cost_per_mtok"),
        prefer_speed=args.get("prefer_speed", False),
        current_model=args.get("current_model"),
        task_id=kw.get("task_id"),
    ),
    check_fn=check_model_recommend_requirements,
    emoji="💰",
)
