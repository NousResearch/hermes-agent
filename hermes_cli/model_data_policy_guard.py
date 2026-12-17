"""Data-policy confirmation helpers for model selection surfaces.

Some inference tiers are cheap *because* the vendor trains on your prompts. A static rule table (not
a ProviderProfile hook) because the guard runs inside core selection code (``auth.py`` /
``web_server.py``), which never calls into the active provider profile.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Optional
from urllib.parse import urlparse


@dataclass(frozen=True)
class DataTrainingWarning:
    """Confirmation payload for models whose tier trains on user data."""

    model: str
    provider: str
    message: str


# Rule predicates are deliberately conservative: match an explicit, vendor-documented id rather
# than guessing from price (a corroborating signal that can change).

def _is_meta_contributor(model_lower: str, provider_lower: str) -> bool:
    # Meta "contributor" tier, matched on the id alone (no provider check) so it fires whether
    # selected via the meta-ai plugin, a gateway, or a custom endpoint serving the same id.
    return model_lower.endswith("-contributor") or "contributor" in model_lower.split("-")


_META_CONTRIBUTOR_MESSAGE = (
    "!!! CONTRIBUTOR TIER — TRAINS ON YOUR DATA !!!\n"
    "\n"
    "This is Meta's contributor tier. Selecting it permits Meta to use your\n"
    "prompts and completions to train future Meta models.\n"
    "\n"
    "See current pricing and rate limits for the Meta Model API here:\n"
    "  https://dev.meta.ai/docs/pricing-rate-limits/\n"
    "\n"
    "It lowers the barrier to entry for prototyping, testing integrations, and\n"
    "scaling experiments where training on your data is acceptable. Do NOT use it\n"
    "for confidential, proprietary, personal, or otherwise sensitive data. For the\n"
    "same model with no training on your data, select the standard variant\n"
    "(without the -contributor suffix).\n"
    "\n"
    "Confirm only if training on your prompts and completions is acceptable."
)


# (predicate, message) pairs, evaluated in order; first match wins.
_RULES: tuple[tuple[Callable[[str, str], bool], str], ...] = (
    (_is_meta_contributor, _META_CONTRIBUTOR_MESSAGE),
)


def data_training_warning(
    model_name: str,
    *,
    provider: Optional[str] = None,
    # Reserved for host-scoped rules (e.g. third-party relays) — unused for now, on purpose.
    base_url: Optional[str] = None,
) -> Optional[DataTrainingWarning]:
    """Warning payload when *model_name* selects a data-training tier, else ``None``. Call after model
    resolution; surface ``.message`` as a confirm prompt."""
    model = (model_name or "").strip()
    if not model:
        return None
    model_lower, provider_lower = model.lower(), (provider or "").strip().lower()
    for predicate, message in _RULES:
        try:
            if predicate(model_lower, provider_lower):
                return DataTrainingWarning(model=model, provider=(provider or "").strip(), message=message)
        except Exception:
            continue  # a misbehaving predicate must never break model selection
    return None


# ── What a configured route's vendor documents about your prompts ──────────────────────────────
#
# Separate from Hermes' own usage stats: those never change what an inference vendor does with a
# chat. Each documented fact carries the vendor page it was read from; anything a vendor page does
# not state (or any route Hermes cannot tie to that vendor's own host) is ``unknown``, never a
# guess. Facts apply only when the route's base URL is the vendor's documented API host, so a
# proxy, relay or custom endpoint serving the same model id gets no badge.

_ANTHROPIC_TRAINING = "https://privacy.claude.com/en/articles/7996868-is-my-data-used-for-model-training"
_ANTHROPIC_RETENTION = "https://privacy.claude.com/en/articles/7996866-how-long-do-you-store-my-organization-s-data"
_OPENAI_DATA = "https://developers.openai.com/api/docs/guides/your-data"
_META_PRICING = "https://dev.meta.ai/docs/pricing-rate-limits"
_OPENROUTER_LOGGING = "https://openrouter.ai/docs/guides/privacy/provider-logging"


def _fact(state: str, source: Optional[str] = None, days: Optional[int] = None) -> dict[str, Any]:
    return {"state": state, "source": source, "days": days}


_UNKNOWN = _fact("unknown")

# provider id → (documented API hosts, training fact, retention fact, account-controls URL).
# Training states: "not_by_default" | "trains" | "depends" | "unknown".
# Retention states: "days" (with ``days``) | "depends" | "unknown".
_ROUTE_POLICIES: dict[str, tuple[tuple[str, ...], dict, dict, Optional[str]]] = {
    "anthropic": (
        ("api.anthropic.com",),
        _fact("not_by_default", _ANTHROPIC_TRAINING),
        _fact("days", _ANTHROPIC_RETENTION, 30),
        None,
    ),
    "openai-api": (
        ("api.openai.com",),
        _fact("not_by_default", _OPENAI_DATA),
        _fact("days", _OPENAI_DATA, 30),
        None,
    ),
    "meta-ai": (
        ("api.meta.ai",),
        _fact("not_by_default", _META_PRICING),
        _UNKNOWN,
        None,
    ),
    # An aggregator: what happens depends on the upstream it routes to and the account's own
    # privacy settings, which Hermes cannot read.
    "openrouter": (
        ("openrouter.ai",),
        _fact("depends", _OPENROUTER_LOGGING),
        _fact("depends", _OPENROUTER_LOGGING),
        "https://openrouter.ai/settings/privacy",
    ),
}


def _host(base_url: Optional[str]) -> str:
    try:
        return (urlparse((base_url or "").strip()).hostname or "").lower()
    except ValueError:
        return ""


def route_data_use(provider: Optional[str], model: Optional[str], base_url: Optional[str] = None) -> dict[str, Any]:
    """What the vendor behind one configured route documents about training on and retaining your
    prompts. ``verified`` is true only when the route reaches the vendor's own documented host; a
    data-training model id keeps its selection warning (``warning``) on every route."""
    provider_id = (provider or "").strip().lower()
    model_id = (model or "").strip()
    policy = _ROUTE_POLICIES.get(provider_id)
    host = _host(base_url)
    verified = bool(policy) and (not host or host in policy[0])
    training, retention, controls = (policy[1], policy[2], policy[3]) if verified else (_UNKNOWN, _UNKNOWN, None)
    warning = data_training_warning(model_id, provider=provider_id, base_url=base_url)
    if warning is not None and verified and provider_id == "meta-ai":
        # Meta's documented contributor tier trains on your content, whatever the route's default.
        # Elsewhere the warning still shows, but the route's own policy stays as documented/unknown.
        training = _fact("trains", _META_PRICING)
    return {
        "provider": provider_id,
        "model": model_id,
        "verified": verified,
        "training": training,
        "retention": retention,
        "controls_url": controls,
        "warning": warning.message if warning is not None else None,
    }


def configured_routes_data_use(cfg: Any) -> list[dict[str, Any]]:
    """``route_data_use`` for the profile's main model route (config.yaml ``model``)."""
    model_cfg = cfg.get("model") if isinstance(cfg, dict) else None
    if isinstance(model_cfg, str):
        model_cfg = {"default": model_cfg}
    if not isinstance(model_cfg, dict):
        return []
    model = model_cfg.get("default") or model_cfg.get("model") or ""
    provider = model_cfg.get("provider") or ""
    if not (isinstance(model, str) and model) and not (isinstance(provider, str) and provider):
        return []
    base_url = model_cfg.get("base_url")
    return [route_data_use(str(provider), str(model), base_url if isinstance(base_url, str) else None)]
