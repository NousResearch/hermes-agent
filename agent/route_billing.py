"""Who pays for each configured route, previewed before any request is sent.

``route_billing`` classifies one route: a plan seat (Claude Pro/Max OAuth, a ChatGPT Codex login,
the Nous plan, other OAuth seats) is ``INCLUDED``; an API key on a host with a published price
list (OpenRouter, the OpenAI / Anthropic / Google APIs) is ``METERED``; a local endpoint or a
``:free`` model is ``FREE``; everything else (custom endpoints, coding plans sold as API keys) is
``UNKNOWN`` and makes no claim either way.

``build_route_preview`` resolves the primary, the delegation worker and every fallback entry the
way a session would (same resolvers, no inference request) and says, per route, which account
pays, whether the route is usable, and what happens at a plan limit. ``preview_fingerprint`` is a
digest of what was shown, so a changed route or account no longer matches a preview someone
already reviewed (``hermes usage --routes --expect``). Credentials never leave this module: rows
carry an account label (credential-pool label or the source name), never a key.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import logging
from enum import Enum
from typing import Any, Optional

logger = logging.getLogger(__name__)


class RouteBilling(str, Enum):
    INCLUDED = "included"
    METERED = "metered"
    FREE = "free"
    UNKNOWN = "unknown"


# Login-seat providers: the registry's OAuth / external-process auth types carry no API key.
_SEAT_AUTH_TYPES = frozenset({"oauth_device_code", "oauth_external", "oauth_minimax", "external_process"})
_LOCAL_PROVIDERS = frozenset({"lmstudio", "ollama", "local", "llamacpp", "llama.cpp", "vllm"})
# resolve_billing_route modes that price per token from a published list.
_METERED_MODES = frozenset({"official_models_api", "official_docs_snapshot"})


def _registry_auth_type(provider: str) -> str:
    from hermes_cli.auth import PROVIDER_REGISTRY
    return str(getattr(PROVIDER_REGISTRY.get(provider), "auth_type", "") or "")


def route_billing(provider: str, model: str, base_url: str = "", api_key: Any = None) -> RouteBilling:
    """How one route bills. UNKNOWN never asserts a cost it cannot know."""
    from agent.anthropic_credentials import anthropic_route_is_oauth
    from agent.model_metadata import is_local_endpoint
    from agent.usage_pricing import resolve_billing_route

    provider = (provider or "").strip().lower()
    model = (model or "").strip()
    if provider in _LOCAL_PROVIDERS or (base_url and is_local_endpoint(base_url)) or model.endswith(":free"):
        return RouteBilling.FREE
    if provider == "nous" or _registry_auth_type(provider) in _SEAT_AUTH_TYPES:
        return RouteBilling.INCLUDED
    if provider == "anthropic" and anthropic_route_is_oauth(base_url, api_key, provider=provider):
        return RouteBilling.INCLUDED
    mode = resolve_billing_route(model, provider=provider, base_url=base_url).billing_mode
    if mode == "subscription_included":
        return RouteBilling.INCLUDED
    return RouteBilling.METERED if mode in _METERED_MODES else RouteBilling.UNKNOWN


@dataclasses.dataclass(frozen=True)
class RoutePreviewRow:
    """One route as a session would bind it. ``account`` is a label, never a credential."""

    role: str
    provider: str
    model: str
    billing: RouteBilling = RouteBilling.UNKNOWN
    account: str = ""
    available: bool = False
    reason: str = ""
    inherits_primary: bool = False
    # sha256 of the credential: folded into preview_fingerprint only (a swapped key under the same
    # label is a changed account), never shown or serialized.
    credential_digest: str = dataclasses.field(default="", repr=False)

    def document(self) -> dict[str, Any]:
        doc = {**dataclasses.asdict(self), "billing": self.billing.value, "at_limit": at_limit(self)}
        doc.pop("credential_digest")
        return doc


# What a plan limit does, per billing class. Nous usage-window limits never fall back
# (agent.error_classifier::_classify_402); other seats' rate limits walk the fallback chain.
_AT_LIMIT = {
    RouteBilling.METERED: ("No plan allowance: every token is billed to this account. Any spending cap is set on "
                           "the provider account and is unknown here; Hermes sets none."),
    RouteBilling.FREE: "Not billed.",
    RouteBilling.UNKNOWN: "Unknown: Hermes cannot tell how this endpoint bills or whether it has a cap.",
}
_AT_LIMIT_NOUS = ("Past the plan allowance, the Nous account's Keep going on credits setting decides whether "
                  "credits pay (change it in /billing). A Nous plan limit never switches routes; included "
                  "usage resumes on the same model after the reset.")
_AT_LIMIT_SEAT = ("The {provider} account decides whether usage past the plan is billed (set with the vendor; "
                  "Hermes cannot change it). A rate limit moves the turn to the next ready fallback; the "
                  "primary is tried again at the start of each turn.")


def at_limit(row: RoutePreviewRow) -> str:
    """What happens at this route's plan limit, stated only as far as Hermes knows it."""
    if row.billing is not RouteBilling.INCLUDED:
        return _AT_LIMIT[row.billing]
    return _AT_LIMIT_NOUS if row.provider == "nous" else _AT_LIMIT_SEAT.format(provider=row.provider)


def _account_label(runtime: dict[str, Any], provider: str) -> str:
    """The credential-pool label of the entry this route would use, else its source name."""
    api_key = runtime.get("api_key")
    pool = runtime.get("credential_pool")
    if pool is None and api_key:
        try:
            from agent.credential_pool import load_pool
            pool = load_pool(provider)
        except Exception:  # health: allow BLE001 -- label lookup only; the source name still identifies the account
            logger.debug("route preview: no pool for %s", provider, exc_info=True)
    if pool is None or not api_key:
        return str(runtime.get("source") or "")
    entry_id = pool.entry_id_for_api_key(api_key)
    label = next((e.label for e in pool.entries() if e.id == entry_id), "") if entry_id else ""
    return str(label or runtime.get("source") or "")


def _credential_digest(api_key: Any) -> str:
    return hashlib.sha256(api_key.encode("utf-8")).hexdigest() if isinstance(api_key, str) and api_key else ""


def _row_from_runtime(role: str, model: str, runtime: dict[str, Any], requested: str) -> RoutePreviewRow:
    from hermes_cli.runtime_readiness import runtime_has_credentials

    provider = str(runtime.get("provider") or requested or "").strip().lower()
    base_url = str(runtime.get("base_url") or "")
    ready = runtime_has_credentials(runtime)
    return RoutePreviewRow(
        role=role, provider=provider, model=model,
        billing=route_billing(provider, model, base_url, runtime.get("api_key")),
        account=_account_label(runtime, provider) if ready else "", available=ready,
        reason="" if ready else f"No usable credentials for {provider}.",
        credential_digest=_credential_digest(runtime.get("api_key")) if ready else "")


def _unavailable(role: str, provider: str, model: str, exc: BaseException, base_url: str = "") -> RoutePreviewRow:
    """A route that did not resolve still names its billing class when the provider alone decides it;
    Anthropic's depends on the credential (OAuth seat vs API key), so it stays UNKNOWN."""
    from hermes_cli.fallback_check import _redacted
    provider = (provider or "").strip().lower()
    billing = RouteBilling.UNKNOWN if provider == "anthropic" else route_billing(provider, model, base_url)
    return RoutePreviewRow(role=role, provider=provider, model=model, billing=billing,
                           reason=_redacted(exc) or type(exc).__name__)


def _resolve_row(role: str, requested: str, model: str, kwargs: dict[str, Any]) -> RoutePreviewRow:
    from hermes_cli.runtime_provider import resolve_runtime_provider
    try:
        runtime = resolve_runtime_provider(**kwargs)
    except Exception as exc:  # health: allow BLE001 -- per-route diagnostic boundary, shown as unavailable
        logger.debug("route preview: %s %s/%s did not resolve", role, requested, model, exc_info=True)
        return _unavailable(role, requested, model, exc, str(kwargs.get("explicit_base_url") or ""))
    return _row_from_runtime(role, model, runtime, requested)


def _primary_request(config: dict[str, Any]) -> tuple[str, str, dict[str, Any]]:
    model_cfg = config.get("model")
    if not isinstance(model_cfg, dict):
        return "", str(model_cfg or "").strip(), {}
    provider = str(model_cfg.get("provider") or "").strip()
    model = str(model_cfg.get("default") or model_cfg.get("model") or "").strip()
    kwargs: dict[str, Any] = {"requested": provider or None, "target_model": model or None}
    if model_cfg.get("base_url"):
        kwargs["explicit_base_url"] = model_cfg["base_url"]
    return provider, model, kwargs


def _worker_row(config: dict[str, Any], primary: RoutePreviewRow) -> RoutePreviewRow:
    """The delegation worker, resolved by the subagent spawn's own credential resolver."""
    from agent.subagents.config import _resolve_delegation_credentials

    raw = config.get("delegation")
    cfg: dict[str, Any] = raw if isinstance(raw, dict) else {}
    if not (cfg.get("provider") or cfg.get("base_url")):
        # Inherits the parent's provider and credential; only a delegation.model override differs.
        model = str(cfg.get("model") or "").strip() or primary.model
        billing = RouteBilling.FREE if model.endswith(":free") else primary.billing
        return dataclasses.replace(primary, role="worker", model=model, billing=billing, inherits_primary=True)
    provider, model = str(cfg.get("provider") or "custom"), str(cfg.get("model") or "")
    try:
        bundle = _resolve_delegation_credentials(cfg, None)
    except ValueError as exc:
        return _unavailable("worker", provider, model, exc, str(cfg.get("base_url") or ""))
    return _row_from_runtime("worker", str(bundle.get("model") or model), bundle, provider)


def build_route_preview(config: dict[str, Any]) -> list[RoutePreviewRow]:
    """Primary, delegation worker and each fallback entry, resolved without any inference request."""
    from hermes_cli.fallback_config import fallback_entry_runtime_kwargs, get_fallback_chain
    from hermes_cli.left_core_migration import installs_held

    with installs_held():  # a preview must not install a provider plugin that left core
        provider, model, kwargs = _primary_request(config)
        primary = _resolve_row("primary", provider, model, kwargs)
        rows = [primary, _worker_row(config, primary)]
        for index, entry in enumerate(get_fallback_chain(config), 1):
            rows.append(_resolve_row(f"fallback {index}", str(entry.get("provider") or ""),
                                     str(entry.get("model") or ""), fallback_entry_runtime_kwargs(entry)))
    return rows


def paid_crossing(rows: list[RoutePreviewRow]) -> Optional[RoutePreviewRow]:
    """The fallback a plan-limited primary would move to when that fallback bills per token, else None.

    Only seat primaries other than Nous reach a fallback on a plan limit; the walk takes the first
    ready entry, so that entry alone decides whether the switch crosses into paid usage."""
    primary = rows[0] if rows else None
    if primary is None or primary.billing is not RouteBilling.INCLUDED or primary.provider == "nous":
        return None
    first_ready = next((r for r in rows if r.role.startswith("fallback") and r.available), None)
    return first_ready if first_ready is not None and first_ready.billing is RouteBilling.METERED else None


def preview_fingerprint(rows: list[RoutePreviewRow]) -> str:
    """12-hex digest of every shown field: any change of route, billing class, account or availability differs."""
    payload = json.dumps([dataclasses.asdict(r) | {"billing": r.billing.value} for r in rows], sort_keys=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12]
