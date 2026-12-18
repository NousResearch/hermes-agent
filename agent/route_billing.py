"""Who pays for each configured route, previewed before any request is sent.

``route_billing`` classifies one route: a plan seat (Claude Pro/Max OAuth, a ChatGPT Codex login,
the Nous plan, other OAuth seats) is ``INCLUDED``; an API key on the provider's own host with a
published price list (OpenRouter, the OpenAI / Anthropic / Google APIs) is ``METERED``; a local
endpoint or a ``:free`` model is ``FREE``; everything else (custom endpoints, relays in front of a
vendor, coding plans sold as API keys) is ``UNKNOWN`` and makes no claim either way.

``build_route_preview`` names the primary, the delegation worker and every fallback entry with the
session's own route rules (startup ``provider:model`` decoding, worker inheritance, the Codex
app-server opt-in) but reads only STORED state: registry providers go through the read-only auth
status builders that ``hermes status`` / ``doctor`` use, never the runtime credential resolver, so a
preview sends nothing, refreshes nothing and writes nothing. ``preview_fingerprint`` digests what was
shown (endpoint and payer included), so a changed route or account no longer matches a preview
someone already reviewed (``hermes usage --routes --expect``). Credentials never leave this module:
rows carry an account label, never a key.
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
# Billing classes that may spend money per request (``auth.require_paid_route_acceptance``).
PAID_CLASSES = frozenset({RouteBilling.METERED, RouteBilling.UNKNOWN})


def _registry_entry(provider: str) -> Any:
    from hermes_cli.auth import PROVIDER_REGISTRY
    return PROVIDER_REGISTRY.get(provider)


def _has_status_builder(provider: str) -> bool:
    """A provider ``hermes status`` reports on: a registry row or a bespoke builder (OpenRouter)."""
    from hermes_cli.auth import _BESPOKE_STATUS_FUNCTIONS
    return bool(provider) and (_registry_entry(provider) is not None or provider in _BESPOKE_STATUS_FUNCTIONS)


def _on_provider_host(provider: str, base_url: str) -> bool:
    """True when ``base_url`` is the provider's own inference host (or unset = its default). A
    relay in front of a vendor bills on its own terms, so a price list for the vendor proves nothing."""
    from utils import base_url_hostname
    if not base_url:
        return True
    default = str(getattr(_registry_entry(provider), "inference_base_url", "") or "")
    if provider == "openrouter":
        default = default or "https://openrouter.ai/api/v1"
    return bool(default) and base_url_hostname(base_url) == base_url_hostname(default)


def route_billing(provider: str, model: str, base_url: str = "", api_key: Any = None) -> RouteBilling:
    """How one route bills. UNKNOWN never asserts a cost it cannot know."""
    from agent.anthropic_credentials import anthropic_route_is_oauth
    from agent.model_metadata import is_local_endpoint
    from agent.usage_pricing import resolve_billing_route

    provider = (provider or "").strip().lower()
    model = (model or "").strip()
    if provider in _LOCAL_PROVIDERS or (base_url and is_local_endpoint(base_url)):
        return RouteBilling.FREE
    # A free or included claim needs positive evidence: the provider's own host. The same model id or a
    # seat provider name behind a relay or remote custom endpoint bills on that endpoint's terms.
    on_host = _on_provider_host(provider, base_url) if _has_status_builder(provider) else False
    if model.endswith(":free"):
        return RouteBilling.FREE if provider == "openrouter" and on_host else RouteBilling.UNKNOWN
    if provider == "nous" or str(getattr(_registry_entry(provider), "auth_type", "") or "") in _SEAT_AUTH_TYPES:
        return RouteBilling.INCLUDED if on_host else RouteBilling.UNKNOWN
    if provider == "anthropic" and on_host and anthropic_route_is_oauth(base_url, api_key, provider=provider):
        return RouteBilling.INCLUDED
    mode = resolve_billing_route(model, provider=provider, base_url=base_url).billing_mode
    if mode == "subscription_included":
        return RouteBilling.INCLUDED
    if mode in _METERED_MODES and _on_provider_host(provider, base_url):
        return RouteBilling.METERED
    return RouteBilling.UNKNOWN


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
    endpoint: str = ""
    note: str = ""
    # sha256 of the payer (credential, or the seat's account label): folded into
    # preview_fingerprint and payer_key only (a swapped key under the same label is a changed
    # account), never shown or serialized.
    credential_digest: str = dataclasses.field(default="", repr=False)

    def document(self) -> dict[str, Any]:
        doc = {**dataclasses.asdict(self), "billing": self.billing.value, "at_limit": at_limit(self)}
        doc.pop("credential_digest")
        return doc


# What a plan limit does, per billing class. Nous usage-window limits never fall back
# (agent.error_classifier::_classify_402); other seats' rate limits walk the fallback chain and
# stay there while the primary's cooldown lasts (agent.agent_runtime_helpers::restore_primary_runtime).
_AT_LIMIT = {
    RouteBilling.METERED: ("No plan allowance: every token is billed to this account. Any spending cap is set on "
                           "the provider account and is unknown here."),
    RouteBilling.FREE: "Not billed.",
    RouteBilling.UNKNOWN: "Unknown: Hermes cannot tell how this endpoint bills or whether it has a cap.",
}
_AT_LIMIT_NOUS = ("Past the plan allowance, the Nous account's Keep going on credits setting decides whether "
                  "credits pay (change it in /billing). A Nous plan limit never switches routes; included "
                  "usage resumes on the same model after the reset.")
_AT_LIMIT_SEAT = ("The {provider} account decides whether usage past the plan is billed (set with the vendor; "
                  "Hermes cannot change it). A rate limit moves the turn to the next ready fallback, and later "
                  "turns stay there while the primary's cooldown lasts; the primary is retried once it ends.")


def at_limit(row: RoutePreviewRow) -> str:
    """What happens at this route's plan limit, stated only as far as Hermes knows it."""
    if row.billing is not RouteBilling.INCLUDED:
        return _AT_LIMIT[row.billing]
    return _AT_LIMIT_NOUS if row.provider == "nous" else _AT_LIMIT_SEAT.format(provider=row.provider)


# Where the vendor (and only the vendor) sets overage and spend caps for an account, per billing class.
# Each URL is the one the vendor's own documentation names (checked 2026-12-18):
# support.claude.com "Manage usage credits for paid Claude plans" (Settings > Usage);
# platform.claude.com/docs/en/api/rate-limits ("Spend limits in the Claude Console");
# learn.chatgpt.com/docs/pricing (the Codex usage dashboard);
# developers.openai.com production best practices (the organization limits page);
# openrouter.ai/docs/api_reference/authentication (per-key credit limits on the key settings page).
_VENDOR_CONTROLS = {
    ("anthropic", RouteBilling.INCLUDED): "https://claude.ai/settings/usage",
    ("anthropic", RouteBilling.METERED): "https://platform.claude.com/spending/spend-limits",
    ("openai-codex", RouteBilling.INCLUDED): "https://chatgpt.com/codex/settings/usage",
    ("openai", RouteBilling.METERED): "https://platform.openai.com/settings/organization/limits",
    ("openrouter", RouteBilling.METERED): "https://openrouter.ai/settings/keys",
}
# Per billing class: (who enforces the limit, can usage past it be billed, cap known here, what a reset does).
_POLICY = {
    RouteBilling.METERED: ("provider_account", "always_billed", "unknown", "no_allowance"),
    RouteBilling.FREE: ("none", "not_billed", "not_billed", "none"),
    RouteBilling.UNKNOWN: ("unknown", "unknown", "unknown", "unknown"),
}
_POLICY_NOUS = ("nous_account", "keep_going_setting", "nous_billing", "same_model")
_POLICY_SEAT = ("vendor_plan", "vendor_setting", "unknown", "fallback_until_cooldown")


def route_policy(row: RoutePreviewRow) -> dict[str, str]:
    """Machine-readable overage policy for one route (the Desktop Billing page renders it).

    ``cap`` is ``unknown`` unless Hermes can establish it: a Nous overage is bounded by that account's
    credit balance and monthly cap (``billing.state`` carries both); every vendor or provider cap lives on
    that account and is never guessed here."""
    if row.billing is RouteBilling.INCLUDED:
        enforced_by, extra_usage, cap, at_reset = _POLICY_NOUS if row.provider == "nous" else _POLICY_SEAT
    else:
        enforced_by, extra_usage, cap, at_reset = _POLICY[row.billing]
    return {"enforced_by": enforced_by, "extra_usage": extra_usage, "cap": cap, "at_reset": at_reset,
            "vendor_url": _VENDOR_CONTROLS.get((row.provider, row.billing), "")}


def _digest(value: Any) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest() if isinstance(value, str) and value else ""


def credential_digest(credential: Any) -> str:
    """Digest of a usable credential; a placeholder (``no-key-required``) identifies no payer."""
    from hermes_cli.auth import has_usable_secret
    return _digest(credential) if has_usable_secret(credential) else ""


def public_endpoint(url: str) -> str:
    """``scheme://host[:port]/path`` of an endpoint: userinfo, query and fragment can carry secrets
    (``https://user:token@host/v1?key=...``) and never leave this module, in a row, a document or the
    acceptance store."""
    from urllib.parse import urlsplit, urlunsplit
    from hermes_cli.route_identity import normalize_route_base_url
    url = str(url or "").strip()
    if not url:
        return ""
    try:
        parts = urlsplit(url)
        host = _host_port(parts)
    except ValueError:
        return ""
    if not host:
        return ""
    return normalize_route_base_url(urlunsplit((parts.scheme, host, parts.path, "", "")))


def _host_port(parts: Any) -> str:
    """``host[:port]`` of a split URL, lower-cased, with an IPv6 literal kept in brackets."""
    host = (parts.hostname or "").lower()
    if ":" in host:
        host = f"[{host}]"
    return (host + (f":{parts.port}" if parts.port else "")) if host else ""


def url_secret_digest(url: str) -> str:
    """Digest of the parts of a URL that ``public_endpoint`` drops (userinfo, query): a relay can pick
    the paying account from ``?key=`` or ``user:token@``, so they identify the payer without being shown."""
    from urllib.parse import urlsplit
    try:
        parts = urlsplit(str(url or "").strip())
        userinfo = parts.netloc.rpartition("@")[0] if "@" in parts.netloc else ""
        query = "&".join(f"{k}={v}" for k, v in sorted(sent_query(parts.query).items()))
    except ValueError:
        return ""
    return _digest(f"{userinfo}?{query}") if (userinfo or query) else ""


def sent_query(query: str) -> dict[str, str]:
    """The query an OpenAI-wire client sends for a URL's query string: the first value of each key, as
    the client builders move it into ``default_query``. A repeated key's other values are never sent."""
    from urllib.parse import parse_qs
    return {k: v[0] for k, v in parse_qs(query).items()}


def client_url(base_url: str, default_query: Any = None) -> str:
    """The URL a built client sends to: its stripped ``base_url`` with its ``default_query`` put back, so
    the payer the runtime checks is the payer the preview (which reads the configured URL) showed."""
    from urllib.parse import urlencode, urlsplit, urlunsplit
    base_url = str(base_url or "")
    if not (isinstance(default_query, dict) and default_query):
        return base_url
    try:
        parts = urlsplit(base_url)
    except ValueError:
        return base_url
    query = {**sent_query(parts.query), **{str(k): str(v) for k, v in default_query.items()}}
    return urlunsplit(parts._replace(query=urlencode(query)))


def bind_url_secrets(digest: str, url: str) -> str:
    """A credential digest bound to the URL's hidden credentials: another ``?key=`` is another payer."""
    extra = url_secret_digest(url)
    return _digest(f"{digest}|{extra}") if extra else digest


def _payer_host(provider: str, endpoint: str) -> str:
    """The host (and port) requests go to; an unset endpoint is the provider's default host, so a
    preview row and the runtime's resolved URL for the same destination agree."""
    from urllib.parse import urlsplit
    if not endpoint:
        endpoint = str(getattr(_registry_entry(provider), "inference_base_url", "") or "")
        if provider == "openrouter":
            endpoint = endpoint or "https://openrouter.ai/api/v1"
    try:
        return _host_port(urlsplit(endpoint))
    except ValueError:
        return ""


def payer_key(provider: str, credential_digest: str, endpoint: str = "") -> str:
    """Stable id of who pays and where: provider + credential (or seat label) digest + destination
    host. The same key sent to another host is another payer (a relay bills on its own terms)."""
    provider = (provider or "").strip().lower()
    host = _payer_host(provider, endpoint)
    if not (credential_digest or host):
        return ""
    return hashlib.sha256(f"{provider}|{credential_digest}|{host}".encode()).hexdigest()[:16]


def _read_only_status(provider: str) -> dict[str, Any]:
    """The auth status builders ``hermes status`` uses: read-only by contract (#68004). Nous's
    default builder validates by resolving runtime credentials, so its local snapshot is used."""
    if provider == "nous":
        from hermes_cli.auth_nous import get_nous_auth_status_local
        return get_nous_auth_status_local()
    from hermes_cli.auth import get_auth_status
    return get_auth_status(provider)


def _next_pool_entry(provider: str, model: str = "") -> Any:
    """The stored pool entry ``select`` would pick now, from a pool built in memory from the stored rows:
    ``choose`` counts, rotates, refreshes and saves nothing, and no seeding or healing runs."""
    try:
        from agent.credential_pool import CredentialPool, PooledCredential, read_credential_pool
        rows = [p for p in read_credential_pool(provider) if isinstance(p, dict)]
        if not rows:
            return None
        # With the route's model, as the session selects: a per-model cooldown benches an account only for that model.
        return CredentialPool(provider, [PooledCredential.from_dict(provider, p) for p in rows]).choose(model=model or None)
    except Exception:  # health: allow BLE001 -- an unreadable pool falls back to the status builder
        logger.debug("route preview: %s pool unreadable", provider, exc_info=True)
        return None


def _seat_payer(provider: str, source: str) -> str:
    """A login seat's payer: its label plus WHICH account is signed in (digested), so signing this profile
    into another account is another payer, not the same ``auth_store_local`` label."""
    from hermes_cli.auth import get_provider_auth_state
    from hermes_cli.auth_constants import stored_login_digest
    try:
        login = stored_login_digest(get_provider_auth_state(provider))
    except Exception:  # health: allow BLE001 -- an unreadable store leaves the label as the payer
        login = ""
    return f"{source}|{login}" if login else source


def _stored_route(request: dict[str, Any]) -> dict[str, Any]:
    """A runtime-shaped dict for one route from stored state only (``resolve_runtime_provider`` kwargs in)."""
    from hermes_cli.config import get_env_value
    from hermes_cli.runtime_provider import resolve_runtime_provider
    from hermes_cli.runtime_readiness import runtime_has_credentials

    provider = str(request.get("requested") or "").strip().lower()
    base_url = str(request.get("explicit_base_url") or "")
    explicit_key = request.get("explicit_api_key")
    if provider in ("", "auto") and not base_url:
        # No provider configured: name the one auto-detection picks (env keys, then logins), then read
        # that provider's stored status like any other; resolving the runtime would seed its pool.
        from hermes_cli.auth import resolve_provider
        provider = resolve_provider("auto")
    if _has_status_builder(provider):
        if explicit_key:
            return {"provider": provider, "base_url": base_url, "api_key": explicit_key,
                    "source": "configured key", "available": True}
        # A stored pool entry answers first: the API-key status builder loads (and may re-save) the pool.
        if provider == "nous" and not base_url:
            # The runtime layers the NOUS_INFERENCE_BASE_URL override over the stored inference host.
            from hermes_cli.auth_nous import _nous_inference_env_override
            base_url = _nous_inference_env_override() or ""
        pooled = _next_pool_entry(provider, str(request.get("target_model") or ""))
        if pooled is not None:
            # The pool entry the session would use next (its key, auth type and endpoint), not a label.
            from hermes_cli.runtime_provider import _pool_entry_api_key, _pool_entry_base_url
            key = _pool_entry_api_key(pooled)
            if key:
                return {"provider": provider, "base_url": base_url or _pool_entry_base_url(pooled),
                        "api_key": key, "seat": "",
                        "source": str(getattr(pooled, "label", "") or getattr(pooled, "source", "") or "pool"),
                        "available": True}
        status = _read_only_status(provider)
        source = str(status.get("key_source") or status.get("source") or status.get("credential_source") or "")
        env_key = get_env_value(source) if source.isupper() else None
        ready = bool(status.get("logged_in") or status.get("configured"))
        reason = "" if ready else str(status.get("error") or f"No usable credentials for {provider}.")
        if ready and status.get("rate_limited"):
            ready, reason = False, str(status.get("error") or f"{provider} is rate limited until its reset.")
        return {"provider": provider, "base_url": base_url or str(status.get("base_url") or status.get("inference_base_url") or ""),
                "api_key": env_key or "", "seat": "" if env_key else _seat_payer(provider, source), "source": source,
                "available": ready, "reason": reason.splitlines()[0][:200] if reason else ""}
    # Custom / named-custom / alias endpoints: their key comes from config or a named env var, never
    # from an OAuth seat, so the session resolver itself has nothing to refresh on this path.
    from hermes_cli.runtime_provider_custom import custom_pool_reads_only
    with custom_pool_reads_only():  # a pool-backed custom endpoint: choose(), never select()
        runtime = resolve_runtime_provider(**request)
    ready = runtime_has_credentials(runtime)
    return {**runtime, "requested": provider, "available": ready,
            "reason": "" if ready else f"No usable credentials for {provider}."}


def _row(role: str, model: str, route: dict[str, Any], config: dict[str, Any], *, inherits: bool = False,
         note: str = "") -> RoutePreviewRow:
    from hermes_cli.runtime_provider import _maybe_apply_codex_app_server_runtime

    provider = str(route.get("provider") or "").strip().lower()
    base_url = str(route.get("base_url") or "")
    available = bool(route.get("available"))
    api_key = route.get("api_key")
    billing = route_billing(provider, model, base_url, api_key)
    if provider == "anthropic" and not api_key and route.get("seat") and available:
        billing = RouteBilling.INCLUDED  # a Claude Code / Hermes OAuth login file, never an API key
    elif provider == "anthropic" and not available:
        billing = RouteBilling.UNKNOWN  # no credential read: an OAuth seat or an API key decides
    account = str(route.get("source") or "")
    raw_model = config.get("model")
    model_cfg: dict[str, Any] = raw_model if isinstance(raw_model, dict) else {}
    requested = str(route.get("requested") or provider)
    if _maybe_apply_codex_app_server_runtime(provider=provider, api_mode="", model_cfg=model_cfg,
                                             requested_provider=requested) == "codex_app_server":
        # model.openai_runtime=codex_app_server: the app-server signs in with its own Codex login and
        # the key/endpoint above are unused, so that login (not this key) is the payer.
        billing, account = RouteBilling.UNKNOWN, "Codex app-server login"
        note = "model.openai_runtime is codex_app_server: the app-server's own login pays; Hermes cannot see which."
        api_key, route = "", {**route, "seat": "codex-app-server"}
    digest = bind_url_secrets(credential_digest(api_key) or _digest(route.get("seat")), base_url)
    return RoutePreviewRow(
        role=role, provider=provider, model=model, billing=billing, account=account if available else "",
        available=available, reason=str(route.get("reason") or ""), inherits_primary=inherits,
        endpoint=public_endpoint(base_url), note=note, credential_digest=digest if available else "")


def _unavailable(role: str, provider: str, model: str, exc: BaseException, base_url: str = "") -> RoutePreviewRow:
    """A route that did not resolve still names its billing class when the provider alone decides it;
    Anthropic's depends on the credential (OAuth seat vs API key), so it stays UNKNOWN."""
    from hermes_cli.fallback_check import _redacted
    provider = (provider or "").strip().lower()
    billing = RouteBilling.UNKNOWN if provider == "anthropic" else route_billing(provider, model, base_url)
    return RoutePreviewRow(role=role, provider=provider, model=model, billing=billing,
                           reason=_redacted(exc) or type(exc).__name__)


def _resolved(role: str, request: dict[str, Any], config: dict[str, Any]) -> tuple[RoutePreviewRow, dict[str, Any]]:
    model = str(request.get("target_model") or "")
    try:
        route = _stored_route(request)
    except Exception as exc:  # health: allow BLE001 -- per-route diagnostic boundary, shown as unavailable
        logger.debug("route preview: %s %s did not resolve", role, request.get("requested"), exc_info=True)
        provider = str(request.get("requested") or "")
        return _unavailable(role, provider, model, exc, str(request.get("explicit_base_url") or "")), {}
    return _row(role, model, route, config), route


def _primary_request(config: dict[str, Any]) -> dict[str, Any]:
    """The primary's request through the startup decoder every session uses (``provider:model``,
    aliases, configured ``provider/model``), else ``model.provider`` / ``model.base_url``."""
    from agent.subagents.routes import _profile_model_request
    request = _profile_model_request(config)
    raw_model = config.get("model")
    model_cfg: dict[str, Any] = raw_model if isinstance(raw_model, dict) else {}
    if not request.get("requested"):
        request["requested"] = str(model_cfg.get("provider") or "").strip() or None
        if model_cfg.get("base_url") and not request.get("explicit_base_url"):
            request["explicit_base_url"] = model_cfg["base_url"]
    return request


def _worker_row(config: dict[str, Any], primary: RoutePreviewRow, primary_route: dict[str, Any]) -> RoutePreviewRow:
    """The delegation worker under ``agent.subagents.config::_resolve_child_runtime``'s inheritance: a
    ``delegation.provider`` brings its own route and key; a bare ``delegation.base_url`` keeps the
    parent's provider and key (unless ``delegation.api_key``); otherwise the parent's route, with only
    ``delegation.model`` possibly differing (re-classified: a paid model on a free route is paid)."""
    raw = config.get("delegation")
    cfg = {k: str(v or "").strip() for k, v in (raw if isinstance(raw, dict) else {}).items()
           if k in ("provider", "model", "base_url", "api_key")}
    model = cfg.get("model") or primary.model
    if cfg.get("provider"):
        request = {"requested": cfg["provider"], "target_model": model,
                   "explicit_base_url": cfg.get("base_url") or None, "explicit_api_key": cfg.get("api_key") or None}
        return _resolved("worker", request, config)[0]
    if cfg.get("base_url"):
        key = cfg.get("api_key") or primary_route.get("api_key") or ""
        route = {**primary_route, "base_url": cfg["base_url"], "api_key": key,
                 "seat": "" if key else primary_route.get("seat"),
                 "source": "delegation.api_key" if cfg.get("api_key") else f"{primary.account or 'primary'} (inherited)"}
        return _row("worker", model, route, config)
    if not primary_route:
        return dataclasses.replace(primary, role="worker", model=model, inherits_primary=True)
    return _row("worker", model, primary_route, config, inherits=True)


def build_route_preview(config: dict[str, Any]) -> list[RoutePreviewRow]:
    """Primary, delegation worker and each fallback entry from stored state, without any request."""
    from hermes_cli.fallback_config import fallback_entry_runtime_kwargs, get_fallback_chain
    from hermes_cli.left_core_migration import installs_held

    from agent.models_dev import catalogs_cache_only
    # A preview must not install a provider plugin that left core, nor refresh a model catalog.
    with installs_held(), catalogs_cache_only():
        primary, primary_route = _resolved("primary", _primary_request(config), config)
        rows = [primary, _worker_row(config, primary, primary_route)]
        for index, entry in enumerate(get_fallback_chain(config), 1):
            rows.append(_resolved(f"fallback {index}", fallback_entry_runtime_kwargs(entry), config)[0])
    return rows


def _identity(row: RoutePreviewRow) -> Any:
    from agent.backend_identity import BackendIdentity
    return BackendIdentity.build(provider=row.provider, model=row.model, base_url=row.endpoint)


def paid_crossing(rows: list[RoutePreviewRow]) -> Optional[RoutePreviewRow]:
    """The fallback a plan-limited primary would move to when that fallback may bill, else None.

    Only seat primaries other than Nous reach a fallback on a plan limit. The chat walk skips an entry
    that is the same backend as the failed primary (``agent.backend_identity::should_skip_candidate``)
    and takes the first ready one after it, so that entry alone decides the crossing."""
    from agent.backend_identity import should_skip_candidate
    primary = rows[0] if rows else None
    if primary is None or primary.billing is not RouteBilling.INCLUDED or primary.provider == "nous":
        return None
    failed = _identity(primary)
    first_ready = next((r for r in rows if r.role.startswith("fallback") and r.available
                        and not should_skip_candidate(_identity(r), failed)), None)
    return first_ready if first_ready is not None and first_ready.billing in PAID_CLASSES else None


def row_payer_key(row: RoutePreviewRow) -> str:
    return payer_key(row.provider, row.credential_digest, row.endpoint)


def profile_nous_payer(config: dict[str, Any]) -> str:
    """Payer key of this profile's own Nous login (the account ``billing.state`` describes), or ''.
    A Nous route paid by any other credential or host is another account."""
    try:
        own = _row("nous login", "", _stored_route({"requested": "nous"}), config)
    except Exception:  # health: allow BLE001 -- no readable Nous login means no account to match
        logger.debug("route preview: the profile's Nous login did not resolve", exc_info=True)
        return ""
    return row_payer_key(own) if own.available else ""


def preview_fingerprint(rows: list[RoutePreviewRow]) -> str:
    """12-hex digest of every shown field plus endpoint and payer: any change of route, endpoint,
    billing class, account or availability differs."""
    payload = json.dumps([dataclasses.asdict(r) | {"billing": r.billing.value} for r in rows], sort_keys=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12]
