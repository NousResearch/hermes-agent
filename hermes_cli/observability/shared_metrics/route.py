"""Model route attribution for shared metrics: route class, provider kind and per-attempt rows.

The route class is derived locally from the endpoint a request was actually SENT to (after
credential rotation and provider fallback), never from config, and never exported as a URL or host:
only the closed ``ROUTE_CLASSES`` value leaves. ``welcome`` = the Nous free-tier welcome host,
``portal`` = the Nous Portal inference host, ``other`` = any other endpoint, ``unknown`` = no usable
endpoint (and every row recorded before this field existed).

Attempt rows (``hermes.model_attempt.count``) score each physical provider attempt against the
route it was sent on, so a fallback recovery no longer credits the origin route's errors to the
final route. The logical row (``hermes.model_route.count``) stays one per call.

Constants only at module scope: the contract imports them, so this module must not import the
contract at import time (the functions import it lazily).
"""

from __future__ import annotations

from typing import Any

MODEL_ATTEMPT_METRIC = "hermes.model_attempt.count"
MODEL_ATTEMPT_MARK = "hermes.model_attempt"
ROUTE_CLASSES = frozenset({"other", "portal", "unknown", "welcome"})
# shipped = a provider Hermes ships; custom = a user-named endpoint/provider; local = a loopback or
# local-server route; unresolved = no provider resolved (empty, ``auto``, unreadable).
PROVIDER_KINDS = frozenset({"custom", "local", "shipped", "unresolved"})

_LOOPBACK_HOSTS = frozenset({"localhost", "127.0.0.1", "::1", "0.0.0.0"})
_UNRESOLVED_PROVIDERS = frozenset({"", "auto", "unknown", "none"})


def _host(base_url: Any) -> str:
    if not isinstance(base_url, str) or not base_url.strip():
        return ""
    from urllib.parse import urlparse

    try:
        return (urlparse(base_url.strip()).hostname or "").lower()
    except ValueError:
        return ""


def _portal_hosts() -> frozenset[str]:
    hosts = {"inference-api.nousresearch.com"}
    try:
        from hermes_cli.auth_constants import DEFAULT_NOUS_INFERENCE_URL

        hosts.add(_host(DEFAULT_NOUS_INFERENCE_URL))
    except ImportError:
        return frozenset(hosts)
    return frozenset(h for h in hosts if h)


def route_class(base_url: Any) -> str:
    """The closed class of the endpoint a request went to; the URL itself never leaves."""
    host = _host(base_url)
    if not host:
        return "unknown"
    try:
        from hermes_cli.anon_auth import welcome_hosts

        if host in welcome_hosts():
            return "welcome"
    except (ImportError, OSError, ValueError):
        return "unknown"
    return "portal" if host in _portal_hosts() else "other"


def provider_kind(raw_provider: Any, base_url: Any, exported_provider: str) -> str:
    """Tell apart what ``provider=custom`` hides: a user-named endpoint, a local server, or nothing
    resolved. ``exported_provider`` is the catalog-reduced provider already on the row."""
    raw = raw_provider.strip().lower() if isinstance(raw_provider, str) else ""
    if raw in _UNRESOLVED_PROVIDERS:
        return "unresolved"
    if _host(base_url) in _LOOPBACK_HOSTS:
        return "local"
    if exported_provider != "custom":
        return "shipped"
    try:
        from ..shared_metrics_catalog import custom_provider_aliases, user_named_model_providers

        if raw in custom_provider_aliases() or raw in user_named_model_providers():
            return "local" if raw != "custom" and not raw.startswith("custom:") else "custom"
    except (ImportError, OSError, ValueError):
        return "custom"
    return "custom"


def model_call_fields(kwargs: dict[str, Any]) -> dict[str, str]:
    """Return the terminal model identity and provider route known to Hermes."""
    from ..shared_metrics_catalog import model_metric_name, provider_metric_name
    from ..shared_metrics_contract import MODEL_IDENTIFIER_MAX_LENGTH

    provider = provider_metric_name(kwargs.get("provider"))
    if provider_kind(kwargs.get("provider"), kwargs.get("base_url"), provider) in {"local", "custom"}:
        return {"model": "custom", "provider": provider}
    model = model_metric_name(kwargs.get("response_model"), provider, max_length=MODEL_IDENTIFIER_MAX_LENGTH)
    if model == "unknown":
        model = model_metric_name(kwargs.get("model"), provider, max_length=MODEL_IDENTIFIER_MAX_LENGTH)
    return {"model": model, "provider": provider}


def call_route(event: dict[str, Any]) -> dict[str, str]:
    """``{model, provider, route_class, provider_kind}`` for one hook event (pre/post/error)."""
    fields = model_call_fields(event)
    base_url = event.get("base_url")
    return {
        **fields,
        "provider_kind": provider_kind(event.get("provider"), base_url, fields["provider"]),
        "route_class": route_class(base_url),
    }


def attempt_fields(route: dict[str, str], *, call_role: str, outcome: str, error_class: str) -> dict[str, str]:
    """One physical attempt's bounded row: its own route, never the call's final route."""
    from .. import shared_metrics_contract as contract

    kind, rc = route.get("provider_kind") or "", route.get("route_class") or ""
    if outcome == "failed" and error_class == "none":
        error_class = "unknown"
    return {
        "call_role": call_role if call_role in contract.MODEL_CALL_ROLES else "primary",
        "error_class": error_class if error_class in contract.MODEL_ERROR_CLASSES else "unknown",
        "model": route.get("model", "unknown"),
        "outcome": outcome if outcome in contract.MODEL_OUTCOMES else "failed",
        "provider": route.get("provider", "unknown"),
        "provider_kind": kind if kind in PROVIDER_KINDS else "unresolved",
        "route_class": rc if rc in ROUTE_CLASSES else "unknown",
    }


def model_error_class(kwargs: dict[str, Any]) -> str:
    """The classifier's FailoverReason for one failed provider attempt."""
    from .. import shared_metrics_contract as contract

    reason = kwargs.get("reason")
    reason = reason.strip().lower() if isinstance(reason, str) else ""
    return reason if reason in contract.MODEL_ERROR_CLASSES - {"none"} else "unknown"
