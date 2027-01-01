"""Structured error-surface descriptors for UI clients (Desktop/TUI).

Maps the internal failure taxonomy (``FailoverReason`` values carried in turn
results as ``failure_reason``, or raw exceptions from the turn dispatcher)
onto a small, stable wire descriptor ``{"layer", "code", "retryable"}``.
Layers: provider (model API rejected/failed), endpoint (user-configured
custom/local endpoint transport failure), streaming (SSE dropped mid-turn),
auth, billing (fallback signal; clients usually have a richer
``billing_block``), gateway (local runtime errored), disk (disk full).
Dependency-light and NEVER raises: surfacing diagnostics must not break the
error path it describes. Descriptors are advisory — clients fall back to
string sniffing when absent or partial.
"""

from __future__ import annotations

import logging
import re
import time
from typing import Any, Optional

from hermes_cli.auth_constants import CLAUDE_CODE_REFRESH_BLOCKED, CLAUDE_CODE_RENEWAL_MESSAGE

logger = logging.getLogger(__name__)

# Import persistence error types for classification
from persistence.sqlite._state.errors import CompressionSessionBusyError, SessionCompressionInProgressError as _SessionCompressionInProgressError

LAYER_PROVIDER = "provider"
LAYER_ENDPOINT = "endpoint"
LAYER_STREAMING = "streaming"
LAYER_AUTH = "auth"
LAYER_BILLING = "billing"
LAYER_GATEWAY = "gateway"
LAYER_DISK = "disk"
LAYER_STORAGE = "storage"  # persistence layer errors like compression_busy

# failure_reason → UI layer. Unlisted reasons fall back to LAYER_PROVIDER:
# every FailoverReason comes from classifying a provider call. Loop-site codes
# (agent/turn_failure_copy.py::SITE_FAILURE_CODES) are listed explicitly: the
# ones that are not provider verdicts map to the gateway layer so the client
# does not offer "Switch provider"; the ones the model/provider caused
# (cut-off output, empty or broken reply) stay on the provider layer, where the
# clients' per-code copy names the real fix (`continue`, smaller steps, /retry).
_REASON_TO_LAYER = {
    CLAUDE_CODE_REFRESH_BLOCKED: LAYER_AUTH,
    "auth": LAYER_AUTH, "auth_permanent": LAYER_AUTH, "billing": LAYER_BILLING, "billing_unverified": LAYER_BILLING,
    "loop_error": LAYER_GATEWAY, "interpreter_shutdown": LAYER_GATEWAY, "session_busy": LAYER_GATEWAY,
    "gateway_connection": LAYER_GATEWAY, "host_error": LAYER_GATEWAY, "workspace_unavailable": LAYER_GATEWAY,
    "launch_credentials_unavailable": LAYER_GATEWAY,
    "local_runtime_unavailable": LAYER_ENDPOINT,  # the managed local model server is down
    "local_model_not_found": LAYER_ENDPOINT,  # the local server runs without the picked model
    "local_pick_pending": LAYER_ENDPOINT,  # a switch to the local model that has not taken effect
    "truncated": LAYER_PROVIDER, "empty_response": LAYER_PROVIDER, "invalid_response": LAYER_PROVIDER,
    "context_overflow": LAYER_PROVIDER,  # a bigger-window model IS the fix, so Switch provider applies
    "malformed_tool_call": LAYER_PROVIDER,  # the model cannot emit valid arguments; another model can
}

# Failures between us and the base_url (not a provider verdict); on a
# custom/local endpoint they point at the user's endpoint config.
_TRANSPORT_REASONS = {"timeout", "ssl_cert_verification"}
# Free-tier kinds where a later send can succeed on its own (a wait, an outage clearing); the
# rest need a sign-in or another provider.
_FREE_TIER_RETRYABLE_KINDS = {"rate_limited", "at_capacity", "outage"}

# Deterministic for the request — a bare "Retry" repeats the failure. Fallback
# only: current backends stamp the classifier's verdict in ``failure_retryable``.
# Kept in sync with ``classify_api_error``'s retryable=False verdicts.
_NON_RETRYABLE_REASONS = {
    "auth", "auth_permanent", "billing", "billing_unverified", "content_policy_blocked",
    "provider_policy_blocked", "data_policy_denied", "model_not_found", "format_error", "ssl_cert_verification",
    "context_overflow", "interpreter_shutdown", "upstream_blocked", "region_blocked",
    "guardrail_blocked", "reasoning_configuration", "malformed_tool_call",
}

# Providers whose base_url is user-supplied rather than a known vendor.
_CUSTOM_ENDPOINT_PROVIDERS = {"custom", "local", "llama.cpp", "llamacpp", "ollama", "lmstudio", "vllm"}

# Mid-stream drop markers. Deliberately narrow: our own retry-exhaustion
# summaries plus the OpenAI SDK's stream-abort errors. ``sse`` counts only as its
# own token (``SSE``, ``sse:``, ``SSEError``): as a bare substring it matched
# "processed", "assessed", "passes".
_STREAM_DROP_RE = re.compile(
    r"stream connection|peer closed connection|incomplete chunked read|connection broken"
    r"|stream ended prematurely|(?-i:(?<![A-Za-z])(?:sse|SSE)(?![a-z]))|mid-stream",
    re.IGNORECASE,
)

# Exception top-level modules that mean "API/transport call failed" (vs. a bug
# in our dispatcher = gateway layer): every SDK family our adapters raise from
# plus raw transports.
_API_EXC_MODULE_PREFIXES = (
    "openai", "httpx", "httpcore", "anthropic", "botocore", "boto3", "google",
    "grpc", "requests", "aiohttp", "ssl", "socket", "urllib",
)


def _is_custom_endpoint(provider: Optional[str]) -> bool:
    p = (provider or "").strip().lower()
    return p in _CUSTOM_ENDPOINT_PROVIDERS or p.startswith("custom:")


def _looks_like_stream_drop(message: str) -> bool:
    return _STREAM_DROP_RE.search(message) is not None


def _unclassified_result_surface(result: dict, error_text: str, provider: str, model: str) -> dict:
    if result.get("compression_deferred"):
        surface = _surface(LAYER_GATEWAY, "compression_deferred", True, provider, model)
        if error_text:
            surface["message"] = error_text
        return surface
    drop = _looks_like_stream_drop(error_text)
    return _surface(LAYER_STREAMING if drop else LAYER_PROVIDER, "stream_drop" if drop else "unknown", True, provider, model)


def _surface(layer: str, code: str, retryable: bool, provider: str = "", model: str = "") -> dict:
    if code == CLAUDE_CODE_REFRESH_BLOCKED:
        provider = "anthropic"
    # Identity captured at classification time, so clients report the session
    # that actually failed — not whatever the composer points at later.
    identity = {k: v for k, v in (("provider", provider), ("model", model)) if v}
    surface = {"layer": layer, "code": code, "retryable": bool(retryable), **identity}
    if provider:
        # Clients name the failing provider in the card copy ("OpenCode Go did
        # not answer…"), not by its config slug.
        surface["provider_label"] = _provider_label(provider)
    if code == CLAUDE_CODE_REFRESH_BLOCKED:
        # Pre-request refusal: there is no sent bearer to infer the auth kind from.
        return {**surface, "auth_kind": "oauth", "message": CLAUDE_CODE_RENEWAL_MESSAGE, "retryable": False}
    if layer == LAYER_AUTH and provider:
        # OAuth providers are fixed by signing in again; API-key providers by
        # replacing the key. The client's one-click recovery needs to know which.
        surface["auth_kind"] = auth_kind(provider)
        if surface["auth_kind"] == "api_key" and (env_var := _api_key_env(provider)):
            surface["api_key_env"] = env_var
    return surface


def _api_key_env(provider: str) -> str:
    """The env var holding ``provider``'s API key, so the client can open that row."""
    try:
        from hermes_cli.provider_catalog import provider_catalog_by_slug

        descriptor = provider_catalog_by_slug().get(provider.strip().lower())
        return descriptor.api_key_env_vars[0] if descriptor and descriptor.api_key_env_vars else ""
    except Exception:  # pragma: no cover — advisory only
        return ""


def _provider_label(provider: str) -> str:
    try:
        from hermes_cli.models import provider_label

        return provider_label(provider)
    except Exception:  # pragma: no cover — advisory only
        return provider


def _agent_signed_in(agent: Any, slug: str) -> bool:
    """True when ``agent`` sent ``slug``'s request with a sign-in grant rather than an API key.

    Anthropic is on the API-keys tab yet is often reached through a Claude Code or Hermes login
    (or an ``sk-ant-oat`` token in ``ANTHROPIC_TOKEN``, which the pool stores as an ``api_key``
    row): the adapter's own OAuth verdict is the authority there (#158828)."""
    if agent is None or str(getattr(agent, "provider", "") or "").strip().lower() != slug:
        return False
    if slug == "anthropic" and getattr(agent, "_is_anthropic_oauth", False) is True:
        return True
    current = getattr(getattr(agent, "_credential_pool", None), "current", None)
    entry = current() if callable(current) else None
    return getattr(entry, "auth_type", "") == "oauth"


def auth_kind(provider: Optional[str], agent: Any = None) -> str:
    """``"oauth"`` for providers whose credential is an OAuth/subscription grant
    (desktop Accounts tab) or whose live credential on ``agent`` is a sign-in,
    ``"api_key"`` for everything else."""
    if _agent_signed_in(agent, (provider or "").strip().lower()):
        return "oauth"
    try:
        from hermes_cli.provider_catalog import provider_catalog_by_slug

        descriptor = provider_catalog_by_slug().get((provider or "").strip().lower())
        return "oauth" if descriptor is not None and descriptor.tab == "accounts" else "api_key"
    except Exception:  # pragma: no cover — advisory only
        return "api_key"


def _disk_full(candidate: Any) -> bool:
    try:
        from storage_errors import is_disk_full_error

        return bool(is_disk_full_error(candidate))
    except Exception:  # pragma: no cover - defensive import guard
        return False


def _result_layer(reason: str, error_text: str, provider: str) -> str:
    if reason in _REASON_TO_LAYER:
        return _REASON_TO_LAYER[reason]
    if reason in _TRANSPORT_REASONS and _is_custom_endpoint(provider):
        return LAYER_ENDPOINT
    return LAYER_STREAMING if _looks_like_stream_drop(error_text) else LAYER_PROVIDER


def _with_limit_details(surface: dict, result: dict) -> dict:
    if surface["code"] == "rate_limit" and isinstance(plan := result.get("free_plan_limit"), dict):
        surface.update(code="free_plan_limit", org_id=plan.get("org_id"), billing_url=plan.get("billing_url"))
    if isinstance(resets_at := result.get("failure_resets_at"), (int, float)) and not isinstance(resets_at, bool):
        surface["resets_at"] = float(resets_at)
    return surface


def _apply_effect_evidence(surface: dict, result: dict) -> dict:
    """Once a tool of the turn may have run, a blind prompt retry could repeat side effects."""
    if result.get("tools_may_have_run") is True:
        surface["retryable"] = False
        surface["tools_may_have_run"] = True
        surface.pop("resets_at", None)
    return surface


def _build_result_surface(result: dict, provider: str, model: str) -> Optional[dict]:
    error_text = str(result.get("error") or "")
    reason = str(result.get("failure_reason") or "").strip()
    if not error_text and not reason:
        return None
    # Disk-full wins outright: the fix (free space) is unrelated to the
    # provider stack; storage_errors owns the pattern list.
    if error_text and _disk_full(error_text):
        return _surface(LAYER_DISK, "disk_full", False, provider, model)
    if result.get("billing_block") or reason in ("billing", "billing_unverified"):
        if window_message := str(result.get("usage_window_message") or ""):
            # A window plan's limit, not an empty account: the card shows the stop-line sentence.
            # Retry is the natural next click once Keep going / a top-up is on, and at the reset.
            surface = _surface(LAYER_BILLING, "usage_window", True, provider, model)
            surface["message"] = window_message
            if isinstance(limit := result.get("usage_limit"), dict):
                # What ran out, the plan's recommended models that still work, and the credits
                # option: the card's one-click buttons (agent/plan_limits.py).
                surface["usage_limit"] = limit
            return _with_limit_details(surface, result)
        return _surface(LAYER_BILLING, reason or "billing", False, provider, model)
    # The Nous free tier refused or could not serve the turn (``agent/turn_recovery.py``
    # stamps ``free_tier``): its own code, so a client offers the free sign-in rather than an
    # OAuth re-login, and the chat sentence rides along as the card body.
    if isinstance(free_tier := result.get("free_tier"), dict) and free_tier.get("kind"):
        kind = str(free_tier["kind"])
        surface = _surface(LAYER_PROVIDER, f"free_tier_{kind}", kind in _FREE_TIER_RETRYABLE_KINDS, provider, model)
        if message := str(free_tier.get("message") or ""):
            surface["message"] = message
        return surface
    # The primary's login lapsed at route time and the fallback was refused too: signing the primary
    # back in is the fix, so the card names it. A fallback rate limit or overflow keeps its own card.
    if (reason in ("auth", "auth_permanent") and isinstance(primary := result.get("primary_auth_failure"), dict)
            and primary.get("provider")):
        return _surface(LAYER_AUTH, "auth", False, str(primary["provider"]))
    if not reason:  # failed result without a classified reason (legacy paths)
        return _unclassified_result_surface(result, error_text, provider, model)
    # Prefer the classifier's own verdict (``failure_retryable``); the
    # reason-set fallback covers older results.
    retryable = result.get("failure_retryable")
    if not isinstance(retryable, bool):
        retryable = reason not in _NON_RETRYABLE_REASONS
    surface = _surface(_result_layer(reason, error_text, provider), reason, retryable, provider, model)
    if reason == "data_policy_denied":
        from agent.turn_failure_copy import is_free_model

        if is_free_model(model):
            surface["free_model"] = True
    if reason in ("invalid_provider", "persistent_rejected") and error_text:
        # The resolver's sentence names the stale provider and where to pick another one.
        surface["message"] = error_text
    if result.get("provider_missing") is True:
        # No provider was ever set up: a client offers setup, not a fix for a key nobody entered.
        surface["provider_missing"] = True
    if surface.get("auth_kind") == "api_key" and result.get("auth_kind") == "oauth":
        # The turn sent a sign-in on an API-keys-tab provider (#158828): offer a re-login.
        surface["auth_kind"] = "oauth"
        surface.pop("api_key_env", None)
    # Resets-at and the free-plan limit card come from the shared helper.
    return _with_limit_details(surface, result)


def build_error_surface_from_result(result: Any, provider: str = "", model: str = "") -> Optional[dict]:
    """Descriptor for a returned-error turn result (``failed=True`` dicts).

    Uses the stamped ``failure_reason`` plus error text. None when the result
    carries no failure signal.
    """
    try:
        if not isinstance(result, dict):
            return None
        surface = _build_result_surface(result, provider, model)
        return _apply_effect_evidence(surface, result) if surface is not None else None
    except Exception:  # pragma: no cover — never break the error path
        logger.debug("error_surface: result classification failed", exc_info=True)
        return None


def _auth_error_in_chain(exc: BaseException) -> Optional[Any]:
    """Return the first ``AuthError`` in ``exc``'s cause/context chain, or None."""
    try:
        from hermes_cli.auth_constants import AuthError
    except ImportError:  # pragma: no cover — advisory only
        return None
    seen: set[int] = set()
    cur: Optional[BaseException] = exc
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        if isinstance(cur, AuthError):
            return cur
        cur = cur.__cause__ or cur.__context__
    return None


def _auth_error_surface(auth_err: Any, message: str, provider: str, model: str) -> dict:
    from hermes_cli.auth import is_rate_limited_auth_error

    auth_code = str(getattr(auth_err, "code", "") or "").strip()
    if auth_code == CLAUDE_CODE_REFRESH_BLOCKED:
        return _surface(LAYER_AUTH, auth_code, False, "anthropic", model)
    if auth_code == "invalid_provider":
        surface = _surface(LAYER_PROVIDER, "invalid_provider", False, "", model)
        surface["message"] = message
        return surface
    if auth_code == "no_provider_configured":
        return {**_surface(LAYER_AUTH, "auth_permanent", False, "", model), "provider_missing": True}
    err_provider = str(getattr(auth_err, "provider", "") or "").strip().lower()
    fallback_provider = (provider or "").strip().lower()
    resolved = err_provider if err_provider not in ("", "auto") else fallback_provider
    if resolved == "auto":
        resolved = ""
    if is_rate_limited_auth_error(auth_err):
        surface = _surface(LAYER_PROVIDER, "rate_limit", True, resolved, model)
        retry_after = getattr(auth_err, "retry_after", None)
        if isinstance(retry_after, (int, float)) and not isinstance(retry_after, bool) and retry_after > 0:
            surface["resets_at"] = time.time() + float(retry_after)
        return surface
    if auth_code == "temporarily_unavailable" or (
        getattr(auth_err, "retryable", None) is True and not getattr(auth_err, "relogin_required", False)
    ):
        # Transient Portal outages / edge challenges on token refresh must stay retryable rather than
        # inheriting non-retryable WAF codes like ``upstream_blocked`` (which hides Retry in Desktop).
        code = "overloaded" if auth_code in ("", "temporarily_unavailable", "upstream_blocked") else auth_code
        return _surface(LAYER_PROVIDER, code, True, resolved, model)
    return _surface(LAYER_AUTH, "auth_permanent", False, resolved, model)


def build_error_surface_from_exception(
    exc: BaseException, provider: str = "", model: str = "", api_key: Any = None,
) -> Optional[dict]:
    """Descriptor for an exception that escaped the turn dispatcher.

    API/transport exceptions go through ``classify_api_error`` (same taxonomy
    as the retry loop); anything else is a gateway-layer failure.
    """
    try:
        message = str(exc) or type(exc).__name__
        if _disk_full(exc):
            return _surface(LAYER_DISK, "disk_full", False, provider, model)
        # A compression-busy defer is its own retryable class, not gateway stream-drop.
        # Catch CompressionSessionBusyError and SessionCompressionInProgressError before they hit generic handlers.
        if isinstance(exc, (CompressionSessionBusyError, _SessionCompressionInProgressError)):
            return _surface(LAYER_STORAGE, "compression_busy", True, provider, model)
        if (auth_err := _auth_error_in_chain(exc)) is not None:
            return _auth_error_surface(auth_err, message, provider, model)
        from hermes_cli.runtime_provider_custom import LocalRuntimeUnavailableError
        if isinstance(exc, LocalRuntimeUnavailableError):  # the local server, whatever route the chat had before
            return _surface(LAYER_ENDPOINT, exc.error_code, exc.retryable, "llamacpp", exc.waiting_model or "")
        api_like = (type(exc).__module__ or "").split(".")[0] in _API_EXC_MODULE_PREFIXES or hasattr(exc, "status_code")
        if not api_like or not isinstance(exc, Exception):
            return _surface(LAYER_GATEWAY, type(exc).__name__, True, provider, model)

        from agent.error_classifier import classify_api_error

        classified = classify_api_error(exc, provider=provider, model=model, api_key=api_key)
        synthetic = {"error": classified.message or message, "failure_reason": classified.reason.value}
        from agent.agent_runtime_helpers import extract_api_error_context
        from agent.credential_pool import _parse_absolute_timestamp

        if (resets_at := _parse_absolute_timestamp(extract_api_error_context(exc).get("reset_at"))) is not None:
            synthetic["failure_resets_at"] = resets_at
        surface = build_error_surface_from_result(synthetic, provider=provider, model=model)
        if surface is not None:
            surface["retryable"] = bool(classified.retryable)
        return surface
    except Exception:  # pragma: no cover — never break the error path
        logger.debug("error_surface: exception classification failed", exc_info=True)
        return None
