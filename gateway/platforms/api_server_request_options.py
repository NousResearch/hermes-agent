"""Decode API model selections and per-request ``model_options``, then resolve the agent runtime.

Keeps the api_server facade under its frozen line cap (root AGENTS.md god-file
guidance: move code into a topical sibling). ``api_server.py`` re-exports
``_request_service_tier`` and ``_request_reasoning_config`` so existing importers
are unaffected; the helpers those two read stay in the facade and are imported
lazily (call time) to avoid an import cycle.
"""

import re
from typing import Any, Optional


def _clean_runtime_id(value: Any, *, max_len: int = 200) -> str:
    text = "" if value is None else str(value).strip()
    return "" if len(text) > max_len or re.search(r"[\r\n\x00]", text) else text


def _split_provider_prefixed_model(model: str) -> tuple[str, str]:
    """Split a qualified selection while preserving ordinary provider model IDs."""
    text = _clean_runtime_id(model)
    if text.startswith("@"):
        provider, separator, raw = text[1:].partition(":")
    else:
        provider, separator, raw = text.partition("::")
    if separator and re.fullmatch(r"[a-zA-Z0-9_.-]{2,64}", provider) and raw.strip():
        return provider, raw.strip()
    return "", text


def _request_reasoning_config(model_options: Any) -> Optional[dict[str, Any]]:
    """Translate model_options (structured ``reasoning`` or legacy ``reasoning_effort``) into
    AIAgent reasoning_config; unknown effort values are ignored, never raised."""
    if not isinstance(model_options, dict):
        return None
    reasoning = model_options.get("reasoning")
    enabled: Any = None
    effort: Any = None
    if isinstance(reasoning, dict):
        enabled = reasoning.get("enabled")
        effort = reasoning.get("effort")
    effort = model_options.get("reasoning_effort", effort)
    effort_norm = str(effort).strip().lower() if effort is not None else ""
    if enabled is False or effort_norm == "none":
        return {"enabled": False}
    from gateway.platforms.api_server import _REASONING_EFFORTS

    if effort_norm in _REASONING_EFFORTS and effort_norm != "none":
        return {"enabled": True, "effort": effort_norm}
    if enabled is True:
        return {"enabled": True}
    return None


def _request_service_tier(model_options: Any) -> Any:
    """Return a per-request service_tier override or _REQUEST_OPTION_MISSING."""
    from gateway.platforms.api_server import _REQUEST_OPTION_MISSING, _clean_request_string, _coerce_request_bool

    if not isinstance(model_options, dict):
        return _REQUEST_OPTION_MISSING
    if "service_tier" in model_options:
        raw_tier = model_options.get("service_tier")
        return _clean_request_string(raw_tier) if isinstance(raw_tier, str) else raw_tier
    if "fast" in model_options:
        return "priority" if _coerce_request_bool(model_options.get("fast"), default=False) else None
    return _REQUEST_OPTION_MISSING


def _request_agent_overrides(
    body: Any, *, virtual_model: Optional[str] = None, allow_bare_model: bool = True
) -> dict[str, Any]:
    """Extract per-request model/provider/options for _run_agent.

    The virtual model (``hermes-agent``) and ``default`` mean "gateway default". A bare ``model`` without
    ``provider`` is honored only when ``allow_bare_model`` (generic clients hardcode "gpt-4o";
    OpenAI-compatible handlers pass the ``direct_model_requests`` opt-in, Hermes-native
    endpoints always allow it). An explicit ``provider`` is always honored.
    """
    from gateway.platforms.api_server import _clean_request_string

    if not isinstance(body, dict):
        return {}
    overrides: dict[str, Any] = {}
    model = _clean_request_string(body.get("model"))
    prefixed_provider, model = _split_provider_prefixed_model(model or "")
    provider = _clean_request_string(body.get("provider")) or prefixed_provider
    if provider:
        overrides["requested_provider"] = provider
    if model and model not in (virtual_model, "default") and (provider or allow_bare_model):
        overrides["requested_model"] = model
    model_options = body.get("model_options")
    if isinstance(model_options, dict):
        overrides["model_options"] = dict(model_options)
    return overrides


def resolve_agent_runtime(
    adapter: Any, *, session_id: Optional[str], gateway_session_key: Optional[str], requested_model: Optional[str],
    requested_provider: Optional[str], route: Optional[dict[str, Any]], session_model: Optional[str] = None,
    confirmed_runtime_lock: bool = False,
) -> tuple:
    """The ``(model, runtime_kwargs, session_override, request_model, request_provider,
    primary_auth_failure, resolved_route)`` an agent for this request runs with; shared by
    ``_create_agent`` and admission checks that must judge the same runtime (e.g. audio input)."""
    from gateway.platforms.api_server import _ProviderAuthResolutionError, _clean_request_string
    from gateway.run import _resolve_runtime_agent_kwargs, _resolve_gateway_model
    from agent.primary_auth_fallback import RUNTIME_KEY, route_snapshot
    # Choose the credential source before resolving auth: an unrelated default may be unavailable.
    session_override = (None if confirmed_runtime_lock else
                        adapter._session_model_override_for(gateway_session_key or session_id))
    route_cfg = route if isinstance(route, dict) else {}
    selected_provider = (
        _clean_request_string(session_override.get("provider")) if session_override else
        None if session_model and not confirmed_runtime_lock else
        _clean_request_string(requested_provider) or _clean_request_string(route_cfg.get("provider")))
    # RuntimeError is caught ONLY here (sole provider-auth raiser); the typed subclass keeps run_conversation() errors distinct.
    try:
        if selected_provider:
            from hermes_cli.runtime_provider import _get_model_config
            runtime_kwargs = {"provider": _get_model_config().get("provider")}
        else:
            runtime_kwargs = _resolve_runtime_agent_kwargs()
    except RuntimeError as exc:
        raise _ProviderAuthResolutionError(str(exc)) from exc
    # A fallback runtime's own ``model`` overrides config and must not collide with the spread.
    model = runtime_kwargs.pop("model", None) or _resolve_gateway_model()
    runtime_kwargs.pop("_fallback_notice", None)  # raw API surface: the switch is already logged
    primary_auth_failure, resolved_route = runtime_kwargs.pop(RUNTIME_KEY, None), route_snapshot(runtime_kwargs)
    model, session_override, request_model, request_provider = adapter._select_agent_runtime(
        runtime_kwargs, model,
        requested_model=requested_model, requested_provider=requested_provider, route=route,
        session_model=session_model, confirmed_runtime_lock=confirmed_runtime_lock,
        gateway_session_key=gateway_session_key, session_id=session_id,
        require_selected_provider=bool(selected_provider))
    return model, runtime_kwargs, session_override, request_model, request_provider, primary_auth_failure, resolved_route
