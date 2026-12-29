"""Per-request ``model_options`` decoding and agent runtime resolution, lifted from ``platforms/api_server.py``.

Keeps the api_server facade under its frozen line cap (root AGENTS.md god-file
guidance: move code into a topical sibling). ``api_server.py`` re-exports
``_request_service_tier`` and ``_request_reasoning_config`` so existing importers
are unaffected; the helpers those two read stay in the facade and are imported
lazily (call time) to avoid an import cycle.
"""

import logging
import time
from typing import Any, Dict, Optional

from gateway.platforms.api_server_drain import drain_gate
from gateway.platforms.api_server_openai_routes import _response_status
from persistence.conversation.sessions import RuntimeLock, parse_model_config
from persistence.gateway.routing import resume_route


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

    The virtual model (``hermes-agent``) means "gateway default". A bare ``model`` without
    ``provider`` is honored only when ``allow_bare_model`` (generic clients hardcode "gpt-4o";
    OpenAI-compatible handlers pass the ``direct_model_requests`` opt-in, Hermes-native
    endpoints always allow it). An explicit ``provider`` is always honored.
    """
    from gateway.platforms.api_server import _clean_request_string

    if not isinstance(body, dict):
        return {}
    overrides: dict[str, Any] = {}
    provider = _clean_request_string(body.get("provider"))
    if provider:
        overrides["requested_provider"] = provider
    model = _clean_request_string(body.get("model"))
    if model and model != virtual_model and (provider or allow_bare_model):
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
    primary_auth_failure, fallback_primary)`` an agent for this request runs with; shared by
    ``_create_agent`` and admission checks that must judge the same runtime (e.g. audio input)."""
    from gateway.platforms.api_server import _ProviderAuthResolutionError, _clean_request_string
    from gateway.run import _resolve_runtime_agent_kwargs, _resolve_gateway_model
    from agent.primary_auth_fallback import RUNTIME_KEY, failure_for_route, route_snapshot
    from hermes_cli.runtime_provider import _get_model_config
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
            runtime_kwargs = {"provider": _get_model_config().get("provider")}
        else:
            runtime_kwargs = _resolve_runtime_agent_kwargs()
    except RuntimeError as exc:
        raise _ProviderAuthResolutionError(str(exc)) from exc
    # A fallback runtime's own ``model`` overrides config and must not collide with the spread.
    model = runtime_kwargs.pop("model", None) or _resolve_gateway_model()
    notice = runtime_kwargs.pop("_fallback_notice", None)
    resolved_model = model
    primary_auth_failure, resolved_route = runtime_kwargs.pop(RUNTIME_KEY, None), route_snapshot(runtime_kwargs)
    model, session_override, request_model, request_provider = adapter._select_agent_runtime(
        runtime_kwargs, model,
        requested_model=requested_model, requested_provider=requested_provider, route=route,
        session_model=session_model, confirmed_runtime_lock=confirmed_runtime_lock,
        gateway_session_key=gateway_session_key, session_id=session_id,
        require_selected_provider=bool(selected_provider))
    # A route override can replace a resolution-time fallback before the agent is built.
    primary = None
    if notice and (model, route_snapshot(runtime_kwargs)) == (resolved_model, resolved_route):
        config = _get_model_config()
        primary = {"provider": config.get("provider"), "model": _resolve_gateway_model(),
                   "base_url": config.get("base_url"), "api_mode": config.get("api_mode")}
    failure = failure_for_route(primary_auth_failure, resolved_route, runtime_kwargs)
    return model, runtime_kwargs, session_override, request_model, request_provider, failure, primary


def initial_model_config(
    model: Optional[str], *, route_source: str, provider: Optional[str] = None,
    model_options: Any = None, confirmed: bool = False,
) -> Optional[dict[str, Any]]:
    """Store the normalized selection independently of the first accounted model."""
    if not model and not provider:
        return None
    lock = RuntimeLock(model=model, provider=provider, route_source=route_source, confirmed=confirmed,
                       model_options=model_options if isinstance(model_options, dict) else None)
    return {"browser_model_lock": {**lock.as_mapping(), "updated_at": time.time()}}


async def remember_chat_model(adapter: Any, ctx: dict[str, Any], result: Any) -> None:
    """Keep the first accepted chat selection across fallback, including a first-turn fallback."""
    model = ctx.get("initial_model")
    if not model or not isinstance(result, dict) or _response_status(result) != "completed":
        return
    session_id = result.get("session_id") or ctx["session_id"]
    request = ctx["runtime_request"]

    def persist():
        if adapter._session_model_override_for(ctx["gateway_session_key"] or ctx["session_id"]):
            return
        store = adapter._store_beside(adapter._ensure_store())
        row = store.sessions.get(session_id) if store else None
        # A /model switch or a confirmed lock may have arrived while this turn ran.
        if not row or row.model_config.get("model") or row.model_config.get("browser_model_lock"):
            return
        selection = initial_model_config(model, provider=request["requested"].get("provider"),
                                         route_source=request["route_source"])
        # set_runtime_lock also rewrites the billing column, which may rightly name the backup.
        store.sessions.patch_model_config(session_id, selection)

    try:
        await drain_gate(adapter).to_thread(persist)
    except Exception:
        logging.getLogger(__name__).warning("Failed to persist session chat model", exc_info=True)


def fork_model_config(config: dict[str, Any], model: Optional[str], *, is_alias: bool) -> Optional[dict[str, Any]]:
    """Inherit only a standing choice. A confirmed alias must still fail closed if its route disappears."""
    from gateway.platforms.api_server import _coerce_request_bool

    if not model:
        return None
    lock = config.get("browser_model_lock")
    if isinstance(lock, dict) and lock.get("model"):
        return initial_model_config(
            model, provider=lock.get("provider"), route_source=lock.get("route_source") or "",
            model_options=lock.get("model_options"), confirmed=_coerce_request_bool(lock.get("confirmed")))
    # Legacy aliases and explicit /model picks have no Browser lock. A billing model alone is not a pick.
    if is_alias or config.get("model") == model:
        return initial_model_config(model, route_source="model_routes" if is_alias else "raw_request")
    return None


def stored_session_model(session: Any, *, virtual_model: str) -> Optional[str]:
    """Read a standing selection for chat or a fork, excluding turn-scoped billing models (#178431)."""
    if not isinstance(session, dict):
        return None
    config = parse_model_config(session.get("model_config"))
    runtime, lock = config.get("gateway_runtime"), config.get("browser_model_lock")
    # A route alias is the session choice even after a healthy turn stamps its resolved model.
    stored = str(lock.get("model") or "").strip() if isinstance(lock, dict) else ""
    if not stored:
        if isinstance(runtime, dict) and runtime.get("fallback_active"):
            # Without an explicit /model pick, resolve the current profile's primary afresh.
            stored = str(config.get("model") or "").strip()
        else:
            stored, _ = resume_route(config, model=session.get("model"))
    return stored if stored and stored != virtual_model else None
