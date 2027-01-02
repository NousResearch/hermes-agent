"""Per-request model-id and ``model_options`` decoding plus agent runtime resolution, lifted
from ``platforms/api_server.py``.

Keeps the api_server facade under its frozen line cap (root AGENTS.md god-file
guidance: move code into a topical sibling). ``api_server.py`` re-exports
``_request_service_tier`` and ``_request_reasoning_config`` so existing importers
are unaffected; the helpers those two read stay in the facade and are imported
lazily (call time) to avoid an import cycle.
"""

import re
from typing import Any, Dict, Optional

from agent.models_dev import cached_catalog_only


def _names_routable_provider(name: str) -> bool:
    """Whether ``<name>::`` in a model id is provider routing, not part of the model id.

    Upstream catalogs carry their own ``::`` namespaces (Unsloth Desktop's
    ``connection::<id>``), so only a prefix Hermes can route to is split off; anything
    else must reach the provider verbatim (#181556)."""
    key = str(name or "").strip().lower()
    from hermes_cli.left_core_migration import provider_left_core
    from providers import get_provider_profile

    # A provider a left-core plugin supplies but no profile serves yet is still a provider: keeping
    # it explicit lets runtime resolution refuse the missing plugin, instead of the whole id falling
    # through to the default backend.
    if get_provider_profile(key) is not None or provider_left_core(key):
        return True
    # Ids carrying no profile of their own (``openai-api``, ``xai-oauth``) and the configured
    # ``providers:`` / ``custom_providers:`` entries resolve through the full provider chain.
    from hermes_cli.runtime_provider_custom import is_routable_provider

    # That chain asks models.dev, whose miss path downloads the whole catalog for up to 15s.
    # An unknown prefix arrives on the request path (``connection::<id>`` from Unsloth Desktop),
    # so answer from the cache the process already holds and let the network stay out of it.
    with cached_catalog_only():
        return is_routable_provider(name)


def split_provider_prefixed_model(model: str) -> tuple[str, str]:
    """``(provider, model)`` for a ``provider::model`` id, or ``("", model)`` when the prefix is
    not a provider this install can route to: a model id may carry its own ``::``."""
    if "::" in model:
        provider, raw = model.split("::", 1)
        if (re.match(r"^[a-zA-Z0-9_.-]{2,64}$", provider) and raw.strip()
                and _names_routable_provider(provider)):
            return provider, raw.strip()
    return "", model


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


def stored_session_model(adapter: Any, session: Any) -> Optional[str]:
    """The model a session row runs, minus the virtual alias (replaying "hermes-agent" upstream as a provider model
    id 400s) and minus usage accounting's stamp of the default alias on a session that never picked a model."""
    stored = session.get("model") if isinstance(session, dict) else None
    if not stored or stored == adapter._model_name:
        return None
    from gateway.run import _load_gateway_config
    from hermes_cli.model_switch_providers import is_default_alias_model
    saved = adapter._parse_session_model_config(session.get("model_config"))
    picked = {"browser_model_lock", "provider"} & set(saved)  # every API turn writes ``gateway_runtime``
    return None if not picked and is_default_alias_model(_load_gateway_config(), stored) else stored


def resolve_agent_runtime(
    adapter: Any, *, session_id: Optional[str], gateway_session_key: Optional[str], requested_model: Optional[str],
    requested_provider: Optional[str], route: Optional[dict[str, Any]], session_model: Optional[str] = None,
    confirmed_runtime_lock: bool = False,
) -> tuple:
    """The ``(model, runtime_kwargs, session_override, request_model, request_provider,
    primary_auth_failure, resolved_route)`` an agent for this request runs with; shared by
    ``_create_agent`` and admission checks that must judge the same runtime (e.g. audio input)."""
    from gateway.platforms.api_server import _ProviderAuthResolutionError, _clean_request_string
    from gateway.run import _load_gateway_config, _resolve_runtime_agent_kwargs, _resolve_gateway_model
    from hermes_cli.model_switch_providers import default_alias_request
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
            # A model someone chose runs on the configured provider; only the plain default may be an alias.
            chosen = (session_override.get("model") if session_override else
                      session_model or (route_cfg.get("model") if route is not None else requested_model))
            chosen = _clean_request_string(chosen)
            args = (chosen,) if chosen and default_alias_request(_load_gateway_config()) else ()
            runtime_kwargs = _resolve_runtime_agent_kwargs(*args)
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
