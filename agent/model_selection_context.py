"""Context admission checks for a proposed model route, before it is committed."""

from copy import copy
from types import SimpleNamespace

from agent.context_engine.contract import ContextEngine


def _compression_context_pin(cfg):
    from hermes_cli.config import cfg_get
    value = cfg_get(cfg, "auxiliary", "compression", "context_length", default=None)
    try:
        return int(value) if value is not None else None
    except (TypeError, ValueError):
        return None


class _DestinationWindow(ContextEngine):
    """The proposed route's window as an engine the route plan can read: no session, no counters, nothing durable.
    Its zero trigger means the probe only judges the summariser's floor; clamping belongs to the committed route."""

    def __init__(self, context_length):
        self.context_length = context_length
        self.threshold_tokens = 0

    @property
    def name(self):
        return "destination-window"

    def update_from_response(self, usage):
        raise NotImplementedError("a proposed route sends no requests")

    def should_compress(self, prompt_tokens=None):
        return False

    def compress(self, messages, current_tokens=None, focus_topic=None, force=False, memory_context=""):
        raise NotImplementedError("a proposed route compacts nothing")


def admit_destination(candidate, context_length, model_cfg, pin):
    """The window the compressor should hold on *candidate*'s route, or ``ValueError`` when Hermes cannot run in it.

    *candidate* is a throwaway view of the proposed route; its ``_ollama_num_ctx`` is resolved here, as startup
    does. Notices are dropped: the committed route is probed again and reports its own."""
    from agent.agent_init import _enforce_minimum_context
    from agent.agent_init_ollama import _configure_ollama_num_ctx
    from agent.compaction._feasibility import check_compression_model_feasibility
    from agent.process_transport import is_local_server

    candidate._emit_warning = lambda _message: None
    candidate.context_compressor = _DestinationWindow(context_length)
    _configure_ollama_num_ctx(candidate, model_cfg, pin)
    _enforce_minimum_context(candidate)
    num_ctx = candidate._ollama_num_ctx
    if num_ctx and is_local_server(candidate.base_url, candidate.provider):
        # Every request runs at num_ctx, so an inherited summariser gets that window, not the advertised one.
        candidate.context_compressor = _DestinationWindow(num_ctx)
    check_compression_model_feasibility(candidate)
    return min(context_length, num_ctx) if num_ctx else context_length  # startup's clamp: num_ctx never raises it


def admit_live_switch(agent, context_length, custom_providers):
    """``(compressor window, num_ctx)`` for the route *agent* was just pointed at; the live compressor is not touched."""
    from hermes_cli.config import load_config_readonly

    candidate = copy(agent)
    candidate._custom_providers = custom_providers
    candidate.compression_enabled = getattr(agent, "compression_enabled", False)
    window = admit_destination(candidate, context_length, load_config_readonly().get("model"), agent._config_context_length)
    return window, candidate._ollama_num_ctx


def update_switch_compressor(agent, custom_providers, effective_context_length, snapshot) -> None:
    """Point the context compressor at the new model (rolls back the switch on failure)."""
    from agent.agent_runtime_helpers import _restore_switch_snapshot
    from agent.compaction.output_reservation import refresh_compressor_output_reservation
    from agent.model_metadata import get_model_context_length
    if custom_providers is None:  # config was unreadable just now; use the entries the agent already holds
        custom_providers = getattr(agent, "_custom_providers", None)
    # agent.api_key may be a callable (Azure Foundry Entra ID); get_model_context_length's live probes need a string.
    ctx_api_key = agent.api_key if isinstance(agent.api_key, str) else ""
    try:
        new_context_length = get_model_context_length(
            agent.model, base_url=agent.base_url, api_key=ctx_api_key, provider=agent.provider,
            config_context_length=effective_context_length, custom_providers=custom_providers,
        )
        # Rejects before the first compressor write: update_model() also resets counters in the session row.
        new_context_length, agent._ollama_num_ctx = admit_live_switch(agent, new_context_length, custom_providers)
        refresh_compressor_output_reservation(agent)  # update_model() keeps the old route's reservation
        agent.context_compressor.update_model(
            model=agent.model, context_length=new_context_length,
            base_url=agent.base_url,
            api_key=agent.api_key,  # context_compressor forwards to call_llm; callable preserved
            provider=agent.provider,
            api_mode=agent.api_mode,
        )
    except Exception:
        _restore_switch_snapshot(agent, snapshot)
        raise
    # Outside the rollback guard: a probe hiccup must not undo a good switch. Eager, so the aux
    # clamp lands before the first compaction on the new window, not after it (#114707).
    from agent.compaction._feasibility import revalidate_compression_feasibility
    revalidate_compression_feasibility(agent)


def validate_model_selection(result, custom_providers=None):
    """Validate sessionless selections too; a stale default-route pin must not admit another model."""
    from agent.agent_init import config_context_length_for_runtime, _cfg_dict, _cfg_flag
    from agent.model_metadata import get_model_context_length
    from hermes_cli.config import get_compatible_custom_providers, load_config_readonly

    cfg = load_config_readonly()
    if custom_providers is None:
        custom_providers = get_compatible_custom_providers(cfg)
    candidate = SimpleNamespace(
        model=result.new_model, provider=result.target_provider, base_url=result.base_url,
        api_key=result.api_key, api_mode=result.api_mode, quiet_mode=True,
        compression_enabled=_cfg_flag(_cfg_dict(cfg, "compression"), "enabled", True),
        _aux_compression_context_length_config=_compression_context_pin(cfg),
        _custom_providers=custom_providers, _last_feasibility_notice=None, _compression_warning=None,
    )
    candidate._current_main_runtime = lambda: {
        name: getattr(candidate, name) or "" for name in ("model", "provider", "base_url", "api_key", "api_mode")}
    pin = candidate._config_context_length = config_context_length_for_runtime(candidate, cfg)
    key = result.api_key if isinstance(result.api_key, str) else ""
    context = get_model_context_length(
        candidate.model, base_url=candidate.base_url, api_key=key, provider=candidate.provider,
        config_context_length=pin, custom_providers=custom_providers,
    )
    admit_destination(candidate, context, cfg.get("model"), pin)


def admit_switch_result(switch, result):
    """*result* when its context is usable, else the switch pipeline's failure result."""
    try:
        validate_model_selection(result, switch.custom_providers)
    except ValueError as exc:
        return switch.fail(str(exc), new_model=switch.new_model, target_provider=switch.target_provider,
                           provider_label=switch.provider_label)
    return result
