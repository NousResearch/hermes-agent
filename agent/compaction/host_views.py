"""Typed reads of the agent attributes compaction's downstream facts are built from.

``ContextSnapshot``, ``RouteCompactionPlan`` and ``CompactionOutcome`` are built from a live agent: its
route (model, provider, base URL, API mode, platform), its engine, its compaction flags and the usage
anchors of its current turn. Those used to be read with ``getattr(agent, name, default)``, each site
repeating its own default (``_memory_enabled`` defaulted to ``True`` in one place and ``False`` in
another). Here each attribute is one single-capability ``Protocol`` judged on the instance, so a
partial host keeps every attribute it does carry, ty checks the read that follows, and the defaults
are ``CompactionConfig``'s, stated once.

``compaction_config_of`` reads the ``CompactionConfig`` an agent carries (``AIAgent.compaction_config``, which
``CompactionHostDefaults`` derives from the live flag attributes on every read, so a config reload, ``/model``
or a TUI live reload that rewrites one flag is seen at once). A host without one (a gateway or TUI owner, a
test double) gets the same assembly here (``assemble_compaction_config``): an invalid value is refused field by
field rather than taking the whole config with it.

Importing this module loads only the standard library and the stdlib-only ``agent.compaction.config``.
"""

from __future__ import annotations

from typing import Any, Callable, Optional, Protocol, runtime_checkable

from agent.compaction.config import CompactionConfig

__all__ = [
    "abort_on_summary_failure", "agent_api_mode", "agent_base_url", "agent_engine", "agent_model", "agent_platform",
    "agent_provider", "agent_session_db", "agent_session_id", "agent_tools", "assemble_compaction_config",
    "compaction_attempt_id",
    "compaction_config_of", "context_default", "current_response_anchor", "effective_threshold_cap",
    "engine_threshold_percent", "inflight_turn_session_id", "last_real_prompt_tokens", "last_savings_pct",
    "memory_store", "policy_snapshot", "prompt_cache_event", "summary_model", "summary_target_ratio", "turn_base_usage_anchor",
    "usage_anchor",
]


# --- route -------------------------------------------------------------------------------------------------

@runtime_checkable
class EngineHolder(Protocol):
    context_compressor: Any


@runtime_checkable
class SessionIdBound(Protocol):
    session_id: Optional[str]


@runtime_checkable
class SessionDbBound(Protocol):
    _session_db: Any


@runtime_checkable
class ModelBound(Protocol):
    model: Optional[str]


@runtime_checkable
class ProviderBound(Protocol):
    provider: Optional[str]


@runtime_checkable
class RequestedProviderBound(Protocol):
    requested_provider: Optional[str]


@runtime_checkable
class BaseUrlBound(Protocol):
    base_url: Optional[str]


@runtime_checkable
class ApiModeBound(Protocol):
    api_mode: Optional[str]


@runtime_checkable
class PlatformBound(Protocol):
    platform: Optional[str]


@runtime_checkable
class ToolsBound(Protocol):
    tools: Any


@runtime_checkable
class MemoryStoreBound(Protocol):
    _memory_store: Any


def _text(value: Any) -> str:
    return value if isinstance(value, str) else ""


def agent_engine(agent: Any) -> Any:
    """The agent's context engine, or ``None``."""
    return agent.context_compressor if isinstance(agent, EngineHolder) else None


def agent_session_id(agent: Any) -> Optional[str]:
    value = agent.session_id if isinstance(agent, SessionIdBound) else None
    return value if isinstance(value, str) and value else None


def agent_session_db(agent: Any) -> Any:
    return agent._session_db if isinstance(agent, SessionDbBound) else None


def agent_model(agent: Any) -> str:
    return _text(agent.model) if isinstance(agent, ModelBound) else ""


def agent_provider(agent: Any) -> str:
    return _text(agent.provider) if isinstance(agent, ProviderBound) else ""


def agent_base_url(agent: Any) -> str:
    return _text(agent.base_url) if isinstance(agent, BaseUrlBound) else ""


def agent_api_mode(agent: Any) -> str:
    return _text(agent.api_mode) if isinstance(agent, ApiModeBound) else ""


def agent_platform(agent: Any) -> Optional[str]:
    value = agent.platform if isinstance(agent, PlatformBound) else None
    return value if isinstance(value, str) else None


def agent_tools(agent: Any) -> list[Any]:
    tools = agent.tools if isinstance(agent, ToolsBound) else None
    return list(tools) if isinstance(tools, (list, tuple)) else []


def memory_store(agent: Any) -> Any:
    return agent._memory_store if isinstance(agent, MemoryStoreBound) else None


@runtime_checkable
class PromptCacheClockBound(Protocol):
    _prompt_cache_clock: Any


def prompt_cache_event(agent: Any) -> Any:
    """The live route's last prompt-cache event (``agent.prompt_cache_clock`` owns it), or ``None`` before one."""
    return agent._prompt_cache_clock if isinstance(agent, PromptCacheClockBound) else None


# --- compaction flags -> CompactionConfig ----------------------------------------------------------------

@runtime_checkable
class ConfigHolder(Protocol):
    compaction_config: CompactionConfig


@runtime_checkable
class CompressionEnabledFlag(Protocol):
    compression_enabled: bool


@runtime_checkable
class InPlaceFlag(Protocol):
    compression_in_place: bool


@runtime_checkable
class CheckpointRequiredFlag(Protocol):
    compression_checkpoint_required: bool


@runtime_checkable
class MaxAttemptsFlag(Protocol):
    max_compression_attempts: int


@runtime_checkable
class IdleCompactFlag(Protocol):
    compression_idle_compact_after_seconds: int


@runtime_checkable
class NativeCompactionFlag(Protocol):
    codex_responses_native_compaction: Any


@runtime_checkable
class NativeThresholdFlag(Protocol):
    codex_responses_compact_threshold: Optional[int]


@runtime_checkable
class AppServerAutoFlag(Protocol):
    codex_app_server_auto_compaction: str


@runtime_checkable
class LockRefreshFlag(Protocol):
    _compression_lock_refresh_interval: Optional[float]


@runtime_checkable
class HeartbeatFlag(Protocol):
    _compression_activity_heartbeat_interval: float


@runtime_checkable
class AuxContextFlag(Protocol):
    _aux_compression_context_length_config: Optional[int]


@runtime_checkable
class PersistDisabledFlag(Protocol):
    _persist_disabled: bool


@runtime_checkable
class MemoryEnabledFlag(Protocol):
    _memory_enabled: bool


@runtime_checkable
class UserProfileEnabledFlag(Protocol):
    _user_profile_enabled: bool


@runtime_checkable
class ContextPinBound(Protocol):
    _config_context_length: Optional[int]


@runtime_checkable
class DelegateDepthBound(Protocol):
    _delegate_depth: int


def _legacy_flags(agent: Any) -> dict[str, Any]:
    """Every ``CompactionConfig`` field the agent carries, keyed by field name (``agent_init`` installs each on
    the attribute its protocol names)."""
    flags: dict[str, Any] = {}
    if isinstance(agent, CompressionEnabledFlag):
        flags["compression_enabled"] = agent.compression_enabled
    if isinstance(agent, InPlaceFlag):
        flags["compression_in_place"] = agent.compression_in_place
    if isinstance(agent, CheckpointRequiredFlag):
        flags["compression_checkpoint_required"] = agent.compression_checkpoint_required
    if isinstance(agent, MaxAttemptsFlag):
        flags["max_compression_attempts"] = agent.max_compression_attempts
    if isinstance(agent, IdleCompactFlag):
        flags["compression_idle_compact_after_seconds"] = agent.compression_idle_compact_after_seconds
    if isinstance(agent, NativeCompactionFlag):
        flags["codex_responses_native_compaction"] = agent.codex_responses_native_compaction
    if isinstance(agent, NativeThresholdFlag):
        flags["codex_responses_compact_threshold"] = agent.codex_responses_compact_threshold
    if isinstance(agent, AppServerAutoFlag):
        flags["codex_app_server_auto_compaction"] = agent.codex_app_server_auto_compaction
    if isinstance(agent, LockRefreshFlag):
        flags["compression_lock_refresh_interval"] = agent._compression_lock_refresh_interval
    if isinstance(agent, HeartbeatFlag):
        flags["compression_activity_heartbeat_interval"] = agent._compression_activity_heartbeat_interval
    if isinstance(agent, AuxContextFlag):
        flags["aux_compression_context_length_config"] = agent._aux_compression_context_length_config
    if isinstance(agent, PersistDisabledFlag):
        flags["persist_disabled"] = agent._persist_disabled
    if isinstance(agent, MemoryEnabledFlag):
        flags["memory_enabled"] = agent._memory_enabled
    if isinstance(agent, UserProfileEnabledFlag):
        flags["user_profile_enabled"] = agent._user_profile_enabled
    if isinstance(agent, ContextPinBound):
        flags["config_context_length"] = agent._config_context_length
    if isinstance(agent, DelegateDepthBound):
        flags["delegate_depth"] = agent._delegate_depth
    return flags


def assemble_compaction_config(agent: Any) -> CompactionConfig:
    """A ``CompactionConfig`` built from the flag attributes ``agent`` carries right now. A flag the agent lacks,
    or holds a value the config refuses, keeps the config's default; the other flags still apply."""
    flags = _legacy_flags(agent)
    try:
        return CompactionConfig(**flags)
    except (TypeError, ValueError):
        pass
    config = CompactionConfig()
    for name, value in flags.items():
        try:
            config = config.replace(**{name: value})
        except (TypeError, ValueError):
            continue
    return config


def compaction_config_of(agent: Any) -> CompactionConfig:
    """The agent's ``CompactionConfig``: the one it carries (``AIAgent.compaction_config``), else one assembled
    from whatever flag attributes the host has."""
    if isinstance(agent, ConfigHolder):
        held = agent.compaction_config
        if isinstance(held, CompactionConfig):
            return held
    return assemble_compaction_config(agent)


# --- turn state -------------------------------------------------------------------------------------------

@runtime_checkable
class InflightTurnBound(Protocol):
    _inflight_turn_session_id: Optional[str]


@runtime_checkable
class UsageAnchorBound(Protocol):
    _usage_anchor: Any


@runtime_checkable
class TurnBaseAnchorBound(Protocol):
    _turn_base_usage_anchor: Any


@runtime_checkable
class ResponseAnchorBound(Protocol):
    _current_response_anchor: Any


@runtime_checkable
class AttemptIdBound(Protocol):
    _compression_attempt_id: Optional[str]


def inflight_turn_session_id(agent: Any) -> Optional[str]:
    """The session the agent's current turn started in; ``None`` outside a turn."""
    value = agent._inflight_turn_session_id if isinstance(agent, InflightTurnBound) else None
    return value if isinstance(value, str) and value else None


def usage_anchor(agent: Any) -> Any:
    return agent._usage_anchor if isinstance(agent, UsageAnchorBound) else None


def turn_base_usage_anchor(agent: Any) -> Any:
    return agent._turn_base_usage_anchor if isinstance(agent, TurnBaseAnchorBound) else None


def current_response_anchor(agent: Any) -> Any:
    return agent._current_response_anchor if isinstance(agent, ResponseAnchorBound) else None


def compaction_attempt_id(agent: Any) -> Optional[str]:
    value = agent._compression_attempt_id if isinstance(agent, AttemptIdBound) else None
    return value if isinstance(value, str) and value else None


# --- engine knobs beyond the ContextEngine base -------------------------------------------------------------
# The built-in compressor publishes these; a plugin engine may publish any of them (a hosted proxy forwards
# what its plugin has). Each is judged on its own, so an engine publishing one keeps it.

@runtime_checkable
class PolicySnapshotBound(Protocol):
    policy: Any


@runtime_checkable
class SummaryRatioKnob(Protocol):
    summary_target_ratio: float


@runtime_checkable
class SummaryModelKnob(Protocol):
    summary_model: Optional[str]


@runtime_checkable
class AbortOnFailureKnob(Protocol):
    abort_on_summary_failure: bool


@runtime_checkable
class ThresholdPercentKnob(Protocol):
    threshold_percent: float


@runtime_checkable
class ThresholdCapKnob(Protocol):
    def _effective_threshold_cap(self, context_length: int) -> Optional[int]: ...


@runtime_checkable
class RealUsageLedger(Protocol):
    last_real_prompt_tokens: Any


@runtime_checkable
class SavingsLedger(Protocol):
    _last_compression_savings_pct: Any


@runtime_checkable
class ContextDefaultBound(Protocol):
    _context_default: Any


def context_default(engine: Any) -> Any:
    """``(model, base_url, defaulted window | None)`` the built-in compressor recorded when it resolved its
    window; ``None`` for an engine that keeps no such record (the caller checks the shape)."""
    return engine._context_default if isinstance(engine, ContextDefaultBound) else None


def _number(value: Any) -> Optional[float]:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value != value or value in (
            float("inf"), float("-inf")):
        return None
    return float(value)


def _hosted(engine: Any) -> bool:
    """A plugin engine served from the plugin host (``PluginHost._object_proxy``): its public fields are
    forwarded dynamically, so a runtime ``Protocol`` check (static attribute lookup) cannot see them."""
    return "__hermes_plugin_host_ref__" in vars(type(engine))


def _public_knob(engine: Any, role: type, read: Callable[[Any], Any]) -> Any:
    """``read(engine)`` when the engine carries the public field ``role`` declares, else ``None``. A hosted
    engine is asked directly: its proxy raises ``AttributeError`` for a field the plugin lacks."""
    if isinstance(engine, role):
        return read(engine)
    if not _hosted(engine):
        return None
    try:
        return read(engine)
    except AttributeError:
        return None


def policy_snapshot(engine: Any) -> Any:
    """The engine's own ``CompactionPolicy`` snapshot (the caller checks the type), or ``None``."""
    return _public_knob(engine, PolicySnapshotBound, lambda e: e.policy)


def summary_target_ratio(engine: Any) -> Optional[float]:
    return _number(_public_knob(engine, SummaryRatioKnob, lambda e: e.summary_target_ratio))


def summary_model(engine: Any) -> Optional[str]:
    value = _public_knob(engine, SummaryModelKnob, lambda e: e.summary_model)
    return value if isinstance(value, str) and value else None


def abort_on_summary_failure(engine: Any) -> bool:
    return _public_knob(engine, AbortOnFailureKnob, lambda e: e.abort_on_summary_failure) is True


def engine_threshold_percent(engine: Any) -> float:
    """The engine's effective trigger ratio (the built-in compressor's after model overrides and the
    small-window floor); ``0.0`` when it reports none."""
    value = _number(_public_knob(engine, ThresholdPercentKnob, lambda e: e.threshold_percent))
    return value if value is not None and value > 0 else 0.0


def effective_threshold_cap(engine: Any, context_length: int) -> Optional[int]:
    """The engine's configured token cap clamped to *context_length*; ``None`` without one."""
    if not isinstance(engine, ThresholdCapKnob) or context_length <= 0:
        return None
    try:
        cap = engine._effective_threshold_cap(context_length)
    except Exception:  # health: allow BLE001 -- a hosted proxy's host error must not fail a status read
        return None
    return cap if isinstance(cap, int) and not isinstance(cap, bool) and cap > 0 else None


def last_real_prompt_tokens(engine: Any) -> Optional[float]:
    """The provider-reported prompt of the last response (the built-in ledger); ``None`` for an engine
    that keeps no such ledger, which then owns its occupancy figure."""
    return _number(_public_knob(engine, RealUsageLedger, lambda e: e.last_real_prompt_tokens))


def last_savings_pct(engine: Any) -> Optional[float]:
    return _number(engine._last_compression_savings_pct) if isinstance(engine, SavingsLedger) else None