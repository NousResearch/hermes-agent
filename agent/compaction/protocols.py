"""Narrow, typed role contracts compaction reads off the objects it is handed.

Compaction runs against hosts it does not own: the agent driving the turn (``PreflightHost``, and
``SessionContextHost`` for the per-session context it carries), the legacy session store bound beside the
compressor (``CompactionStoreHost``) and the surfaces that show progress to the user (``DisplayHost``).
The engine roles (``CooldownEngine``, ``PreparedEngine``, ``AttemptOwner``, ``EngineSizing``) name what the
agent-side code reads off the built-in compressor beyond the ``ContextEngine`` base. Each role is the union of single-capability protocols, so a call
site checks for exactly the one capability it uses, a partial host keeps every capability it does have,
and ty checks the call that follows the check.

Store capabilities are method-only and are judged on the class (``class_provides``), never the instance:
the old ``getattr(type(session_db), name, None)`` probes ignored instance attributes, and a test double's
auto-created attributes still do not count. Agent capabilities are judged on the instance with
``isinstance``, as the ``getattr(agent, name, None)`` probes they replace were.

Importing this module loads only the standard library (and the stdlib-only leaf value types
``CompactionConfig`` and ``CompactionTurnState`` it re-exports), so a process that outlived ``hermes update``
can import it beside any older copy of the modules that use it.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Optional, Protocol, TypeGuard, TypeVar, runtime_checkable

# Leaf value types every Phase 2 lane shares; stdlib-only like this module, re-exported so one import names
# every compaction contract.
from agent.compaction.config import CompactionConfig
from agent.compaction.turn_state import CompactionTurnState, CooldownResend

__all__ = [
    "ActivitySink",
    "AnthropicKeyHolder",
    "ArchiveCompactor",
    "AttemptOwner",
    "CompactionConfig",
    "CompactionStoreHost",
    "CompactionTurnState",
    "CompressionTipReader",
    "ConversationLoader",
    "CooldownClearer",
    "CooldownEngine",
    "CooldownReader",
    "CooldownRecorder",
    "CooldownResend",
    "CooldownRowReader",
    "CooldownRowRestorer",
    "DisplayHost",
    "EngineSizing",
    "LockHolderReader",
    "MainKeyHolder",
    "MessageRoleReader",
    "MessageWatermarkReader",
    "ModelConfigPatcher",
    "ModelConfigReader",
    "NoticeSink",
    "OrphanReopener",
    "PreflightHost",
    "PreparedEngine",
    "PrunedRowRewriter",
    "RewrittenRowReader",
    "RouteBound",
    "SessionBound",
    "SessionContextHost",
    "SessionRowReader",
    "StatusSink",
    "WarningSink",
    "class_provides",
    "live_main_credential",
]

_Role = TypeVar("_Role")


def class_provides(obj: object, role: type[_Role]) -> TypeGuard[_Role]:
    """Whether the class of ``obj`` implements the method-only ``role`` (instance attributes do not count)."""
    return issubclass(type(obj), role)


# --- CompactionStoreHost: the legacy session store, read where no writer interface is bound ----------------


@runtime_checkable
class CooldownRowReader(Protocol):
    def get_compression_failure_cooldown_row(self, session_id: str) -> dict[str, Any]: ...


@runtime_checkable
class CooldownRowRestorer(Protocol):
    def restore_compression_failure_cooldown_row(self, session_id: str, snapshot: dict[str, Any]) -> None: ...


@runtime_checkable
class CooldownRecorder(Protocol):
    def record_compression_failure_cooldown(
        self, session_id: str, cooldown_until: float, error: Optional[str]
    ) -> None: ...


@runtime_checkable
class CooldownClearer(Protocol):
    def clear_compression_failure_cooldown(self, session_id: str) -> None: ...


@runtime_checkable
class SessionRowReader(Protocol):
    def get_session(self, session_id: str) -> Optional[dict[str, Any]]: ...


@runtime_checkable
class OrphanReopener(Protocol):
    def reopen_orphaned_compression_session(self, session_id: str) -> bool: ...


@runtime_checkable
class CompressionTipReader(Protocol):
    def get_compression_tip(self, session_id: str) -> Optional[str]: ...


@runtime_checkable
class ConversationLoader(Protocol):
    def get_messages_as_conversation(self, session_id: str) -> list[dict[str, Any]]: ...


@runtime_checkable
class LockHolderReader(Protocol):
    def get_compression_lock_holder(self, session_id: str) -> Optional[str]: ...


@runtime_checkable
class MessageRoleReader(Protocol):
    def get_message_role(self, session_id: str, message_id: int) -> Optional[str]: ...


@runtime_checkable
class RewrittenRowReader(Protocol):
    def rewritten_held_row_ids(self, session_id: str, messages: list[dict[str, Any]]) -> Any: ...


@runtime_checkable
class CooldownReader(Protocol):
    def get_compression_failure_cooldown(self, session_id: str) -> Optional[dict[str, Any]]: ...


@runtime_checkable
class ModelConfigReader(Protocol):
    def get_session_model_config_value(self, session_id: str, key: str, default: Any = None) -> Any: ...


@runtime_checkable
class ModelConfigPatcher(Protocol):
    def patch_session_model_config(self, session_id: str, patch: dict[str, Any]) -> None: ...


@runtime_checkable
class PrunedRowRewriter(Protocol):
    def rewrite_pruned_rows(self, session_id: str, changes: Any, **kwargs: Any) -> Any: ...


@runtime_checkable
class ArchiveCompactor(Protocol):
    def archive_and_compact(self, session_id: str, compacted_messages: list[dict[str, Any]], **kwargs: Any) -> Any: ...


@runtime_checkable
class MessageWatermarkReader(Protocol):
    def get_active_message_watermark(self, session_id: str) -> int: ...


@runtime_checkable
class CompactionStoreHost(
    CooldownRowReader, CooldownRowRestorer, CooldownRecorder, CooldownClearer, SessionRowReader, OrphanReopener,
    CompressionTipReader, ConversationLoader, LockHolderReader, MessageRoleReader, RewrittenRowReader,
    CooldownReader, ModelConfigReader, ModelConfigPatcher, PrunedRowRewriter, ArchiveCompactor,
    MessageWatermarkReader, Protocol,
):
    """Every session-store call compaction makes when no writer interface is bound."""


# --- DisplayHost: what compaction reports to the user while it runs ------------------------------------------


@runtime_checkable
class ActivitySink(Protocol):
    def _touch_activity(self, desc: str, **kwargs: Any) -> None: ...


@runtime_checkable
class WarningSink(Protocol):
    def _emit_warning(self, message: str) -> None: ...


@runtime_checkable
class StatusSink(Protocol):
    def _emit_status(self, message: str) -> None: ...


@runtime_checkable
class NoticeSink(Protocol):
    """The callbacks and overflow-warning hooks compaction notices go through."""

    status_callback: Any
    event_callback: Any

    def _warn_uncompressed_context_overflow(self, *args: Any, **kwargs: Any) -> Any: ...

    def _clear_context_overflow_warn(self) -> Any: ...


@runtime_checkable
class DisplayHost(ActivitySink, WarningSink, StatusSink, NoticeSink, Protocol):
    """Activity stamps, warnings, status lines and notices compaction emits through the agent."""


# --- PreflightHost: the agent a turn's compaction preflight and recovery read --------------------------------


@runtime_checkable
class SessionBound(Protocol):
    session_id: str
    _session_db: Any


@runtime_checkable
class RouteBound(Protocol):
    """The live main route: where a compaction's own request goes and what it may send."""

    api_mode: str
    base_url: str
    api_key: Any
    client: Any
    tools: Any
    max_tokens: Optional[int]
    runtime_capabilities: Any
    _custom_providers: Any


@runtime_checkable
class MainKeyHolder(Protocol):
    """A host that carries the main route's API key (``AIAgent.api_key``)."""

    api_key: Any


@runtime_checkable
class AnthropicKeyHolder(Protocol):
    """A host on the native Anthropic wire, carrying the key it sends there (``AIAgent._anthropic_api_key``)."""

    _anthropic_api_key: Any


def live_main_credential(host: object, api_mode: str) -> Any:
    """The key ``host``'s main route sends right now: the Anthropic key on ``anthropic_messages`` when it holds one,
    else its ``api_key``; ``None`` for a host with neither (a minimal test or gateway host adopts nothing)."""
    anthropic = host._anthropic_api_key if api_mode == "anthropic_messages" and isinstance(host, AnthropicKeyHolder) \
        else None
    return anthropic or (host.api_key if isinstance(host, MainKeyHolder) else None)


@runtime_checkable
class PreflightHost(SessionBound, RouteBound, Protocol):
    """The route and budget a turn's preflight sizes compaction against."""

    model: str
    provider: str
    platform: Optional[str]
    context_compressor: Any


# --- SessionContextHost: per-session context the agent carries beside the transcript -----------------------


@runtime_checkable
class SessionContextHost(Protocol):
    """Memory, cached prompt and gateway identity compaction reads off the agent when it rebuilds context."""

    _memory_manager: Any
    _memory_store: Any
    _context_engine_session_db: Any
    _gateway_session_key: Optional[str]
    _session_messages: Any
    _cached_system_prompt: Optional[str]
    _persist_user_message_idx: Optional[int]
    _retain_seeded_system_prompt: bool


# --- Engine roles: what the agent-side compaction code reads off the built-in compressor -------------------


@runtime_checkable
class CooldownEngine(Protocol):
    """Summary-failure cooldowns, timeout strikes and the structural no-op backoff of an engine."""

    _consecutive_timeout_failures: int
    _fallback_compression_streak: int

    def get_active_compression_failure_cooldown(self, *, refresh: bool = False) -> Optional[dict[str, Any]]: ...

    def _record_compression_failure_cooldown(self, cooldown_seconds: float, error: Optional[str]) -> None: ...

    def _clear_compression_failure_cooldown(self) -> None: ...

    def lift_structural_backoff_if_grown(self, n_messages: int) -> None: ...

    def record_timeout_failure(self, error: str, failure_kind: str = "timeout") -> None: ...

    def _record_structural_no_op(self, reason: str, n_messages: int = 0) -> None: ...

    def _automatic_compression_blocked(self, *, ignore_cooldown: bool = False) -> bool: ...

    def _compression_block_reason(self, *, ignore_cooldown: bool = False) -> Optional[str]: ...


@runtime_checkable
class PreparedEngine(Protocol):
    """An engine that can plan a compaction window ahead of the turn that needs it."""

    prepared_compaction: Any
    _refill_watch: Any

    def _plan_compaction_window(self, messages: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], int, int, int]: ...

    def _user_leading_tail_cut(self, messages: list[dict[str, Any]], compress_start: int, compress_end: int) -> int: ...

    def adopt_main_credential(self, agent: Any) -> None: ...


@runtime_checkable
class AttemptOwner(Protocol):
    """The attempt generation, serial lock and cancel hook one compaction attempt owns on its engine."""

    _compression_attempt_generation: int
    _compression_attempt_serial_lock: Any
    _compression_working_attempt_generation: Optional[int]
    _compression_cancelled_check: Any
    _compression_cancelled_check_owner: Optional[int]
    # (generation, error, failure_kind) of the strike counted for a timed-out attempt's stall; see _stall_record.py.
    _compression_stall_timeout_record: Optional[tuple[int, str, str]]
    _persistence: Any
    _session_db: Any
    _session_id: str

    def bind_session_state(self, session_db: Any = None, session_id: str = "", *, persistence: Any = None) -> None: ...


@runtime_checkable
class EngineSizing(Protocol):
    """The knobs that size an engine's trigger, tail and summary, and the one call that reapplies them."""

    _resolved_context_length: Optional[int]
    _threshold_tokens: Optional[int]
    _config_context_length: Optional[int]
    _aux_context_ceiling: Optional[int]
    threshold_tokens_cap: Optional[int]
    summary_model: str
    summary_target_ratio: float
    tail_mode: str
    max_tokens: Optional[int]
    abort_on_summary_failure: bool
    proactive_prune_min_result_chars: int
    last_real_prompt_tokens: int
    last_compression_rough_tokens: int

    def _effective_threshold_cap(self, context_length: int) -> Optional[int]: ...

    def maybe_seed_preflight_display_tokens(self, preflight_tokens: int) -> None: ...

    def snapshot_preflight_display_tokens(self) -> int: ...

    def would_proactively_prune(self, current_tokens: Optional[int] = None) -> bool: ...

    def apply_config(
        self, *, threshold_percent: float = 0.50, model_thresholds: Optional[Mapping[str, float]] = None,
        threshold_tokens_cap: Any = None, summary_target_ratio: float = 0.20, protect_last_n: int = 20,
        min_tail_user_messages: int = 1, proactive_prune_tokens: int = 0,
        proactive_prune_min_result_chars: int = 8000, proactive_prune_min_reclaim_tokens: int = 4096,
        tail_mode: str = "lean",
    ) -> None: ...
