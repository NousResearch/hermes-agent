"""Abstract base class for pluggable context engines.

A context engine decides when/how conversation context is compacted near the token
limit, tracks usage, and may expose tools. ContextCompressor is the default;
``context.engine`` selects a plugin (``plugins/context_engine/<name>/``); one is active.
Lifecycle: on_session_start() -> per API response update_from_response() -> per turn
should_compress() / compress() -> on_session_end() at real session boundaries only
(CLI exit, /reset, gateway expiry), never per-turn.
"""

import copy
import json
from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from itertools import takewhile
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, ClassVar, Optional, TypeAlias

from agent.compaction.stubs import elide_middle
from agent.message_metadata import without_persistence_fields
from agent.redact import redact_sensitive_text

if TYPE_CHECKING:
    from agent.compaction.session import CompactionSession


MEMORY_CONTEXT_MAX_CHARS = 6_000
"""Longest memory context `sanitize_memory_context` returns whole. Longer text loses its middle."""
_MEMORY_CONTEXT_HEAD_CHARS = 4_000
_MEMORY_CONTEXT_TAIL_CHARS = 1_500


def sanitize_memory_context(memory_context: str) -> str:
    """Prepare provider context for a context-engine/LLM egress boundary."""
    sanitized = redact_sensitive_text(memory_context.strip(), force=True, redact_url_credentials=True)
    if len(sanitized) <= MEMORY_CONTEXT_MAX_CHARS:
        return sanitized
    return elide_middle(sanitized, _MEMORY_CONTEXT_HEAD_CHARS, _MEMORY_CONTEXT_TAIL_CHARS)


# Roles a selection may add after the system prompt, with the field the provider requires on them.
_SELECTION_REQUIRED_FIELDS: dict[str, str | None] = {
    "user": None, "assistant": None, "developer": None, "tool": "tool_call_id", "function": "name",
}


def is_valid_context_selection(selected: Any, request_messages: list[dict[str, Any]]) -> bool:
    """Whether a ``ContextEngine.select_context()`` result may replace ``request_messages``.

    It must be a NON-EMPTY list of dicts (``all([])`` is ``True``, so a ``[]`` from a buggy engine would
    otherwise replace the request), keep the leading system messages unchanged and add no others (the
    system prompt is byte-stable for the life of a conversation), and use known roles with the field each
    one requires. Message order and tool-call pairing stay with the request sanitizers that run later."""
    if not (isinstance(selected, list) and selected and all(isinstance(m, dict) for m in selected)):
        return False
    system_prefix = list(takewhile(lambda m: m.get("role") == "system", request_messages))
    kept = selected[:len(system_prefix)]
    if [without_persistence_fields(m) for m in kept] != [without_persistence_fields(m) for m in system_prefix]:
        return False
    for message in selected[len(system_prefix):]:
        role = message.get("role")
        if not isinstance(role, str) or role not in _SELECTION_REQUIRED_FIELDS:
            return False
        required_field = _SELECTION_REQUIRED_FIELDS[role]
        if required_field is not None:
            value = message.get(required_field)
            if not isinstance(value, str) or not value.strip():
                return False
    return True


class CompactionProgressText(str):
    """A status line its producer marks as compaction in progress (the lifecycle status kind stays).

    Gateways re-tag only these as ``kind="compacting"``: a warning that merely mentions compression
    is not progress, and an engine may reword the progress lines. Like ``DiagnosticText``, the mark
    lives on the object, so classify before ``str()``/``strip()``/formatting drop it.
    """


def automatic_compaction_status_message(
    engine: Any, *, phase: str, default_message: str, **context: Any
) -> CompactionProgressText | None:
    """Host-visible status for an automatic compaction event; ``None`` = emit nothing.

    Engines suppress via ``emit_automatic_compaction_status = False`` or
    customize via ``get_automatic_compaction_status_message(...)``.
    """
    if not getattr(engine, "emit_automatic_compaction_status", True):
        return None
    formatter = getattr(engine, "get_automatic_compaction_status_message", None)
    message = formatter(phase=phase, default_message=default_message, **context) if callable(formatter) else default_message
    if message is None:
        return None
    text = str(message).strip()
    return CompactionProgressText(text) if text else None


class OwnerRole(StrEnum):
    """What the agent served by an engine instance is doing."""

    PRIMARY = "primary"
    SUBAGENT = "subagent"
    BACKGROUND_REVIEW = "background_review"


@dataclass(frozen=True, slots=True)
class ContextOwner:
    """The agent an engine instance serves, as the host sees it at the moment of the read."""

    session_id: str
    parent_session_id: str | None
    role: OwnerRole
    delegate_depth: int


SnapshotValue: TypeAlias = str | int | float | bool | None | tuple["SnapshotValue", ...] | Mapping[str, "SnapshotValue"]
"""A read-only JSON value in a snapshot."""
MessageView: TypeAlias = Mapping[str, SnapshotValue]
"""A read-only copy of one message."""


def _freeze(value: object) -> SnapshotValue:
    if isinstance(value, Mapping):
        return row_snapshot({k: v for k, v in value.items() if isinstance(k, str)})
    if isinstance(value, (list, tuple)):
        return tuple(_freeze(item) for item in value)
    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    return None


def row_snapshot(row: Mapping[str, object]) -> MessageView:
    return MappingProxyType({key: _freeze(value) for key, value in row.items()})


def message_snapshot(messages: Sequence[Mapping[str, object]]) -> tuple[MessageView, ...]:
    """Detach JSON message data. Opaque runtime objects have no representation in a snapshot."""
    return tuple(row_snapshot(message) for message in messages)


@dataclass(frozen=True, slots=True)
class TurnSnapshot:
    """A finalized turn: its messages, usage and how it ended."""

    messages: tuple[MessageView, ...]
    usage: MessageView | None
    turn_id: str | None = None
    task_id: str | None = None
    api_call_count: int = 0
    interrupted: bool = False
    failed: bool = False
    turn_exit_reason: str | None = None


@dataclass(frozen=True, slots=True)
class CompactionStarted:
    """The host is about to call ``compress()`` with ``messages`` for one compaction attempt."""

    attempt_id: str
    owner: ContextOwner
    trigger: str
    messages: tuple[MessageView, ...]
    approx_tokens: int | None
    focus_topic: str | None


@dataclass(frozen=True, slots=True)
class CompactionEnded:
    """Whether the host kept the rows ``compress()`` returned for ``started`` as ``session_id``'s history."""

    started: CompactionStarted
    committed: bool
    session_id: str


@dataclass(frozen=True, slots=True)
class StockCounts:
    prompt: int
    completion: int
    total: int
    compressions: int


@dataclass(frozen=True, slots=True)
class StockOperations:
    open: Callable[[], tuple[int, int, float, int, StockCounts]]
    should_compress: Callable[[int, int | None], bool]
    update: Callable[[int, dict[str, object]], StockCounts]
    compress: Callable[[int, list[dict[str, object]], int | None, str | None, bool, str],
                       tuple[list[dict[str, object]], StockCounts]]


@dataclass(frozen=True, slots=True)
class EngineHost:
    """The local factory and the isolated operations are mutually exclusive."""

    _owner: Callable[[], ContextOwner]
    _local: Callable[[], "ContextEngine"] | None
    _remote: StockOperations | None

    def owner(self) -> ContextOwner:
        """Return the agent this engine serves now."""
        current = self._owner()
        return ContextOwner(current.session_id, current.parent_session_id, OwnerRole(current.role), current.delegate_depth)

    def stock_compressor(self) -> "ContextEngine":
        """Return Hermes' built-in compressor to delegate to. Raises `RuntimeError` when none is bound."""
        if self._local is not None:
            return self._local()
        if self._remote is None:
            raise RuntimeError("No stock compressor is bound")
        return _HostedStock(self._remote)


class ContextEngine(ABC):
    """Base class all context engines must implement."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Short identifier (e.g. 'compressor', 'lcm')."""

    # Token state: engines MUST maintain these; run_agent.py reads them directly.
    last_prompt_tokens: int = 0
    last_completion_tokens: int = 0
    last_total_tokens: int = 0
    threshold_tokens: int = 0
    context_length: int = 0
    compression_count: int = 0
    # Host-owned: armed after a completed compaction and consumed by the host on the next accepted response,
    # so turn gates wait for a real reading. Engines may read it but need not maintain it.
    awaiting_real_usage_after_compression: bool = False
    # Compaction parameters (read by run_agent.py for preflight). protect_first_n counts
    # non-system head messages kept verbatim IN ADDITION to the always-protected system
    # prompt (3 keeps the historical head shape).
    # These control the preflight compression check. Subclasses may override via __init__ or property;
    # defaults are sensible for most engines. See #13754.
    threshold_percent: float = 0.75
    protect_first_n: int = 3
    protect_last_n: int = 6
    # False keeps successful automatic compaction passes silent (routine background
    # maintenance); warnings, errors and manual /compress still surface.
    emit_automatic_compaction_status: bool = True

    @abstractmethod
    def update_from_response(self, usage: dict[str, Any]) -> None:
        """Update tracked token usage after every LLM call.

        ``prompt_tokens``/``completion_tokens``/``total_tokens`` are always present; the
        canonical buckets (``input_tokens``, ``output_tokens``, ``cache_read_tokens``,
        ``cache_write_tokens``, ``reasoning_tokens``) are optional on older hosts.
        """

    @abstractmethod
    def should_compress(self, prompt_tokens: int | None = None) -> bool:
        """Return True if compaction should fire this turn."""

    def should_compress_info(self, prompt_tokens: int | None = None) -> tuple[bool, str | None]:
        """Return ``(should_compress, reason)``.

        Engines with block reasons (summary-LLM cooldown, anti-thrashing guard) override
        this so callers can warn instead of silently skipping; the default keeps plugin
        engines from raising AttributeError.
        """
        return self.should_compress(prompt_tokens), None

    @abstractmethod
    def compress(
        self, messages: list[dict[str, Any]], current_tokens: Optional[int] = None,
        focus_topic: Optional[str] = None, force: bool = False, memory_context: str = "",
    ) -> list[dict[str, Any]]:
        """Compact ``messages`` into a valid OpenAI-format list that fits the budget.

        ``focus_topic`` comes from manual ``/compress <focus>`` (prioritise that topic);
        ``force`` asks to bypass an engine-owned cooldown; ``memory_context`` is provider
        text for the handoff prompt. Older engines may omit optional parameters — the
        host filters them by signature.
        """

    def prune_tool_results_only(
        self, messages: list[dict[str, Any]], current_tokens: int | None = None, *, cold_cache: bool = False,
        turn_start: int | None = None,
    ) -> tuple[list[dict[str, Any]], int]:
        """Deterministically trim old tool-result payloads without an LLM call.

        Runs on a low, cost-oriented trigger independent of ``should_compress`` so
        large-window engines reclaim re-sent tool output long before full compaction.
        ``cold_cache`` says the provider prompt cache already expired, so a rewrite costs
        no cache break; ``turn_start`` indexes the user row of the turn in progress, whose
        results must stay whole. The host passes each only to engines whose signature accepts it.
        Returns ``(messages, n_pruned)``; the default no-op keeps older engines safe.
        """
        return messages, 0

    def select_context(
        self, request_messages: list[dict[str, Any]], *, conversation_messages: list[dict[str, Any]] | None = None,
        incoming_message: dict[str, Any] | None = None, budget_tokens: int = 0,
    ) -> list[dict[str, Any]] | None:
        """Optionally *select* (replace) the context for THIS request, pre-generation.

        Runs on every provider request (also retries), independent of
        ``should_compress()``: ``compress()`` shrinks over-long context, this swaps in a
        different one (retrieval, topic routing, branch switching). Return ``None`` to
        leave the request unchanged. A replacement keeps the leading system messages
        as they are and adds no others; the host ignores one that does not
        (``is_valid_context_selection``). The returned list is request-only — it MUST NOT be
        treated as persisted transcript state (session DB history is untouched); unlike
        ``pre_llm_call`` it may replace the list. The host runs it before prompt
        cache-control and every request sanitizer, so a malformed replacement never
        reaches the provider and the default no-op keeps the request byte-identical;
        an engine that replaces the list changes its own cache prefix (breakpoints are
        re-derived on the selected list). ``request_messages`` is the assembled request
        (system prompt + history + ephemeral prefill), as a copy; ``conversation_messages`` is the
        persisted history for reference only (do not mutate); ``budget_tokens`` is the
        model's context length or 0 if unknown.
        """
        return None

    def on_turn_complete(self, messages: list[dict[str, Any]], usage: dict[str, Any] | None = None, **kwargs: Any) -> None:
        """Observe a finished turn (complement of ``select_context()``) to index/update
        routing state for the next request.

        Best-effort, not guaranteed: fires from the normal finalization seam only; some
        abnormal early returns (content-policy block, provider terminal failure) skip it.
        ``messages`` is a read-only shallow copy (return value ignored; never rely on
        transcript mutation). ``usage`` has the ``update_from_response`` shape and is
        ``None`` when no provider response was reached (interrupt). ``kwargs`` may include
        ``turn_id``, ``task_id``, ``api_call_count``, ``interrupted``, ``failed``, ``turn_exit_reason``.
        """
        return

    def should_compress_preflight(self, messages: list[dict[str, Any]]) -> bool:
        """Cheap rough check before the API call (no real token count yet); default skips."""
        return False

    def should_defer_preflight_to_real_usage(self, rough_tokens: int) -> bool:
        """True when preflight should trust recent real usage over the noisy rough
        estimate (avoids re-compacting after a compressed request already fit)."""
        return False

    def get_automatic_compaction_status_message(
        self, *, phase: str, default_message: str, **context: Any,
    ) -> str | None:
        """User-visible status for automatic compaction, or ``None`` to suppress it.

        ``phase`` is the host call site (``"preflight"`` / ``"compress"``); ``context``
        carries best-effort ``approx_tokens`` / ``threshold_tokens``. Warnings, errors
        and manual ``/compress`` are not governed by this hook.
        """
        return default_message if self.emit_automatic_compaction_status else None

    def has_content_to_compress(self, messages: list[dict[str, Any]]) -> bool:
        """Preflight guard for gateway ``/compress``: False reports "nothing to
        compress yet" without an LLM call (e.g. transcript entirely protected)."""
        return True

    def bind_host(self, host: EngineHost) -> None:
        """Receive the owning agent's host handles once, after construction and before ``on_session_start``.

        ``host.owner()`` reads the agent now; its lineage and role can change after construction, so read it
        when needed. ``host.stock_compressor()`` builds a new built-in compressor configured from
        ``compression.*`` for the agent's current model, for engines that delegate to the built-in compaction.
        """

    def on_turn_snapshot(self, turn: TurnSnapshot) -> None:
        """Observe a finalized turn without holding references into live history."""

    def on_compaction_started(self, event: CompactionStarted) -> None:
        """The host is about to call ``compress()``; one ``on_compaction_ended`` follows for the same attempt."""

    def on_compaction_ended(self, event: CompactionEnded) -> None:
        """The attempt's outcome. A manual ``/compress`` whose host commits its own transaction ends
        when that transaction commits or rolls back."""

    def on_session_start(self, session_id: str, **kwargs) -> None:
        """Session begins: load persisted state. kwargs may include hermes_home, platform, model."""

    def on_session_end(self, session_id: str, messages: list[dict[str, Any]]) -> None:
        """Real session boundary (CLI exit, /reset, gateway expiry) — never per-turn."""

    # Host-owned: the session behind ``compaction_session``, built on first read.
    _compaction_session: "CompactionSession | None" = None
    # Members that stay on the Hermes side of a plugin-host proxy (``plugins.isolation: host``): the session
    # is Hermes state that cannot cross back from the plugin host, so the proxy runs these itself (#176903).
    _host_owned_members: ClassVar[frozenset[str]] = frozenset({"compaction_session", "reset_compaction_session"})

    @property
    def compaction_session(self) -> "CompactionSession":
        """Host-owned ``CompactionSession`` for this engine: its window follows ``context_length`` and
        ``threshold_tokens`` (``agent.compaction.turn.runtime_bridge.engine_policy``); the host reads it for
        provider-stated window clamping and resets it at session boundaries. Engines need not touch it."""
        from agent.compaction.session import CompactionSession
        from agent.compaction.turn.runtime_bridge import engine_policy

        policy = engine_policy(self)
        session = self._compaction_session
        if session is None:
            session = self._compaction_session = CompactionSession(policy)
        else:
            session.rebase(policy)
        return session

    def reset_compaction_session(self) -> None:
        """Host-called at a session boundary: clear the ``compaction_session`` latches and window clamp."""
        if self._compaction_session is not None:
            self._compaction_session.reset()

    def discard_pending_compaction_verdict(self) -> None:
        """Host-called when the compacted thread or session is replaced (retired Codex thread, prompt or
        provider change, session reset): the pending verdict (``awaiting_real_usage_after_compression``) goes."""
        self.awaiting_real_usage_after_compression = False

    def on_session_reset(self) -> None:
        """/new or /reset: reset per-session state (default: counters and token tracking)."""
        # Reset cross-call calibration state captured under the PREVIOUS model. These fields encode "the
        # provider proved this prompt fit" / "preflight can be deferred" decisions that are only valid for
        # the model that produced them. Carrying them across a switch to a smaller-context model would let
        # should_defer_preflight_to_real_usage() suppress a preflight compression the new model actually
        # needs — the exact oversized-send-after-switch failure in #23767. The new model's first response
        # repopulates them via update_from_response(). Setting last_prompt_tokens to 0 (NOT -1) is
        # deliberate: 0 is the documented "no real usage yet -> use the rough estimate" state, so the post-
        # response should_compress path falls back to estimate_request_tokens_rough rather than skipping
        # compression. -1 is a different sentinel (#36718, "compression just ran, await real usage") and
        # must not be set here.
        self.last_prompt_tokens = 0
        self.last_completion_tokens = 0
        self.last_total_tokens = 0
        self.compression_count = 0

    def get_tool_schemas(self) -> list[dict[str, Any]]:
        """Tool schemas this engine exposes to the agent (default: none)."""
        return []

    def handle_tool_call(self, name: str, args: dict[str, Any], **kwargs) -> str:
        """Handle a call to one of this engine's tools; must return a JSON string.
        kwargs may include ``messages`` (live in-memory list)."""
        return json.dumps({"error": f"Unknown context engine tool: {name}"})

    def get_status(self) -> dict[str, Any]:
        """Status dict with the standard fields run_agent.py expects."""
        # Clamp the -1 "compression just ran, awaiting real usage" sentinel to 0 so no
        # reader sees a negative usage_percent on the transitional turn.
        last_prompt = max(self.last_prompt_tokens, 0)
        return {
            "last_prompt_tokens": last_prompt,
            "threshold_tokens": self.threshold_tokens,
            "context_length": self.context_length,
            "usage_percent": min(100, last_prompt / self.context_length * 100) if self.context_length else 0,
            "compression_count": self.compression_count,
        }

    def clone_for_agent(self) -> "ContextEngine":
        """Per-agent instance of a plugin-registered engine (the plugin system holds ONE shared
        instance; every AIAgent gets its own so a child's update_model() cannot mutate the parent's).
        Override when the engine holds uncopyable state (locks, DB connections): return a fresh
        engine sharing the durable backend and copying only mutable budget state."""
        return copy.deepcopy(self)

    def update_model(
        self, model: str, context_length: int, base_url: str = "", api_key: str = "",
        provider: str = "", api_mode: str = "",
    ) -> None:
        """Model switch / fallback: recompute threshold_tokens (override for more).

        Per-model threshold override (longest substring match), else the raw config
        percent — snapshotted ONCE so repeated switches fall back to the configured
        value, not the previous model's override.
        """
        self.context_length = context_length
        from agent.compaction.context_compressor import resolve_model_threshold
        if not hasattr(self, "_config_threshold_percent"):
            self._config_threshold_percent = self.threshold_percent
        self._base_threshold_percent = resolve_model_threshold(
            model, getattr(self, "model_thresholds", {}), self._config_threshold_percent, provider)
        self.threshold_percent = self._base_threshold_percent
        self.threshold_tokens = int(context_length * self.threshold_percent)


class _HostedStock(ContextEngine):
    def __init__(self, ops: StockOperations) -> None:
        self._ops = ops
        self._generation, self.context_length, self.threshold_percent, self.threshold_tokens, counts = ops.open()
        self._sync(counts)

    def _sync(self, counts: StockCounts) -> None:
        self.last_prompt_tokens = counts.prompt
        self.last_completion_tokens = counts.completion
        self.last_total_tokens = counts.total
        self.compression_count = counts.compressions

    @property
    def name(self) -> str:
        return "compressor"

    def update_from_response(self, usage: dict[str, object]) -> None:
        self._sync(self._ops.update(self._generation, usage))

    def should_compress(self, prompt_tokens: int | None = None) -> bool:
        return self._ops.should_compress(self._generation, prompt_tokens)

    def compress(self, messages: list[dict[str, object]], current_tokens: int | None = None,
                 focus_topic: str | None = None, force: bool = False, memory_context: str = "") -> list[dict[str, object]]:
        rows, counts = self._ops.compress(self._generation, messages, current_tokens, focus_topic, force, memory_context)
        self._sync(counts)
        return rows
