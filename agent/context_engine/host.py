"""The host half of the context engine contract: the agent an engine serves and the compaction attempts it hears."""

import logging
import threading
import weakref
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Protocol, TypeGuard, TypeVar

from .contract import (
    CompactionEnded,
    CompactionStarted,
    ContextEngine,
    ContextOwner,
    EngineHost,
    OwnerRole,
    StockCounts,
    StockOperations,
    TurnSnapshot,
    message_snapshot,
    row_snapshot,
)

if TYPE_CHECKING:
    from agent.agent_init import CompressionSettings
    from agent.compaction.context_compressor import ContextCompressor

PENDING_CONTEXT_ENGINE_NOTIFICATION = "_pending_context_engine_compression_notification"

logger = logging.getLogger(__name__)

_CONTEXT_ENGINE_SHUTDOWN_FALLBACK_LOCK = threading.Lock()


def shutdown_memory_and_context(
    agent: Any, messages: list | None, notify_session_end: Callable, quietly: Callable,
) -> None:
    """Preserve provider teardown ownership and always release the agent's engine."""
    if getattr(agent, "_memory_provider_shutdown", False):
        return
    agent._memory_provider_shutdown = True
    try:
        if agent._memory_manager and agent._memory_manager.claim_teardown(session_end=True):
            try:
                agent._memory_manager.on_session_end(messages or [])
            except Exception as e:
                logger.warning("Memory provider on_session_end failed during shutdown: %s", e, exc_info=True)
            quietly(lambda: agent._memory_manager.shutdown_all())
        notify_session_end(agent, messages)
    finally:
        shutdown_context_engine(agent)


def shutdown_context_engine(agent: Any) -> None:
    """Select teardown once under the lock; invoke outside it for re-entrant plugins."""
    engine = None
    lock = getattr(agent, "_context_engine_shutdown_lock", _CONTEXT_ENGINE_SHUTDOWN_FALLBACK_LOCK)
    with lock:
        if not getattr(agent, "_context_engine_shutdown", False):
            agent._context_engine_shutdown = True
            engine = getattr(agent, "context_compressor", None)
    if engine is not None:
        try:
            engine.shutdown()
        except Exception:
            logger.debug("Context engine shutdown failed", exc_info=True)


class EngineOwner(Protocol):
    """The agent fields the host reads to describe an engine's owner."""

    model: str
    provider: str
    api_mode: str
    base_url: str
    quiet_mode: bool
    session_id: str | None
    platform: str | None
    context_compressor: object
    _parent_session_id: str | None
    _delegate_depth: int
    _memory_write_origin: str
    _context_engine_host: EngineHost | None
    _pending_context_engine_compression_notification: "DeferredEngineNotice | None"


_Agent = TypeVar("_Agent", bound=EngineOwner)


def read_owner(agent: EngineOwner) -> ContextOwner:
    if agent._memory_write_origin == "background_review":
        role = OwnerRole.BACKGROUND_REVIEW
    elif agent._delegate_depth > 0 or agent.platform == "subagent":
        role = OwnerRole.SUBAGENT
    else:
        role = OwnerRole.PRIMARY
    return ContextOwner(agent.session_id or "", agent._parent_session_id, role, agent._delegate_depth)


def current_context_length(agent: EngineOwner, fallback: int | None) -> int | None:
    live = getattr(agent.context_compressor, "context_length", None)
    return live if isinstance(live, int) and live > 0 else fallback


def build_stock_compressor(
    agent: EngineOwner,
    cs: "CompressionSettings",
    custom_providers: list[dict[str, object]] | None,
    context_length: int | None,
    *,
    max_tokens: Callable[[EngineOwner], int | None],
    compressor_cls: type["ContextCompressor"],
) -> ContextEngine:
    compressor = compressor_cls(
        model=agent.model, threshold_percent=cs.threshold,
        protect_first_n=cs.protect_first, protect_last_n=cs.protect_last,
        summary_target_ratio=cs.target_ratio, summary_model_override=None,
        quiet_mode=agent.quiet_mode, base_url=agent.base_url, api_key=getattr(agent, "api_key", ""),
        config_context_length=context_length, provider=agent.provider, api_mode=agent.api_mode,
        abort_on_summary_failure=cs.abort_on_summary_failure, max_tokens=max_tokens(agent),
        model_thresholds=cs.model_thresholds, threshold_tokens_cap=cs.threshold_tokens,
        proactive_prune_tokens=cs.proactive_prune_tokens,
        proactive_prune_min_result_chars=cs.proactive_prune_min_chars,
        proactive_prune_min_reclaim_tokens=cs.proactive_prune_min_reclaim,
        min_tail_user_messages=cs.min_tail_users,
        tail_mode=cs.tail_mode, custom_providers=custom_providers,
    )
    compressor.bind_tool_names(callable_tool_names_reader(agent))
    return compressor


def callable_tool_names_reader(agent: object) -> Callable[[], frozenset[str] | None]:
    """A reader of the tool names *agent*'s model can call, holding the agent weakly where it can. ``None``
    (unknown) once the agent is gone, for an owner that declares no tool list, or for a stand-in that compacts a
    live session with a reduced toolset (gateway hygiene and manual ``/compress`` seed the live prompt and set
    ``_retain_seeded_system_prompt``): the model that reads the summary is the live session's, not this agent's."""
    try:
        agent_ref: Callable[[], object | None] = weakref.ref(agent)
    except TypeError:  # not weak-referenceable: the short-lived compressor holding it may keep it
        agent_ref = lambda: agent

    def read() -> frozenset[str] | None:
        owner = agent_ref()
        if (owner is None or getattr(owner, "_retain_seeded_system_prompt", False)
                or getattr(owner, "valid_tool_names", None) is None):
            return None
        return _callable_tool_names(owner)

    return read


def _callable_tool_names(agent: object) -> frozenset[str]:
    """The tools *agent*'s model can call: its direct tools, plus the deferred tools its ``tool_call`` bridge
    reaches (the scope the bridge enforces, ``_tool_search_scoped_names``) when it carries the bridge."""
    from agent.tool_executor import _tool_search_scoped_names
    from session_rules.tool_call_entries import TOOL_CALL_NAME

    direct = frozenset(getattr(agent, "valid_tool_names", None) or ())
    return direct | _tool_search_scoped_names(agent) if TOOL_CALL_NAME in direct else direct


def _stock_operations(build: Callable[[], ContextEngine]) -> StockOperations:
    stock: ContextEngine | None = None
    generation = 0

    def counts(engine: ContextEngine) -> StockCounts:
        return StockCounts(engine.last_prompt_tokens, engine.last_completion_tokens, engine.last_total_tokens,
                           engine.compression_count)

    def open_stock() -> tuple[int, int, float, int, StockCounts]:
        nonlocal stock, generation
        stock = build()
        generation += 1
        return generation, stock.context_length, stock.threshold_percent, stock.threshold_tokens, counts(stock)

    def active(key: int) -> ContextEngine:
        if stock is None or generation != key:
            raise ReferenceError("This compressor has been replaced")
        return stock

    def update(key: int, usage: dict[str, object]) -> StockCounts:
        engine = active(key)
        engine.update_from_response(usage)
        return counts(engine)

    def compress(key: int, messages: list[dict[str, object]], tokens: int | None, topic: str | None,
                 force: bool, memory: str) -> tuple[list[dict[str, object]], StockCounts]:
        engine = active(key)
        rows = engine.compress(messages, current_tokens=tokens, focus_topic=topic, force=force, memory_context=memory)
        return rows, counts(engine)

    return StockOperations(open_stock, lambda key, tokens: active(key).should_compress(tokens), update, compress)


def bind_engine_host(agent: _Agent, build_stock: Callable[[_Agent], ContextEngine]) -> None:
    """Hand the agent's engine its owner reader and stock compressor factory, holding the agent weakly."""
    engine = agent.context_compressor
    if not _is_engine(engine) or type(engine).bind_host is ContextEngine.bind_host:
        return
    from hermes_cli.plugin_host import is_hosted_object

    agent_ref = weakref.ref(agent)

    def live() -> _Agent:
        owner = agent_ref()
        if owner is None:
            raise ReferenceError("the agent this context engine served has been collected")
        return owner

    def build() -> ContextEngine:
        return build_stock(live())

    try:
        remote = is_hosted_object(engine)
        host = EngineHost(lambda: read_owner(live()), None if remote else build,
                          _stock_operations(build) if remote else None)
        agent._context_engine_host = host
        engine.bind_host(host)
    except Exception:
        logger.warning("context engine %s rejected its host binding", engine.name, exc_info=True)


def engine_overrides_hook(engine: object, name: str) -> bool:
    """True when ``engine`` implements ContextEngine hook ``name`` itself.

    Non-implementing engines must pay nothing per turn; ``hasattr`` is not enough because
    the ABC defines a no-op default."""
    hook = getattr(engine, name, None)
    if engine is None or not callable(hook):
        return False
    try:
        return getattr(hook, "__func__", None) is not getattr(ContextEngine, name)
    except AttributeError:  # not a ContextEngine hook name: nothing to compare with
        return True


def _is_engine(engine: object) -> TypeGuard[ContextEngine]:
    return issubclass(type(engine), ContextEngine)


def observe_turn(engine: object, messages: Sequence[Mapping[str, object]], usage: Mapping[str, object] | None,
                 *, turn_id: str | None = None, task_id: str | None = None, api_call_count: int = 0,
                 interrupted: bool = False, failed: bool = False, turn_exit_reason: str | None = None) -> None:
    if not _is_engine(engine) or type(engine).on_turn_snapshot is ContextEngine.on_turn_snapshot:
        return
    try:
        engine.on_turn_snapshot(TurnSnapshot(
            message_snapshot(messages), None if usage is None else row_snapshot(usage),
            turn_id, task_id, api_call_count, interrupted, failed, turn_exit_reason,
        ))
    except Exception:
        logger.warning("context engine failed to observe the completed turn", exc_info=True)


@dataclass(frozen=True, slots=True)
class EngineAttempt:
    engine: ContextEngine
    started: CompactionStarted

    def finish(self, committed: bool, session_id: str) -> None:
        _deliver(self.engine, CompactionEnded(self.started, committed, session_id))


def _deliver(engine: ContextEngine, event: CompactionStarted | CompactionEnded) -> None:
    try:
        match event:
            case CompactionStarted():
                engine.on_compaction_started(event)
            case CompactionEnded():
                engine.on_compaction_ended(event)
    except Exception:
        logger.warning("context engine %s failed on %s", engine.name, type(event).__name__, exc_info=True)


def start_engine_attempt(
    agent: EngineOwner, messages: Sequence[Mapping[str, object]], *, attempt_id: str, trigger: str,
    approx_tokens: int | None, focus_topic: str | None,
) -> EngineAttempt | None:
    engine = agent.context_compressor
    if not _is_engine(engine) or (
        type(engine).on_compaction_started is ContextEngine.on_compaction_started
        and type(engine).on_compaction_ended is ContextEngine.on_compaction_ended
    ):
        return None
    try:
        event = CompactionStarted(
            attempt_id, read_owner(agent), trigger, message_snapshot(messages), approx_tokens, focus_topic,
        )
    except Exception:
        logger.warning("could not snapshot the compaction input", exc_info=True)
        return None
    _deliver(engine, event)
    return EngineAttempt(engine, event)


@dataclass(slots=True)
class DeferredEngineNotice:
    """A committed compaction's engine notices, held until a manual host's own history transaction settles."""

    agent: EngineOwner
    notify: Callable[[], bool] | None = None
    attempt: EngineAttempt | None = None

    def settle(self, committed: bool) -> bool:
        try:
            return committed and self.notify is not None and self.notify()
        finally:
            if self.attempt is not None:
                self.attempt.finish(committed, self.agent.session_id or "")


class CompactionLifecycle:
    """Owns the one-shot terminal edge of the compaction status lifecycle and of the engine's attempt.
    ``commit_status`` is rebound to "committed" only on success and read at ``complete()`` time, so abort
    paths keep the terminal edge suppressed."""

    def __init__(self, agent: EngineOwner, status_emitted: bool, *, deferred: bool,
                 emit_done: Callable[[], None]) -> None:
        self._agent = agent
        self._emit_done = emit_done
        self.status_emitted = status_emitted
        self._done_emitted = False
        self.commit_status = "aborted"
        self.history_kept = False
        self._deferred = deferred
        self.engine_attempt: EngineAttempt | None = None

    def _end_engine_attempt(self) -> None:
        started, self.engine_attempt = self.engine_attempt, None
        if started is None:
            return
        committed = self.history_kept or self.commit_status == "committed"
        if committed and self._deferred:
            pending = getattr(self._agent, PENDING_CONTEXT_ENGINE_NOTIFICATION, None)
            if pending is None:
                pending = DeferredEngineNotice(self._agent)
                self._agent._pending_context_engine_compression_notification = pending
            pending.attempt = started
        else:
            started.finish(committed, self._agent.session_id or "")

    def complete(self, *, force_terminal: bool = False) -> None:
        if self._done_emitted:
            return
        self._done_emitted = True
        self._end_engine_attempt()
        # Suppressed start → no terminal edge. Non-compacting aborts (lock contender,
        # cancelled fence) opt in via force_terminal so clients can retire their phase.
        # Failure warnings go through _emit_warning and are never suppressed here.
        if self.status_emitted and (self.commit_status == "committed" or force_terminal):
            self._emit_done()
