"""The host half of the context engine contract: the agent an engine serves and the compaction attempts it hears."""

import logging
import weakref
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Protocol, TypeGuard, TypeVar

from agent.context_engine import (
    CompactionEnded,
    CompactionStarted,
    ContextEngine,
    ContextOwner,
    EngineHost,
    OwnerRole,
    TurnSnapshot,
    message_snapshot,
    row_snapshot,
)

PENDING_CONTEXT_ENGINE_NOTIFICATION = "_pending_context_engine_compression_notification"

logger = logging.getLogger(__name__)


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


_Agent = TypeVar("_Agent", bound=EngineOwner)


def read_owner(agent: EngineOwner) -> ContextOwner:
    if agent._memory_write_origin == "background_review":
        role = OwnerRole.BACKGROUND_REVIEW
    elif agent._delegate_depth > 0 or agent.platform == "subagent":
        role = OwnerRole.SUBAGENT
    else:
        role = OwnerRole.PRIMARY
    return ContextOwner(agent.session_id or "", agent._parent_session_id, role, agent._delegate_depth)


def bind_engine_host(agent: _Agent, build_stock: Callable[[_Agent], ContextEngine]) -> None:
    """Hand the agent's engine its owner reader and stock compressor factory, holding the agent weakly."""
    engine = agent.context_compressor
    if not _is_engine(engine):
        return
    agent_ref = weakref.ref(agent)

    def live() -> _Agent:
        owner = agent_ref()
        if owner is None:
            raise ReferenceError("the agent this context engine served has been collected")
        return owner

    try:
        host = EngineHost(owner=lambda: read_owner(live()), stock_compressor=lambda: build_stock(live()))
        agent._context_engine_host = host
        engine.bind_host(host)
    except Exception:
        logger.warning("context engine %s rejected its host binding", engine.name, exc_info=True)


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
    notify: Callable[[], bool]
    attempt: EngineAttempt | None = None

    def settle(self, committed: bool) -> bool:
        try:
            return committed and self.notify()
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
        pending = getattr(self._agent, PENDING_CONTEXT_ENGINE_NOTIFICATION, None)
        if committed and self._deferred and isinstance(pending, DeferredEngineNotice):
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
