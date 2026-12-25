"""Public, plugin-safe lifecycle API for delegated Hermes subagents: immutable contracts, not ``AIAgent``
objects. Plugins obtain it via ``PluginContext.subagent_lifecycle``."""

from __future__ import annotations

import contextvars
import dataclasses
import enum
import hashlib
import hmac
import json
import math
import secrets
import threading
import time
import contextlib
import logging
import weakref
from contextlib import contextmanager
from concurrent.futures import Future, TimeoutError
from typing import Any, Callable, Mapping, Optional

from agent.interrupt_compat import request_hard_interrupt

logger = logging.getLogger(__name__)

PUBLIC_CONTRACT_VERSION = 1
_MAX_GOAL_CHARS = 16_000
_MAX_CONTEXT_CHARS = 32_000
_MAX_METADATA_BYTES = 8_192
_MAX_RESULT_CHARS = 32_000
_TERMINAL_RETENTION_SECONDS = 3_600


class SubagentLifecycleError(ValueError):
    """A request cannot be safely accepted by the public lifecycle API."""


class SubagentState(str, enum.Enum):
    PENDING = "PENDING"
    STARTING = "STARTING"
    RUNNING = "RUNNING"
    SUCCEEDED = "SUCCEEDED"
    FAILED = "FAILED"
    INTERRUPTED = "INTERRUPTED"
    CANCEL_REQUESTED = "CANCEL_REQUESTED"
    CANCELLED = "CANCELLED"
    UNKNOWN = "UNKNOWN"


@dataclasses.dataclass(frozen=True)
class SubagentLaunchRequest:
    goal: str
    context: Optional[str] = None
    role: str = "leaf"
    model: Optional[str] = None
    provider: Optional[str] = None
    allowed_toolsets: Optional[tuple[str, ...]] = None
    blocked_tools: tuple[str, ...] = ()
    working_directory: Optional[str] = None
    parent_session_id: Optional[str] = None
    correlation_id: Optional[str] = None
    metadata: Mapping[str, Any] = dataclasses.field(default_factory=dict)
    timeout_seconds: Optional[float] = None
    # True: the child gets exactly ``allowed_toolsets`` (narrowed to the parent's) as a leaf; no inherited set,
    # no parent MCP toolsets, no ``delegation``. For callers that showed the user that list as the child's scope.
    exact_toolsets: bool = False


@dataclasses.dataclass(frozen=True)
class SubagentHandle:
    contract_version: int
    subagent_id: str
    parent_session_id: Optional[str]
    correlation_id: Optional[str]
    created_at: float
    provider: Optional[str]
    model: Optional[str]
    role: str
    depth: int
    capability: str

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> SubagentHandle:
        try:
            return cls(**dict(value))
        except (TypeError, ValueError) as exc:
            raise SubagentLifecycleError("Malformed subagent handle.") from exc


@dataclasses.dataclass(frozen=True)
class SubagentStatus:
    handle: SubagentHandle
    state: SubagentState
    updated_at: float
    diagnostic: Optional[str] = None


@dataclasses.dataclass(frozen=True)
class SubagentTerminalState:
    handle: SubagentHandle
    state: SubagentState
    completed: bool
    timed_out: bool = False
    diagnostic: Optional[str] = None


@dataclasses.dataclass(frozen=True)
class SubagentCancelResult:
    accepted: bool
    already_terminal: bool = False
    unknown_handle: bool = False
    unsupported: bool = False
    state: SubagentState = SubagentState.UNKNOWN


@dataclasses.dataclass(frozen=True)
class SubagentResult:
    handle: SubagentHandle
    terminal_state: SubagentState
    ready: bool
    summary: Optional[str] = None
    structured_payload: Optional[Mapping[str, Any]] = None
    started_at: Optional[float] = None
    completed_at: Optional[float] = None
    error_classification: Optional[str] = None
    error_message: Optional[str] = None
    usage_metadata: Mapping[str, Any] = dataclasses.field(default_factory=dict)
    tool_execution_summary: Mapping[str, Any] = dataclasses.field(default_factory=dict)
    result_hash: Optional[str] = None


@dataclasses.dataclass(frozen=True)
class SubagentReconnectResult:
    connected: bool
    state: SubagentState
    diagnostic: Optional[str] = None


@dataclasses.dataclass
class _Record:
    handle: SubagentHandle
    state: SubagentState
    updated_at: float
    agent: Any = None
    future: Optional[Future] = None
    started_at: Optional[float] = None
    completed_at: Optional[float] = None
    result: Optional[SubagentResult] = None


@dataclasses.dataclass
class _Registry:
    """Thread-safe terminal-retention registry; never returns live records."""

    lock: threading.RLock = dataclasses.field(default_factory=threading.RLock)
    records: dict[str, _Record] = dataclasses.field(default_factory=dict)
    correlations: dict[tuple[Optional[str], str], str] = dataclasses.field(default_factory=dict)


_REGISTRY = _Registry()
from agent.daemon_pool import DaemonThreadPoolExecutor as _DaemonExecutor  # daemon: a wedged child never blocks exit
_EXECUTOR = _DaemonExecutor(max_workers=8, thread_name_prefix="hermes-lifecycle")
_SECRET = secrets.token_bytes(32)
_ACTIVE_PARENT_AGENT: contextvars.ContextVar[Any] = contextvars.ContextVar("hermes_subagent_lifecycle_parent", default=None)


@contextmanager
def bind_subagent_parent(parent_agent: Any):
    """Bind the host-owned parent for the current agent turn.

    Stored as a weakref: every asyncio Handle/Future scheduled from the turn
    (LSP reader loops, kernel pipes, ...) snapshots the Context, and those
    snapshots outlive the turn. A strong ref there pinned finished delegate
    children — each of which binds itself here for its own turn — in the
    parent process heap for the life of the background loop.
    """
    try:
        ref = weakref.ref(parent_agent)
    except TypeError:
        ref = lambda: parent_agent
    token = _ACTIVE_PARENT_AGENT.set(ref)
    try:
        yield
    finally:
        _ACTIVE_PARENT_AGENT.reset(token)


def get_active_subagent_parent() -> Any:
    """Return the parent bound to this execution context, if any."""
    ref = _ACTIVE_PARENT_AGENT.get()
    return ref() if ref is not None else None


def _opt_str(value: Any) -> bool:
    return value is None or isinstance(value, str)


def _session_id_of(agent: Any) -> Optional[str]:
    return str(getattr(agent, "session_id", "") or "") or None


def _clip(value: Any) -> Optional[str]:
    return str(value)[:_MAX_RESULT_CHARS] if value is not None else None


# Per-field shape check applied to a (possibly deserialized) handle before trusting it.
_HANDLE_FIELD_CHECKS: tuple[tuple[str, Callable[[Any], bool]], ...] = (
    ("contract_version", lambda v: type(v) is int and v == PUBLIC_CONTRACT_VERSION),
    ("subagent_id", lambda v: isinstance(v, str) and bool(v)),
    ("parent_session_id", _opt_str),
    ("correlation_id", _opt_str),
    ("created_at", lambda v: not isinstance(v, bool) and isinstance(v, (int, float)) and math.isfinite(v)),
    ("provider", _opt_str),
    ("model", _opt_str),
    ("role", lambda v: isinstance(v, str)),
    ("depth", lambda v: type(v) is int),
    ("capability", lambda v: isinstance(v, str)),
)

# Launch-request rejections in check order: (predicate, error). The type check leads so later predicates may
# dereference request fields.
_REQUEST_REJECTIONS: tuple[tuple[Callable[[Any], bool], str], ...] = (
    (lambda r: not isinstance(r, SubagentLaunchRequest) or not isinstance(r.goal, str) or not r.goal.strip() or len(r.goal) > _MAX_GOAL_CHARS,
     "goal must be a non-empty string of at most 16000 characters."),
    (lambda r: r.context is not None and (not isinstance(r.context, str) or len(r.context) > _MAX_CONTEXT_CHARS),
     "context must be a string of at most 32000 characters."),
    (lambda r: r.role not in {"leaf", "orchestrator"}, "role must be 'leaf' or 'orchestrator'."),
    (lambda r: r.provider is not None and (not isinstance(r.provider, str) or not r.provider.strip() or len(r.provider) > 64),
     "provider must be a non-empty string of at most 64 characters."),
    (lambda r: r.timeout_seconds is not None, "Per-launch timeout is not supported; configure delegation timeout explicitly."),
    (lambda r: r.working_directory is not None,
     "working_directory is not supported because Hermes delegates use isolated task environments."),
    (lambda r: not isinstance(r.exact_toolsets, bool) or (r.exact_toolsets and not r.allowed_toolsets),
     "exact_toolsets needs a non-empty allowed_toolsets."),
    (lambda r: bool(r.blocked_tools),
     "Per-tool blocking is not supported; use allowed_toolsets. Hermes always blocks unsafe child tools."),
)


def _handle_is_well_formed(handle: Any) -> bool:
    return isinstance(handle, SubagentHandle) and all(check(getattr(handle, field)) for field, check in _HANDLE_FIELD_CHECKS)


def _coerce_request(request: Any) -> SubagentLaunchRequest:
    if isinstance(request, SubagentLaunchRequest):
        return request
    if not isinstance(request, Mapping):
        raise SubagentLifecycleError("request must be a SubagentLaunchRequest or a mapping of its fields.")
    values = dict(request)
    unknown = set(values) - {field.name for field in dataclasses.fields(SubagentLaunchRequest)}
    if unknown:
        raise SubagentLifecycleError(f"Unknown request fields: {', '.join(sorted(map(str, unknown)))}.")
    for name in ("allowed_toolsets", "blocked_tools"):
        if isinstance(values.get(name), list):
            values[name] = tuple(values[name])
    try:
        return SubagentLaunchRequest(**values)
    except TypeError as exc:
        raise SubagentLifecycleError(f"Malformed subagent launch request: {exc}") from exc


def _coerce_handle(handle: Any) -> Optional[SubagentHandle]:
    if isinstance(handle, SubagentHandle):
        return handle
    if isinstance(handle, Mapping):
        try:
            return SubagentHandle.from_dict(handle)
        except SubagentLifecycleError:
            return None
    return None


class SubagentLifecycleService:
    """Stable public service behind :attr:`PluginContext.subagent_lifecycle`. Children run in-process only;
    completed results stay until process exit; ``reconnect`` reports that a serialized handle cannot
    reconnect after a restart instead of launching work again."""

    def __init__(self, parent_agent_resolver: Callable[[], Any]) -> None:
        self._parent_agent_resolver = parent_agent_resolver

    def launch(self, request: SubagentLaunchRequest | Mapping[str, Any]) -> SubagentHandle:
        parent = self._parent_agent_resolver()
        if parent is None:
            raise SubagentLifecycleError("No active Hermes parent session is available.")
        request = _coerce_request(request)
        self._validate_request(request, parent)
        parent_session_id = _session_id_of(parent)
        if request.parent_session_id and request.parent_session_id != parent_session_id:
            raise SubagentLifecycleError("parent_session_id does not match the active session.")
        correlation_key = (parent_session_id, request.correlation_id or "")
        with _REGISTRY.lock:
            self._cleanup_locked()
            if request.correlation_id and correlation_key in _REGISTRY.correlations:
                raise SubagentLifecycleError("Duplicate correlation_id for this parent session.")
        # Lazy: delegate construction stays internal, plugins never import private delegation helpers.
        from agent.subagents.spawn import _build_child_preserving_parent_tools, _credential_overrides
        from agent.subagents.config import _get_max_iterations, _load_config, _resolve_delegation_credentials
        # Routing precedence: request.provider > delegation config > parent.
        routing_cfg = {"provider": request.provider, "model": request.model or ""} if request.provider is not None else _load_config()
        try:
            creds = _resolve_delegation_credentials(routing_cfg, parent)
        except ValueError as exc:
            raise SubagentLifecycleError(str(exc)) from exc
        child = _build_child_preserving_parent_tools(
            task_index=0, goal=request.goal, context=request.context,
            toolsets=list(request.allowed_toolsets) if request.allowed_toolsets else None,
            model=request.model or creds["model"], max_iterations=_get_max_iterations(),
            task_count=1, parent_agent=parent, role=request.role, exact_toolsets=request.exact_toolsets,
            **_credential_overrides(creds, routing_cfg),
        )
        subagent_id = str(getattr(child, "_subagent_id", "") or "")
        if not subagent_id:
            raise SubagentLifecycleError("Hermes failed to assign a child identity.")
        if isinstance(getattr(child, "_delegate_resume", None), dict):
            # The route ``resume`` rebuilds this child on; no ``request``, so it is not rebuilt after a restart.
            from agent.subagents.routes import TaskRoute
            child._delegate_resume["route"] = TaskRoute(creds=creds, routing_cfg=routing_cfg)
        created = time.time()
        handle = SubagentHandle(
            PUBLIC_CONTRACT_VERSION, subagent_id, parent_session_id, request.correlation_id, created,
            getattr(child, "provider", None), getattr(child, "model", None), getattr(child, "_delegate_role", request.role),
            int(getattr(child, "_delegate_depth", 1) or 1), self._capability(subagent_id, parent_session_id, created),
        )
        record = _Record(handle, SubagentState.PENDING, created, agent=child)
        with _REGISTRY.lock:
            _REGISTRY.records[subagent_id] = record
            if request.correlation_id:
                _REGISTRY.correlations[correlation_key] = subagent_id
        record.future = _EXECUTOR.submit(self._run, record, request.goal, parent)
        return handle

    def status(self, handle: SubagentHandle | Mapping[str, Any]) -> SubagentStatus:
        record = self._record(handle)
        if record is None:
            return SubagentStatus(handle, SubagentState.UNKNOWN, time.time(), "UNKNOWN_HANDLE")
        with _REGISTRY.lock:
            return SubagentStatus(record.handle, record.state, record.updated_at)

    def wait(self, handle: SubagentHandle | Mapping[str, Any], *, timeout_seconds: Optional[float] = None) -> SubagentTerminalState:
        record = self._record(handle)
        if record is None:
            return SubagentTerminalState(handle, SubagentState.UNKNOWN, True, diagnostic="UNKNOWN_HANDLE")
        try:
            if record.future is not None:
                record.future.result(timeout=timeout_seconds)
        except TimeoutError:
            return SubagentTerminalState(record.handle, record.state, False, True)
        except Exception:
            pass
        with _REGISTRY.lock:
            return SubagentTerminalState(record.handle, record.state, record.result is not None)

    def cancel(self, handle: SubagentHandle | Mapping[str, Any], *, reason: str) -> SubagentCancelResult:
        record = self._record(handle)
        if record is None:
            return SubagentCancelResult(False, unknown_handle=True)
        with _REGISTRY.lock:
            if record.result is not None:
                return SubagentCancelResult(False, already_terminal=True, state=record.state)
            agent = record.agent
            record.state = SubagentState.CANCEL_REQUESTED
            record.updated_at = time.time()
        accepted = False
        if agent is not None:
            with contextlib.suppress(Exception):
                accepted = request_hard_interrupt(
                    agent, f"Lifecycle cancellation requested: {reason[:500]}", tool_reason="subagent cancellation requested",
                )
        else:  # a resumed turn: the continuation rebuilt the child, which the live registry holds
            from agent.subagents.registry import interrupt_subagent
            with contextlib.suppress(Exception):
                accepted = interrupt_subagent(record.handle.subagent_id)
        return SubagentCancelResult(bool(accepted), unsupported=not accepted, state=SubagentState.CANCEL_REQUESTED)

    def result(self, handle: SubagentHandle | Mapping[str, Any]) -> SubagentResult:
        record = self._record(handle)
        if record is None:
            return SubagentResult(handle, SubagentState.UNKNOWN, False, error_classification="UNKNOWN_HANDLE")
        with _REGISTRY.lock:
            return record.result or SubagentResult(record.handle, record.state, False, error_classification="NOT_READY")

    def reconnect(self, handle: SubagentHandle | Mapping[str, Any]) -> SubagentReconnectResult:
        record = self._record(handle)
        if record is None:
            return SubagentReconnectResult(False, SubagentState.UNKNOWN, "RECONNECT_UNAVAILABLE")
        with _REGISTRY.lock:
            return SubagentReconnectResult(True, record.state)

    def steer(self, handle: SubagentHandle | Mapping[str, Any], text: str) -> bool:
        """Queue text for the child's next iteration boundary while it accepts steering."""
        record = self._record(handle)
        if record is None or not isinstance(text, str) or not text.strip():
            return False
        with _REGISTRY.lock:
            if record.result is not None:
                return False
        from agent.subagents.registry import steer_subagent
        return steer_subagent(record.handle.subagent_id, text.strip())

    def interrupt_reason(self) -> Optional[str]:
        """Why the CALLING tool call was interrupted (/stop, or the tool deadline giving up on it), else None.
        Call it on the tool handler's own thread (the bit the executor sets) so a supervising tool can cancel
        and join its children instead of running on after its caller was told it failed."""
        from tools import context as tool_context
        if not tool_context.is_interrupted():
            return None
        return tool_context.get_interrupt_reason() or "the tool call was interrupted"

    def resume(self, handle: SubagentHandle | Mapping[str, Any], message: str, *, wait: bool = True) -> SubagentResult:
        """Run *message* as the next turn of a FINISHED child's own conversation.

        The child keeps its id, transcript, toolsets, route and workspace (``delegate_task`` action='continue'
        does the rebuild). The resumed turn is tracked on the same handle: while it runs, ``status`` reports
        RUNNING, ``wait`` blocks, ``cancel`` interrupts it and ``steer`` reaches it; ``result`` then returns the
        new turn's result (the earlier result object is never modified). ``wait=False`` returns at once with a
        not-ready result. Nothing runs when the child cannot be continued (still running, no longer retained,
        its route now resolving to a different endpoint, the spawn limits refusing it): that turn's result is
        FAILED with ``error_classification='RESUME_REFUSED'`` and the reason, so the caller can reassign it."""
        record = self._record(handle)
        if record is None:  # same unknown-handle echo as result() (a mapping handle is returned as given)
            return SubagentResult(handle, SubagentState.UNKNOWN, False,  # ty: ignore[invalid-argument-type]
                                  error_classification="UNKNOWN_HANDLE")
        if not isinstance(message, str) or not message.strip() or len(message) > _MAX_GOAL_CHARS:
            raise SubagentLifecycleError("message must be a non-empty string of at most 16000 characters.")
        parent = self._parent_agent_resolver()
        with _REGISTRY.lock:
            if record.result is None:
                return SubagentResult(record.handle, record.state, False, error_classification="NOT_READY")
            record.result, record.state, record.completed_at = None, SubagentState.RUNNING, None
            record.started_at = record.updated_at = time.time()
            record.future = _EXECUTOR.submit(contextvars.copy_context().run, self._run_resume, record, message, parent)
        if not wait:
            return SubagentResult(record.handle, SubagentState.RUNNING, False, error_classification="NOT_READY")
        self.wait(record.handle)
        return self.result(record.handle)

    def _run_resume(self, record: _Record, message: str, parent: Any) -> None:
        try:
            from agent.subagents.continuation import continue_subagent
            raw = json.loads(continue_subagent(record.handle.subagent_id, message, parent, background=False))
            entries = raw.get("results") if isinstance(raw, dict) else None
            if entries:
                interrupted = SubagentState.CANCELLED if record.state == SubagentState.CANCEL_REQUESTED else SubagentState.INTERRUPTED
                result = self._finish(record.handle, entries[0], record.started_at, interrupted)
            else:
                reason = raw.get("error") if isinstance(raw, dict) else None
                result = self._finish(record.handle, {}, record.started_at, SubagentState.FAILED,
                                      error_classification="RESUME_REFUSED", usage_metadata={},
                                      error_message=_clip(reason or "the child could not be continued"))
        except Exception as exc:  # the turn's terminal result must land or wait() never returns
            logger.warning("resumed subagent turn %s failed", record.handle.subagent_id, exc_info=True)
            result = self._finish(record.handle, {}, record.started_at, SubagentState.FAILED,
                                  error_classification=type(exc).__name__, error_message=_clip(exc),
                                  usage_metadata={}, tool_execution_summary={})
        with _REGISTRY.lock:
            record.result, record.state = result, result.terminal_state
            record.completed_at = record.updated_at = result.completed_at or time.time()

    @staticmethod
    def _finish(handle: SubagentHandle, raw: dict[str, Any], started: Optional[float],
                interrupted_state: SubagentState, **override: Any) -> SubagentResult:
        """An immutable, hashed terminal result from one child's result entry (*override* replaces fields)."""
        status = str(raw.get("status", "error"))
        if status == "interrupted":
            state = interrupted_state
        else:
            state = SubagentState.SUCCEEDED if status == "completed" else SubagentState.FAILED
        fields: dict[str, Any] = dict(
            summary=_clip(raw.get("summary")), error_message=_clip(raw.get("error") or None),
            error_classification=None if state == SubagentState.SUCCEEDED else status.upper(),
            usage_metadata={"api_calls": raw.get("api_calls", 0), "cost_usd": raw.get("cost_usd"),
                            "cost_status": raw.get("cost_status"), "model": raw.get("model"),
                            "provider": raw.get("provider") or (handle.provider if raw.get("model") else None),
                            **({"fallback_activated": True} if raw.get("fallback_activated") is True else {})},
            tool_execution_summary={"duration_seconds": raw.get("duration_seconds", 0)},
        )
        result = SubagentResult(handle, state, True, started_at=started, completed_at=time.time(),
                                **{**fields, **override})
        payload = dataclasses.asdict(result)
        payload.pop("result_hash", None)
        return dataclasses.replace(result, result_hash=hashlib.sha256(
            json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest())

    def _record(self, handle: SubagentHandle | Mapping[str, Any]) -> Optional[_Record]:
        """Registry record for a well-formed, capability-verified handle owned by the active parent."""
        coerced = _coerce_handle(handle)
        if coerced is None or not _handle_is_well_formed(coerced):
            return None
        handle = coerced
        expected = self._capability(handle.subagent_id, handle.parent_session_id, handle.created_at)
        if not hmac.compare_digest(handle.capability, expected):
            return None
        if _session_id_of(self._parent_agent_resolver()) != handle.parent_session_id:
            return None
        with _REGISTRY.lock:
            return _REGISTRY.records.get(handle.subagent_id)

    @staticmethod
    def _cleanup_locked() -> None:
        """Retain terminal snapshots for a bounded period, never live work."""
        cutoff = time.time() - _TERMINAL_RETENTION_SECONDS
        expired = [
            sid for sid, record in _REGISTRY.records.items()
            if record.result is not None and record.completed_at is not None and record.completed_at < cutoff
        ]
        for subagent_id in expired:
            handle = _REGISTRY.records.pop(subagent_id).handle
            if handle.correlation_id:
                _REGISTRY.correlations.pop((handle.parent_session_id, handle.correlation_id), None)

    def _run(self, record: _Record, goal: str, parent: Any) -> None:
        with _REGISTRY.lock:
            if record.state is not SubagentState.CANCEL_REQUESTED:
                record.state = SubagentState.RUNNING
            record.started_at = record.updated_at = time.time()
        try:
            from agent.subagents.spawn import _run_child_lifecycle
            raw = _run_child_lifecycle(0, goal, record.agent, parent)
            interrupted = SubagentState.CANCELLED if record.state == SubagentState.CANCEL_REQUESTED else SubagentState.INTERRUPTED
            result = self._finish(record.handle, raw if isinstance(raw, dict) else {}, record.started_at, interrupted)
        except Exception as exc:
            result = self._finish(record.handle, {}, record.started_at, SubagentState.FAILED,
                                  error_classification=type(exc).__name__, error_message=_clip(exc),
                                  usage_metadata={}, tool_execution_summary={})
        with _REGISTRY.lock:
            record.agent, record.result, record.state = None, result, result.terminal_state
            record.completed_at = result.completed_at
            if result.completed_at is not None:
                record.updated_at = result.completed_at

    @staticmethod
    def _capability(subagent_id: str, parent_session_id: Optional[str], created_at: float) -> str:
        value = f"{subagent_id}|{parent_session_id or ''}|{created_at:.6f}".encode()
        return hmac.new(_SECRET, value, hashlib.sha256).hexdigest()

    @staticmethod
    def _validate_request(request: SubagentLaunchRequest, parent: Any) -> None:
        for rejected, message in _REQUEST_REJECTIONS:
            if rejected(request):
                raise SubagentLifecycleError(message)
        try:
            metadata_bytes = len(json.dumps(dict(request.metadata), sort_keys=True).encode())
        except (TypeError, ValueError) as exc:
            raise SubagentLifecycleError("metadata must be JSON-serializable.") from exc
        if metadata_bytes > _MAX_METADATA_BYTES:
            raise SubagentLifecycleError("metadata exceeds 8192 bytes.")
        if not request.allowed_toolsets:
            return
        # Plugin and registry-alias toolsets count as known, as they do for delegate_task.
        from tools.toolsets import validate_toolset
        unknown = {name for name in request.allowed_toolsets if not validate_toolset(name)}
        if unknown:
            raise SubagentLifecycleError(f"Unknown toolsets: {', '.join(sorted(unknown))}.")
        enabled = getattr(parent, "enabled_toolsets", None)
        if enabled is not None and not set(request.allowed_toolsets).issubset(set(enabled)):
            raise SubagentLifecycleError("Requested toolsets would broaden parent permissions.")
