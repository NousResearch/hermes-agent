"""Typed synchronous middleware for native, in-process dispatch.

Bind each token's ``adapt`` result in the normal registration order. Rewrites
replace the entire visible payload or decline with None. Execution wrappers
return either the exact Forward from their one call, or an explicit Return.
The host still owns reduction, fallback and the lifetime of each registration.
"""

from __future__ import annotations

import inspect
from asyncio import CancelledError
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from threading import local
from typing import Any, Generic, NewType, Protocol, TypeAlias, TypeVar

from ._mw_projection import project, replace, tree

ApiRequestId = NewType("ApiRequestId", str)
ConversationId = NewType("ConversationId", str)
SessionId = NewType("SessionId", str)
TaskId = NewType("TaskId", str)
ToolCallId = NewType("ToolCallId", str)
TurnId = NewType("TurnId", str)

Json: TypeAlias = (
    str | int | float | bool | None | tuple["Json", ...] | Mapping[str, "Json"]
)
InputJson: TypeAlias = (
    str
    | int
    | float
    | bool
    | None
    | list["InputJson"]
    | tuple["InputJson", ...]
    | Mapping[str, "InputJson"]
)
Arguments: TypeAlias = Mapping[str, Json]
RequestView: TypeAlias = Mapping[str, Json]
ResponseView: TypeAlias = Mapping[str, Json]
ToolValue: TypeAlias = Json
_Lease: TypeAlias = Callable[[], bool]

E = TypeVar("E")
R = TypeVar("R")
P = TypeVar("P")
V = TypeVar("V")
P_contra = TypeVar("P_contra", contravariant=True)
V_co = TypeVar("V_co", covariant=True)


@dataclass(frozen=True, slots=True)
class TraceEntry:
    source: str | None = None
    reason: str | None = None
    name: str | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class _Scope:
    task_id: TaskId | None = None
    session_id: SessionId | None = None
    turn_id: TurnId | None = None
    api_request_id: ApiRequestId | None = None
    middleware_trace: tuple[TraceEntry, ...] = ()


@dataclass(frozen=True, slots=True)
class ToolRequest(_Scope):
    tool_name: str
    args: Arguments
    original_args: Arguments
    tool_call_id: ToolCallId | None = None
    conversation_id: ConversationId | None = None


@dataclass(frozen=True, slots=True)
class ToolExecution(ToolRequest):
    route: str | None = None


@dataclass(frozen=True, slots=True)
class ModelRequest(_Scope):
    request: RequestView
    original_request: RequestView
    platform: str | None = None
    model: str | None = None
    provider: str | None = None
    endpoint_label: str | None = None
    api_mode: str | None = None
    api_call_count: int | None = None


@dataclass(frozen=True, slots=True)
class ModelExecution(ModelRequest):
    """One physical model attempt, not the whole turn."""


@dataclass(frozen=True, slots=True, kw_only=True)
class _Trace:
    source: str | None = None
    reason: str | None = None
    name: str | None = None


@dataclass(frozen=True, slots=True)
class ReplaceArgs(_Trace):
    args: Mapping[str, InputJson]


@dataclass(frozen=True, slots=True)
class ReplaceRequest(_Trace):
    request: Mapping[str, InputJson]


@dataclass(frozen=True, slots=True)
class Return(Generic[V_co]):
    """Short-circuit, or replace a downstream result where supported."""

    value: V_co


@dataclass(frozen=True, slots=True)
class Unavailable:
    """The owner result can be forwarded, but has no supported projection."""

    reason: str


@dataclass(frozen=True, slots=True)
class Forward(Generic[V_co]):
    """Read-only view. Return this same instance to forward the original result."""

    value: V_co | Unavailable


class Next(Protocol[P_contra, V_co]):
    def __call__(self, replacement: P_contra | None = None, /) -> Forward[V_co]: ...


class DownstreamFailed(Exception):
    """Callback-side failure signal; the owner retains the original exception."""


@dataclass(frozen=True, slots=True)
class ResponseCodec:
    """Owner-provided projection and decoder for one provider/mode pair only."""

    provider: str
    api_mode: str
    project: Callable[[object], Mapping[str, InputJson]]
    decode: Callable[[Mapping[str, InputJson]], object]


@dataclass(frozen=True, slots=True)
class _Token:
    name: str

    @property
    def contract_id(self) -> str:
        return "plugins.middleware." + self.name

    @property
    def key(self) -> str:
        return self.contract_id


@dataclass(frozen=True, slots=True)
class Rewrite(_Token, Generic[E, R]):
    def adapt(
        self,
        fn: Callable[[E], R | None],
        *,
        active: _Lease | None = None,
        codec: ResponseCodec | None = None,
    ) -> Callable[..., Any]:
        return adapt(self.name, fn, active=active, codec=codec)


@dataclass(frozen=True, slots=True)
class Around(_Token, Generic[E, P, V]):
    def adapt(
        self,
        fn: Callable[[E, Next[P, V]], Return[V] | Forward[V]],
        *,
        active: _Lease | None = None,
        codec: ResponseCodec | None = None,
    ) -> Callable[..., Any]:
        return adapt(self.name, fn, active=active, codec=codec)


tool_request: Rewrite[ToolRequest, ReplaceArgs] = Rewrite("tool_request")
llm_request: Rewrite[ModelRequest, ReplaceRequest] = Rewrite("llm_request")
tool_execution: Around[ToolExecution, Arguments, ToolValue] = Around("tool_execution")
llm_execution: Around[ModelExecution, RequestView, ResponseView] = Around(
    "llm_execution"
)
MIDDLEWARE = {
    t.name: t for t in (tool_request, llm_request, tool_execution, llm_execution)
}

_TRACE = ("source", "reason", "name")
_CURRENT = local()


def _text(data: dict[str, Any], key: str) -> str | None:
    value = data.get(key)
    if value is None or type(value) is str:
        return value or None
    raise TypeError("invalid middleware label")


def _event(kw: dict[str, Any], model: bool, around: bool) -> _Scope:
    scope: dict[str, Any] = {
        k: _text(kw, k) for k in ("task_id", "session_id", "turn_id", "api_request_id")
    }
    scope["middleware_trace"] = tuple(
        TraceEntry(*(_text(entry, k) for k in _TRACE))
        for entry in kw.get("middleware_trace") or ()
    )
    key = "request" if model else "args"
    effective = project(kw[key], model)
    original = project(kw["original_" + key], model)
    if model:
        for k in ("platform", "model", "provider", "endpoint_label", "api_mode"):
            scope[k] = _text(kw, k)
        count = kw.get("api_call_count")
        if count is not None and type(count) is not int:
            raise TypeError("invalid API call count")
        cls = ModelExecution if around else ModelRequest
        return cls(effective, original, api_call_count=count, **scope)
    name = _text(kw, "tool_name")
    if not name:
        raise ValueError("missing tool name")
    scope.update(
        tool_call_id=_text(kw, "tool_call_id"),
        conversation_id=_text(kw, "conversation_id"),
    )
    if around:
        return ToolExecution(
            name, effective, original, route=_text(kw, "route"), **scope
        )
    return ToolRequest(name, effective, original, **scope)


def _sync(value: Any) -> Any:
    if inspect.isawaitable(value) or inspect.isasyncgen(value):
        if inspect.iscoroutine(value):
            value.close()
        raise TypeError("middleware must be synchronous")
    return value


def _check(active: _Lease | None) -> None:
    # Not an ordinary callback failure: core must not fall through to a live call.
    if active is not None and not _sync(active()):
        raise CancelledError("middleware invocation expired")


def _rewrite(result: Any, raw: dict[str, Any], model: bool) -> dict[str, Any] | None:
    if result is None:
        return None
    if type(result) is not (ReplaceRequest if model else ReplaceArgs):
        raise TypeError("wrong middleware rewrite action")
    key = "request" if model else "args"
    out: dict[str, Any] = {key: replace(raw, getattr(result, key), model)}
    for k in _TRACE:
        value = getattr(result, k)
        if value is not None:
            if type(value) is not str:
                raise TypeError("invalid trace label")
            out[k] = value
    return out


def _view(value: object, model: bool, codec: ResponseCodec | None) -> Any:
    try:
        if not model:
            return tree(value)
        if codec is None:
            return Unavailable("no response codec")
        return project(dict(_sync(codec.project(value))), False)
    except Exception:  # health: allow BLE001 -- opaque provider replies remain forwardable without logging payloads
        return Unavailable("unsupported response")


def _continuation(marker: object) -> Next[Any, Any]:
    # Capture only a marker. A retained Next cannot keep the raw request, host
    # callback or reply alive. Thread-local lookup also excludes copied contexts.
    def call(replacement: Any = None, /) -> Forward[Any]:
        frame: _Frame | None = getattr(_CURRENT, "frame", None)
        if frame is None or frame.marker is not marker:
            raise RuntimeError("inactive or foreign middleware continuation")
        # Only the owner thread can enter. Consume before validation or reentry.
        _CURRENT.frame = None
        return frame.advance(replacement)

    return call


@dataclass(slots=True)
class _Frame:
    raw: dict[str, Any]
    downstream: Callable[..., Any]
    active: _Lease | None
    model: bool
    codec: ResponseCodec | None
    marker: object = field(default_factory=object)
    saved: Any = None
    forwarded: Forward[Any] | None = None
    failure: Exception | None = None
    stopped: CancelledError | None = None

    def advance(self, replacement: object) -> Forward[Any]:
        try:
            _check(self.active)
            payload = (
                None
                if replacement is None
                else replace(self.raw, replacement, self.model)
            )
            _check(self.active)
            try:
                self.saved = self.downstream(payload)
            except Exception as exc:  # health: allow BLE001 -- retain the native marker for rethrow outside the callback
                self.failure = exc
            # Raise outside the except block: don't attach the owner error as context.
            if self.failure is not None:
                raise DownstreamFailed("downstream execution failed")
            _check(self.active)
            self.forwarded = Forward(_view(self.saved, self.model, self.codec))
            _check(self.active)
            return self.forwarded
        except CancelledError as exc:
            self.stopped = exc
            raise

    def resolve(self, result: object) -> Any:
        if self.forwarded is not None and result is self.forwarded:
            return self.saved
        if type(result) is not Return:
            raise TypeError("expected Return or this invocation's Forward")
        if not self.model:
            return tree(_sync(result.value), freeze=False)
        if self.codec is None:
            raise TypeError("model replacement requires an owner response codec")
        try:
            return _sync(self.codec.decode(replace({}, _sync(result.value), False)))
        except Exception:  # health: allow BLE001 -- decoder diagnostics may contain the entire provider payload
            raise TypeError("invalid model replacement") from None

    def run(self, fn: Callable[..., Any], event: _Scope) -> Any:
        try:
            _CURRENT.frame = self
            try:
                result = fn(event, _continuation(self.marker))
            finally:
                # Even an unused continuation expires before processing the return.
                _CURRENT.frame = None
            result = _sync(result)
            if self.stopped is not None:
                raise self.stopped
            _check(self.active)
            return self.resolve(result)
        except Exception:
            if self.stopped is not None:
                raise self.stopped from None
            if self.failure is not None:
                raise self.failure from None
            raise


def adapt(
    name: str,
    fn: Callable[..., Any],
    *,
    active: _Lease | None = None,
    codec: ResponseCodec | None = None,
) -> Callable[..., Any]:
    """Build a fresh native kwargs callback. ``active`` is the owner's load lease.

    A revoked lease raises CancelledError instead of allowing fail-open dispatch.
    Only model execution uses a codec. Without a matching one, a model reply can
    still be forwarded by identity, but cannot be read or replaced.
    """
    if name not in MIDDLEWARE:
        raise ValueError("unknown middleware kind")
    if not callable(fn) or any(
        inspect.iscoroutinefunction(f) or inspect.isasyncgenfunction(f)
        for f in (fn, fn.__call__)
    ):
        raise TypeError("middleware requires a synchronous callable")
    model = name in (llm_request.name, llm_execution.name)
    around = isinstance(MIDDLEWARE[name], Around)
    key = "request" if model else "args"
    inspect.signature(fn).bind(*((None, None) if around else (None,)))

    def callback(**kw: Any) -> Any:
        previous = getattr(_CURRENT, "frame", None)
        _CURRENT.frame = None
        try:
            _check(active)
            event = _event(kw, model, around)
            if around:
                selected = None
                if isinstance(event, ModelExecution) and codec is not None:
                    if (event.provider, event.api_mode) == (
                        codec.provider,
                        codec.api_mode,
                    ):
                        selected = codec
                frame = _Frame(kw[key], kw["next_call"], active, model, selected)
                result = frame.run(fn, event)
            else:
                result = _rewrite(_sync(fn(event)), kw[key], model)
            _check(active)
            return result
        except Exception:
            _check(active)
            raise
        finally:
            _CURRENT.frame = previous

    return callback
