"""Synchronous request rewrites and execution wrappers, in registration order.

Request handlers receive (ctx, event). Execution handlers also receive a single-use
next_call. Return its exact Forward to preserve even a provider-owned stream.
"""

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Generic, Literal, Protocol, TypeVar

from types import MappingProxyType
from .projection import Arguments, Json, thaw
from .hooks import ApiRequestId, Event, InputJson, SessionId, TaskId, TracedCall, TurnId
from .services import Services, SessionService

__all__ = [
    "BlockRequest",
    "DownstreamFailed",
    "Effort",
    "EffortCarrier",
    "EffortEdit",
    "Forward",
    "Middleware",
    "MiddlewareContext",
    "ModelExecution",
    "ModelRequest",
    "Next",
    "ReplaceArgs",
    "ReplaceRequest",
    "Return",
    "ToolExecution",
    "ToolRequest",
    "Unavailable",
    "llm_execution",
    "llm_request",
    "tool_execution",
    "tool_request",
]


@dataclass(frozen=True, slots=True)
class MiddlewareContext:
    """The plugin receiving this call and the session making it."""

    plugin_id: str
    session: SessionService
    services: Services


@dataclass(frozen=True, slots=True, kw_only=True)
class ToolRequest(TracedCall):
    """Effective arguments before checks, alongside the model's original arguments."""

    original_args: Arguments


@dataclass(frozen=True, slots=True, kw_only=True)
class ToolExecution(ToolRequest):
    """A dispatch through the tool's authorization and execution chain."""

    route: str | None = None


Effort = Literal["none", "minimal", "low", "medium", "high", "xhigh", "max"]
"""Reasoning levels a request can ask for."""
EffortCarrier = Literal[
    "reasoning_effort", "reasoning", "output_config", "extra_body.reasoning_effort", "extra_body.reasoning"
]
"""The request field that holds the reasoning level."""


@dataclass(frozen=True, slots=True, kw_only=True)
class ModelRequest(Event):
    """Editable model fields only. Transport options and clients stay in Hermes.

    `base_url` identifies a local model route, without credentials, query or fragment.
    Remote routes have no visible URL.
    """

    request: Arguments
    original_request: Arguments
    has_private_fields: bool = False
    route_locality: Literal["loopback", "private", "remote"] | None = None
    effort_carrier: EffortCarrier | None = None
    effort: str | None = None
    reasoning_enabled: bool | None = None
    base_url: str | None = None
    task_id: TaskId | None = None
    session_id: SessionId | None = None
    turn_id: TurnId | None = None
    api_request_id: ApiRequestId | None = None
    platform: str | None = None
    model: str | None = None
    provider: str | None = None
    api_mode: str | None = None
    api_call_count: int | None = None
    middleware_trace: list[Arguments] | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class ModelExecution(ModelRequest):
    """One physical model attempt, including the request rewrite trace."""


@dataclass(frozen=True, slots=True, kw_only=True)
class _Trace:
    source: str | None = None
    reason: str | None = None
    name: str | None = None


@dataclass(frozen=True, slots=True)
class ReplaceArgs(_Trace):
    """Replace the complete tool argument object before validation and approval."""

    args: Mapping[str, InputJson]


@dataclass(frozen=True, slots=True)
class BlockRequest:
    """Refuse this model request before any provider attempt, including fallback."""

    message: str


@dataclass(frozen=True, slots=True)
class EffortEdit:
    """Set or remove effort in one reasoning carrier. None removes the effort key.

    Omit the carrier to follow the current request. Only nested reasoning supports enabled.
    """

    effort: Effort | None
    carrier: EffortCarrier | None = None
    enabled: bool | None = None


@dataclass(frozen=True, slots=True)
class ReplaceRequest(_Trace):
    """Replace the visible model fields while retaining private transport options.

    On a local model route, `extra_headers` may add `x-initiator` (`user` or `agent`),
    `x-hermes-request-id` (this API request ID), `x-<router>-client` (`hermes`) or
    `x-<router>-session-id` (this session ID). The plugin's own `x-<namespace>-client`,
    `-session`, `-turn` and `-request-id` tags may replace stale values when the new
    values match Hermes's current attribution. Other existing headers take precedence.
    """

    request: Mapping[str, InputJson]
    reasoning: EffortEdit | None = None


@dataclass(frozen=True, slots=True)
class Return:
    """Substitute a tool result, with or without running the tool first."""

    value: InputJson


@dataclass(frozen=True, slots=True)
class Unavailable:
    """An opaque result can be forwarded but not inspected."""


@dataclass(frozen=True, slots=True)
class Forward:
    """Detached result view. Return this instance to forward the original object."""

    value: Json | Unavailable
    lossy: bool = False
    """True when a non-JSON tool result is shown as text. Forwarding still preserves the original."""

    def __post_init__(self) -> None:
        if not isinstance(self.value, Unavailable):
            object.__setattr__(self, "value", thaw(self.value))


class Next(Protocol):
    """Run the rest of this invocation once, optionally replacing visible inputs."""

    def __call__(
        self, replacement: Mapping[str, InputJson] | None = None, /
    ) -> Forward:
        """Continue the call. `None` keeps the current input; a mapping replaces every visible field."""
        ...


class DownstreamFailed(Exception):
    """Execution failed. Hermes retains the original exception, not its wire copy."""


_Handler_co = TypeVar("_Handler_co", bound=Callable[..., object], covariant=True)


@dataclass(frozen=True, slots=True)
class Middleware(Generic[_Handler_co]):
    """A typed registration target for Plugin.middleware."""

    name: str
    event: type[ToolRequest | ModelRequest]
    execution: bool


tool_request: Middleware[
    Callable[[MiddlewareContext, ToolRequest], ReplaceArgs | None]
] = Middleware("tool_request", ToolRequest, False)
"""Rewrite arguments before policy checks, or return None to abstain."""
llm_request: Middleware[
    Callable[[MiddlewareContext, ModelRequest], BlockRequest | ReplaceRequest | None]
] = Middleware("llm_request", ModelRequest, False)
"""Rewrite visible model inputs, block the request, or return None to abstain."""
tool_execution: Middleware[
    Callable[[MiddlewareContext, ToolExecution, Next], Forward | Return]
] = Middleware("tool_execution", ToolExecution, True)
"""Wrap or substitute a tool dispatch."""
llm_execution: Middleware[
    Callable[[MiddlewareContext, ModelExecution, Next], Forward]
] = Middleware("llm_execution", ModelExecution, True)
"""Wrap a model attempt and forward the provider-owned reply unchanged."""

_TARGETS = MappingProxyType({
    target.name: target
    for target in (tool_request, llm_request, tool_execution, llm_execution)
})
