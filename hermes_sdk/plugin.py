"""Typed declarations for tools and model events."""

import json
import sys
from collections.abc import Callable
from dataclasses import dataclass
from inspect import (
    Parameter,
    getdoc,
    isasyncgenfunction,
    iscoroutinefunction,
    isgeneratorfunction,
    signature,
)
from types import FunctionType, MethodType, SimpleNamespace
from typing import Any, TypeVar, get_type_hints, overload

from pydantic import BaseModel, ConfigDict, TypeAdapter, ValidationError, create_model

from .events import HookContext, ModelOutput, ToolCall
from .hooks import Hook, OutputHook, model
from .services import SetupContext

if sys.version_info >= (3, 14):
    from annotationlib import Format

OutputHandler = Callable[[HookContext, ModelOutput], str | None]
_F = TypeVar("_F", bound=Callable[..., object])
Setup = Callable[[SetupContext], Callable[[], None] | None]
_Setup = TypeVar("_Setup", bound=Setup)
_Output = TypeVar("_Output", bound=OutputHandler)


class ToolParams(BaseModel):
    """Group the model's inputs in one strict object. Field aliases are the public argument names."""

    model_config = ConfigDict(
        strict=True, extra="forbid", allow_inf_nan=False, validate_default=True
    )


def _parameters(fn: Callable[..., object]) -> tuple[str, list[Parameter]]:
    function = fn.__func__ if isinstance(fn, MethodType) else fn
    if not isinstance(function, FunctionType):
        raise TypeError("Use a named function or bound method")
    name = function.__name__
    if iscoroutinefunction(fn) or isasyncgenfunction(fn) or isgeneratorfunction(fn):
        raise TypeError(f"{name}: expected a synchronous function returning a value")
    if sys.version_info >= (3, 14):
        sig = signature(fn, annotation_format=Format.FORWARDREF)
    else:
        sig = signature(fn)
    inputs = {
        p.name: p.annotation
        for p in sig.parameters.values()
        if p.annotation is not Parameter.empty
    }
    # The return type may be imported under TYPE_CHECKING and never exists at runtime.
    try:
        hints = get_type_hints(
            SimpleNamespace(__annotations__=inputs),
            function.__globals__,
            include_extras=True,
        )
    except NameError as exc:
        raise TypeError(f"{name}: cannot resolve input annotation: {exc}") from exc
    return name, [
        p.replace(annotation=hints.get(p.name, Parameter.empty))
        for p in sig.parameters.values()
    ]


def _validate_fields(name: str, params: type[ToolParams]) -> None:
    names = set()
    for key, field in params.model_fields.items():
        alias = field.validation_alias or key
        if not isinstance(alias, str) or alias in names:
            raise TypeError(f"{name}: {key} needs a unique string alias")
        if alias == "ctx":
            raise TypeError(f"{name}: ctx is reserved for the first ToolCall parameter")
        names.add(alias)
        if field.is_required() or field.default_factory is not None:
            continue
        adapter = TypeAdapter(field.rebuild_annotation())
        try:
            adapter.validate_python(field.default, strict=True)
            json.dumps(field.default, allow_nan=False)
        except (ValidationError, ValueError, TypeError) as exc:
            raise TypeError(f"{name}: invalid default for {key}") from exc


@dataclass(frozen=True, slots=True)
class Tool:
    name: str
    description: str
    function: Callable[..., object]
    context: bool
    params: type[ToolParams]
    grouped: str | None
    available: Callable[[], bool] | None

    @property
    def schema(self) -> dict[str, object]:
        schema = self.params.model_json_schema()
        schema.pop("title", None)
        schema.setdefault("required", [])
        for field in schema.get("properties", {}).values():
            field.pop("title", None)
        return {"description": self.description, "parameters": schema}

    def parse(self, arguments: dict[str, object]) -> ToolParams:
        try:
            return self.params.model_validate(arguments)
        except ValidationError as exc:
            first = exc.errors(include_input=False, include_url=False)[0]
            path = ".".join(map(str, first["loc"]))
            raise TypeError(f"{self.name}: {path}: {first['msg']}") from exc

    def validate(self, arguments: dict[str, object]) -> None:
        self.parse(arguments)

    def invoke(self, call: ToolCall, arguments: dict[str, object]) -> object:
        values = self.parse(arguments)
        kwargs = {self.grouped: values} if self.grouped else dict(values)
        return self.function(*((call,) if self.context else ()), **kwargs)


def _declare(fn: Callable[..., object], available: Callable[[], bool] | None) -> Tool:
    name, fields = _parameters(fn)
    context = bool(fields and fields[0].annotation is ToolCall)
    if context and fields.pop(0).kind not in (
        Parameter.POSITIONAL_ONLY,
        Parameter.POSITIONAL_OR_KEYWORD,
    ):
        raise TypeError(f"{name}: ToolCall must be the first positional parameter")
    inputs: dict[str, Any] = {}
    grouped = None
    for field in fields:
        kind = field.annotation
        if kind is ToolCall:
            raise TypeError(
                f"{name}: move {field.name}: ToolCall to the first position"
            )
        if field.kind is Parameter.POSITIONAL_ONLY:
            raise TypeError(f"{name}: {field.name} is positional-only; remove the /")
        if field.kind not in (Parameter.POSITIONAL_OR_KEYWORD, Parameter.KEYWORD_ONLY):
            raise TypeError(
                f"{name}: replace variadic {field.name} with named parameters"
            )
        if kind is Parameter.empty or field.name.startswith("_"):
            raise TypeError(
                f"{name}: {field.name} needs a public name and an input annotation"
            )
        if isinstance(kind, type) and issubclass(kind, ToolParams):
            if len(fields) != 1 or field.default is not Parameter.empty:
                raise TypeError(
                    f"{name}: {field.name} must be the only model input; set defaults on its fields"
                )
            grouped = field.name
            params = kind
            break
        inputs[field.name] = (
            kind,
            ... if field.default is Parameter.empty else field.default,
        )
    else:
        params = create_model(name, __base__=ToolParams, **inputs)
    _validate_fields(name, params)
    return Tool(name, getdoc(fn) or name, fn, context, params, grouped, available)


def _check_availability(available: Callable[[], bool] | None) -> None:
    if available is not None:
        if (
            iscoroutinefunction(available)
            or isgeneratorfunction(available)
            or isasyncgenfunction(available)
        ):
            raise TypeError("available must be a synchronous predicate")
        signature(available).bind()


_Event = TypeVar("_Event")
_Answer = TypeVar("_Answer")
Handler = Callable[[HookContext, _Event], _Answer]


@dataclass(frozen=True, slots=True)
class Subscription:
    hook: Hook[Any, Any]
    callback: Handler[Any, Any]
    hold_stream: bool


class Plugin:
    """Export a module-level `plugin` to declare tools and event handlers."""

    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}
        self._subscriptions: list[Subscription] = []
        self._setup: Setup | None = None

    def include(self, group: "Plugin") -> None:
        """Copy a feature's declarations in order. Only the root plugin owns setup."""
        if group is self or group._setup is not None:
            raise ValueError("Include a separate feature group without setup")
        duplicate = self._tools.keys() & group._tools.keys()
        if duplicate:
            raise ValueError(f"Duplicate tools: {sorted(duplicate)}")
        if any(item in self._subscriptions for item in group._subscriptions):
            raise ValueError("Duplicate event handler")
        self._tools.update(group._tools)
        self._subscriptions.extend(group._subscriptions)

    def setup(self, fn: _Setup) -> _Setup:
        """Run once at profile activation. Return optional cleanup for orderly unload."""
        if self._setup is not None:
            raise ValueError("Only one setup function is allowed per plugin")
        name, fields = _parameters(fn)
        if len(fields) != 1 or fields[0].annotation not in (
            Parameter.empty,
            SetupContext,
        ):
            raise TypeError(f"{name}: setup expects (ctx: SetupContext)")
        signature(fn).bind(None)
        self._setup = fn
        return fn

    @property
    def initializer(self) -> Setup | None:
        return self._setup

    @property
    def tools(self) -> tuple[Tool, ...]:
        return tuple(self._tools.values())

    @property
    def subscriptions(self) -> tuple[Subscription, ...]:
        return tuple(self._subscriptions)

    @overload
    def tool(self, fn: _F, *, available: Callable[[], bool] | None = None) -> _F: ...

    @overload
    def tool(
        self, *, available: Callable[[], bool] | None = None
    ) -> Callable[[_F], _F]: ...

    def tool(
        self, fn: _F | None = None, *, available: Callable[[], bool] | None = None
    ) -> Callable[..., object]:
        """Declare a tool. Hermes supplies the first ToolCall and checks availability when listing tools."""
        _check_availability(available)

        def declare(callback: Callable[..., object]) -> Callable[..., object]:
            tool = _declare(callback, available)
            if tool.name in self._tools:
                raise ValueError(f"Duplicate tool: {tool.name}")
            self._tools[tool.name] = tool
            return callback

        return declare if fn is None else declare(fn)

    @overload
    def on(
        self, event: OutputHook, *, hold_stream: bool = False
    ) -> Callable[[_Output], _Output]: ...

    @overload
    def on(
        self, event: Hook[_Event, _Answer]
    ) -> Callable[[Handler[_Event, _Answer]], Handler[_Event, _Answer]]: ...

    def on(
        self, event: Hook[Any, Any], *, hold_stream: bool = False
    ) -> Callable[..., Any]:
        """Subscribe to a domain event. A held response waits for the output transforms before delivery."""
        if not isinstance(event, Hook):
            raise TypeError("Select a hook from a domain, such as model.output")
        if hold_stream and event is not model.output:
            raise ValueError("Only model.output can hold the stream")

        def subscribe(fn: Handler[Any, Any]) -> Handler[Any, Any]:
            name, fields = _parameters(fn)
            if len(fields) != 2 or any(
                field.kind
                not in (Parameter.POSITIONAL_ONLY, Parameter.POSITIONAL_OR_KEYWORD)
                or field.annotation not in (Parameter.empty, expected)
                for field, expected in zip(fields, (HookContext, event.event))
            ):
                raise TypeError(
                    f"{name}: expected (ctx: HookContext, event: {event.event.__name__})"
                )
            self._subscriptions.append(Subscription(event, fn, hold_stream))
            return fn

        return subscribe

    def owns(self, callback: Callable[..., object]) -> bool:
        """Whether this callback is already part of the declaration."""
        return (
            self._setup is callback
            or any(t.function is callback for t in self._tools.values())
            or any(item.callback is callback for item in self._subscriptions)
        )

    def declarations(self) -> dict[str, list[str]]:
        """Names to publish with the package, independent of current availability."""
        return {
            "provides_tools": sorted(self._tools),
            "provides_hooks": sorted({item.hook.name for item in self._subscriptions}),
        }
