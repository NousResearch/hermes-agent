"""Tool inputs, schema construction and validated invocation."""

import json
import sys
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from inspect import (
    Parameter,
    getdoc,
    isasyncgenfunction,
    iscoroutinefunction,
    isgeneratorfunction,
    Signature,
)
from types import FunctionType, MappingProxyType, MethodType, SimpleNamespace
from typing import Any, get_type_hints
from pydantic import BaseModel, ConfigDict, TypeAdapter, ValidationError, create_model
from .invocation import ToolCall
from .services import Services

if sys.version_info >= (3, 14):
    from annotationlib import Format


@dataclass(frozen=True, slots=True)
class ToolError:
    """Report an expected failure to the model. `details` adds JSON fields beside `error`."""

    message: str
    details: Mapping[str, str | int | float | bool | None] = MappingProxyType({})

    def __post_init__(self) -> None:
        if not isinstance(self.message, str) or not self.message.strip():
            raise ValueError("ToolError needs a message")
        if "error" in self.details:
            raise ValueError("details cannot replace error")


class ArgumentError(TypeError):
    """The model's arguments do not match the declared inputs. The tool did not run."""

    def __init__(self, tool: str, problems: tuple[str, ...]) -> None:
        self.tool = tool
        self.problems = problems
        super().__init__(f"{tool}: invalid arguments. {'; '.join(problems)}.")


def _received(value: object) -> str:
    shown = repr(value)
    return f"{type(value).__name__} {shown if len(shown) <= 40 else shown[:37] + '...'}"


class ToolParams(BaseModel):
    """Group the model's inputs in one strict object. Field aliases are the public argument names."""

    model_config = ConfigDict(
        strict=True, extra="forbid", allow_inf_nan=False, validate_default=True
    )


def declaration(fn: Callable[..., object]) -> Signature:
    """Read a plugin declaration once without evaluating an optional return annotation."""
    if sys.version_info >= (3, 14):
        return Signature.from_callable(fn, annotation_format=Format.FORWARDREF)
    return Signature.from_callable(fn)


def parameters(fn: Callable[..., object]) -> tuple[str, list[Parameter]]:
    function = fn.__func__ if isinstance(fn, MethodType) else fn
    if not isinstance(function, FunctionType):
        raise TypeError("Use a named function or bound method")
    name = function.__name__
    if iscoroutinefunction(fn) or isasyncgenfunction(fn) or isgeneratorfunction(fn):
        raise TypeError(f"{name}: expected a synchronous function returning a value")
    sig = declaration(fn)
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
    available: Callable[[Services], bool] | None
    toolset: str | None
    emoji: str
    requires_env: tuple[str, ...]
    summary: str = ""

    @property
    def schema(self) -> dict[str, object]:
        schema = self.params.model_json_schema()
        schema.pop("title", None)
        schema.setdefault("required", [])
        for field in schema.get("properties", {}).values():
            field.pop("title", None)
        return {"description": self.description, "parameters": schema}

    def parse(self, arguments: dict[str, object]) -> ToolParams:
        """Validate the model's arguments. Field descriptions explain each refusal."""
        if "ctx" in arguments:
            raise ArgumentError(self.name, ("ctx: supplied by Hermes",))
        try:
            return self.params.model_validate(arguments)
        except ValidationError as exc:
            hints = {
                field.alias or name: field.description
                for name, field in self.params.model_fields.items()
                if field.description
            }
            problems = []
            for error in exc.errors(include_url=False)[:8]:
                path = ".".join(map(str, error["loc"])) or "arguments"
                hint = hints.get(str(error["loc"][0])) if error["loc"] else None
                text = f"{path}: {error['msg'].removeprefix('Value error, ')}"
                if hint:
                    text += f" ({hint})"
                if error["type"] != "missing":
                    text += f"; got {_received(error['input'])}"
                problems.append(text)
            raise ArgumentError(self.name, tuple(problems)) from exc

    def validate(self, arguments: dict[str, object]) -> None:
        self.parse(arguments)

    def run(self, call: ToolCall, values: ToolParams) -> object:
        """Call the plugin with arguments that `parse` accepted."""
        kwargs = {self.grouped: values} if self.grouped else dict(values)
        return self.function(*((call,) if self.context else ()), **kwargs)


def declare_tool(
    fn: Callable[..., object],
    available: Callable[[Services], bool] | None,
    toolset: str | None,
    emoji: str,
    requires_env: tuple[str, ...],
    *, summary: str = "",
) -> Tool:
    name, fields = parameters(fn)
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
    return Tool(
        name,
        getdoc(fn) or name,
        fn,
        context,
        params,
        grouped,
        available,
        toolset=toolset,
        emoji=emoji,
        requires_env=requires_env,
        summary=summary,
    )


def availability_check(predicate: Callable[..., bool]) -> Callable[[Services], bool]:
    """Normalize a declared predicate once, without running it during inspection."""
    if (
        iscoroutinefunction(predicate)
        or isgeneratorfunction(predicate)
        or isasyncgenfunction(predicate)
    ):
        raise TypeError("available must be a synchronous predicate")
    required = [p for p in declaration(predicate).parameters.values()
                if p.default is Parameter.empty and p.kind not in (Parameter.VAR_POSITIONAL, Parameter.VAR_KEYWORD)]
    if not required:
        return lambda services: predicate()
    if len(required) != 1 or required[0].kind is Parameter.KEYWORD_ONLY:
        raise TypeError("available expects () or (services)")
    return predicate
