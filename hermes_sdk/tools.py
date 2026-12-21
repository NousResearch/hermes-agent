"""Tool inputs, schema construction and validated invocation."""

import json
import sys
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field as dataclass_field, fields as dataclass_fields, is_dataclass
from functools import wraps
from inspect import (
    Parameter,
    Signature,
    currentframe,
    getdoc,
    isasyncgenfunction,
    iscoroutinefunction,
    isgeneratorfunction,
)
from types import (
    FunctionType,
    MappingProxyType,
    MethodType,
    NoneType,
    SimpleNamespace,
    UnionType,
)
from typing import (
    Annotated,
    Any,
    NewType,
    Union,
    get_args,
    get_origin,
    get_type_hints,
    is_typeddict,
)
from pydantic import BaseModel, ConfigDict, TypeAdapter, ValidationError, create_model
from pydantic.fields import FieldInfo
from .invocation import ToolCall
from .services import Services

_ext_is_typeddict: Callable[[object], bool] | None
try:
    from typing_extensions import is_typeddict as _ext_is_typeddict
except ImportError:
    _ext_is_typeddict = None

if sys.version_info >= (3, 14):
    from annotationlib import Format


@dataclass(frozen=True, slots=True)
class ToolError:
    """Report an expected failure to the model. `details` adds JSON fields beside `error`."""

    message: str
    details: Mapping[str, str | int | float | bool | None] = dataclass_field(default_factory=lambda: MappingProxyType({}))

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


def _enclosing_locals(globalns: Mapping[str, object] | None) -> dict[str, object]:
    """Collect enclosing local bindings matching *globalns* (or any frame when None)."""
    scopes: list[dict[str, object]] = []
    frame = currentframe()
    try:
        frame = frame.f_back if frame is not None else None
        steps = 0
        while frame is not None and steps < 16:
            if (
                globalns is None or frame.f_globals is globalns
            ) and frame.f_locals is not frame.f_globals:
                scopes.append(dict(frame.f_locals))
            frame = frame.f_back
            steps += 1
    finally:
        del frame
    merged: dict[str, object] = {}
    for scope in reversed(scopes):
        merged.update(scope)
    return merged


def _caller_locals(function: FunctionType) -> dict[str, object]:
    """Collect enclosing local bindings from the same module globals and closure."""
    merged = _enclosing_locals(function.__globals__)
    if function.__closure__:
        for var, cell in zip(function.__code__.co_freevars, function.__closure__):
            try:
                merged[var] = cell.cell_contents
            except ValueError:
                continue
    return merged


def _field_key(name: str, field: FieldInfo) -> str:
    if isinstance(field.validation_alias, str):
        return field.validation_alias
    return field.alias or name


def _unwrap_annotation(annotation: object) -> object:
    while True:
        if isinstance(annotation, NewType):
            annotation = annotation.__supertype__
            continue
        if get_origin(annotation) is Annotated:
            args = get_args(annotation)
            if args:
                annotation = args[0]
                continue
        return annotation


def _is_typeddict(tp: object) -> bool:
    if is_typeddict(tp):
        return True
    return _ext_is_typeddict is not None and _ext_is_typeddict(tp)


def _structured_field_annotations(kind: type[Any]) -> tuple[object, ...]:
    if issubclass(kind, BaseModel):
        return tuple(field.rebuild_annotation() for field in kind.model_fields.values())
    if not (is_dataclass(kind) or _is_typeddict(kind)):
        return ()
    mod = sys.modules.get(kind.__module__)
    globalns = vars(mod) if mod is not None else None
    try:
        hints = get_type_hints(kind, globalns, include_extras=True)
    except NameError:
        localns = _enclosing_locals(globalns)
        localns.setdefault(kind.__name__, kind)
        try:
            hints = get_type_hints(kind, globalns, localns, include_extras=True)
        except (NameError, TypeError):
            return ()
    except TypeError:
        return ()
    if is_dataclass(kind):
        names = {field.name for field in dataclass_fields(kind)}
        return tuple(hints[name] for name in names if name in hints)
    return tuple(hints.values())


def _contains_bytes(
    annotation: object, seen: set[int] | frozenset[int] = frozenset()
) -> bool:
    unwrapped = _unwrap_annotation(annotation)
    if isinstance(unwrapped, (bytes, bytearray, memoryview)):
        return True
    if not isinstance(unwrapped, type) and (alias_value := getattr(unwrapped, "__value__", None)) is not None:
        alias_id = id(unwrapped)
        if alias_id in seen:
            return False
        return _contains_bytes(alias_value, seen | {alias_id})
    if isinstance(unwrapped, type):
        if issubclass(unwrapped, (bytes, bytearray, memoryview)):
            return True
        if (
            issubclass(unwrapped, BaseModel)
            or is_dataclass(unwrapped)
            or _is_typeddict(unwrapped)
        ):
            type_id = id(unwrapped)
            if type_id in seen:
                return False
            next_seen = seen | {type_id}
            return any(
                _contains_bytes(field_ann, next_seen)
                for field_ann in _structured_field_annotations(unwrapped)
            )
    origin = get_origin(unwrapped)
    if origin is not None and _contains_bytes(origin, seen):
        return True
    return any(
        arg is not Ellipsis and _contains_bytes(arg, seen)
        for arg in get_args(unwrapped)
    )


def _normalize_json_input(value: object, depth: int = 0) -> object:
    if depth > 64:
        raise ValueError("arguments exceed maximum nesting depth")
    if isinstance(value, str):
        return str.__str__(value)
    if isinstance(value, Mapping):
        normalized: dict[str, object] = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise TypeError(f"object keys must be strings; got {_received(key)}")
            plain = str.__str__(key)
            if plain in normalized:
                raise ValueError(f"duplicate key {plain!r}")
            normalized[plain] = _normalize_json_input(item, depth + 1)
        return normalized
    if isinstance(value, (list, tuple)):
        return [_normalize_json_input(item, depth + 1) for item in value]
    return value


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
    target = SimpleNamespace(__annotations__=inputs)
    try:
        hints = get_type_hints(target, function.__globals__, include_extras=True)
    except NameError:
        localns = _caller_locals(function)
        try:
            hints = get_type_hints(
                target, function.__globals__, localns, include_extras=True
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
        annotation = field.rebuild_annotation()
        if _contains_bytes(annotation):
            raise TypeError(
                f"{name}: {key} cannot use bytes; pass a base64-encoded str instead"
            )
        if field.is_required() or field.default_factory is not None:
            continue
        adapter: TypeAdapter[object] = TypeAdapter(annotation)
        try:
            validated = adapter.validate_python(field.default, strict=True)
            serialized = (
                validated.model_dump(mode="json")
                if isinstance(validated, BaseModel)
                else adapter.dump_python(validated, mode="json")
            )
            json.dumps(serialized, allow_nan=False)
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

    def parse(self, arguments: Mapping[str, object]) -> ToolParams:
        """Validate the model's arguments. Field descriptions explain each refusal."""
        if not isinstance(arguments, Mapping):
            raise ArgumentError(
                self.name,
                (
                    f"arguments: Input should be a valid dictionary; got {_received(arguments)}",
                ),
            )
        try:
            normalized = _normalize_json_input(arguments)
        except (TypeError, ValueError) as exc:
            raise ArgumentError(self.name, (f"arguments: {exc}",)) from exc
        if isinstance(normalized, dict) and "ctx" in normalized:
            raise ArgumentError(self.name, ("ctx: supplied by Hermes",))
        try:
            encoded = json.dumps(normalized, allow_nan=False)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ArgumentError(self.name, (f"arguments: {exc}",)) from exc
        try:
            return self.params.model_validate_json(encoded)
        except ValidationError as exc:
            hints = {
                _field_key(name, field): field.description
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

    def validate(self, arguments: Mapping[str, object]) -> None:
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
        if _contains_bytes(kind):
            raise TypeError(
                f"{name}: {field.name} cannot use bytes; pass a base64-encoded str instead"
            )
        inputs[field.name] = (
            kind,
            ... if field.default is Parameter.empty else field.default,
        )
    else:
        params = create_model(name, __base__=ToolParams, **inputs)
    if not params.__pydantic_complete__:
        function = fn.__func__ if isinstance(fn, MethodType) else fn
        if isinstance(function, FunctionType):
            params.model_rebuild(_types_namespace=_caller_locals(function))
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


def _is_services_annotation(annotation: object) -> bool:
    unwrapped = _unwrap_annotation(annotation)
    if unwrapped is Services:
        return True
    if isinstance(unwrapped, str):
        text = unwrapped.strip()
        if text.startswith(("Optional[", "typing.Optional[")) and text.endswith("]"):
            inner = text.split("[", 1)[1][:-1].strip().strip("'\"")
            return inner == "Services"
        parts = [
            part.strip().strip("'\"")
            for part in text.split("|")
            if part.strip().strip("'\"") not in ("None", "NoneType")
        ]
        return bool(parts) and all(part == "Services" for part in parts)
    forward = getattr(unwrapped, "__forward_arg__", None)
    if isinstance(forward, str):
        return _is_services_annotation(forward)
    if get_origin(unwrapped) in (Union, UnionType):
        arms = [arg for arg in get_args(unwrapped) if arg is not NoneType]
        return bool(arms) and all(_is_services_annotation(arg) for arg in arms)
    return False


def availability_check(predicate: Callable[..., bool]) -> Callable[[Services], bool]:
    """Normalize a declared predicate once, without running it during inspection."""
    if (
        iscoroutinefunction(predicate)
        or isgeneratorfunction(predicate)
        or isasyncgenfunction(predicate)
    ):
        raise TypeError("available must be a synchronous predicate")
    params = list(declaration(predicate).parameters.values())
    required = [
        p
        for p in params
        if p.default is Parameter.empty
        and p.kind not in (Parameter.VAR_POSITIONAL, Parameter.VAR_KEYWORD)
    ]
    if len(required) > 1 or (required and required[0].kind is Parameter.KEYWORD_ONLY):
        raise TypeError("available expects () or (services)")
    positional = [
        p
        for p in params
        if p.kind in (Parameter.POSITIONAL_ONLY, Parameter.POSITIONAL_OR_KEYWORD)
    ]
    has_varargs = any(p.kind is Parameter.VAR_POSITIONAL for p in params)
    single_optional_services = len(positional) == 1 and (
        positional[0].name == "services"
        or _is_services_annotation(positional[0].annotation)
    )
    if required or has_varargs or single_optional_services:
        return predicate

    @wraps(predicate)
    def zero_arg(services: Services) -> bool:
        del services
        return predicate()

    return zero_arg
