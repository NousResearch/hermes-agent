"""Tool inputs, schema construction and validated invocation."""

import json
import sys
from collections.abc import Callable, Hashable, Mapping, Sequence
from dataclasses import dataclass
from enum import Enum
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
    TypeGuard,
    Union,
    get_args,
    get_origin,
    get_type_hints,
)
from pydantic import BaseModel, ConfigDict, TypeAdapter, ValidationError, create_model
from pydantic.fields import FieldInfo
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


def _caller_locals(function: FunctionType) -> dict[str, object]:
    """Collect enclosing local bindings from the same module globals and closure."""
    scopes: list[dict[str, object]] = []
    frame = currentframe()
    try:
        if frame is not None:
            frame = frame.f_back
        steps = 0
        while frame is not None and steps < 16:
            if (
                frame.f_globals is function.__globals__
                and frame.f_locals is not frame.f_globals
            ):
                scopes.append(dict(frame.f_locals))
            frame = frame.f_back
            steps += 1
    finally:
        del frame
    merged: dict[str, object] = {}
    for scope in reversed(scopes):
        merged.update(scope)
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


def _needs_coercion(annotation: object, seen: frozenset[int] = frozenset()) -> bool:
    unwrapped = _unwrap_annotation(annotation)
    if isinstance(unwrapped, type):
        if issubclass(unwrapped, Enum) or unwrapped in (tuple, set, frozenset):
            return True
        if issubclass(unwrapped, BaseModel):
            model_id = id(unwrapped)
            if model_id in seen:
                return False
            next_seen = seen | {model_id}
            return any(
                _needs_coercion(field.rebuild_annotation(), next_seen)
                for field in unwrapped.model_fields.values()
            )
    origin = get_origin(unwrapped)
    if origin in (tuple, set, frozenset):
        return True
    if origin in (Union, UnionType, list, Sequence, dict, Mapping):
        return any(
            arg is not Ellipsis and _needs_coercion(arg, seen)
            for arg in get_args(unwrapped)
        )
    return False


def _is_list_or_tuple(value: object) -> TypeGuard[list[object] | tuple[object, ...]]:
    return type(value) in (list, tuple)


def _is_collection_literal(
    value: object,
) -> TypeGuard[list[object] | tuple[object, ...] | set[object] | frozenset[object]]:
    return type(value) in (list, tuple, set, frozenset)


def _make_params(name: str, field_defs: Mapping[str, Any]) -> type[ToolParams]:
    return create_model(name, __base__=ToolParams, **field_defs)


def _validates_strict(annotation: object, value: object) -> bool:
    probe = _make_params("_Probe", {"value": (annotation, ...)})
    try:
        probe.model_validate({"value": value})
        return True
    except ValidationError:
        return False


def _coerce_enum(enum_cls: type[Enum], value: object) -> object:
    if isinstance(value, enum_cls):
        return value
    for member in enum_cls:
        if type(member.value) is type(value) and member.value == value:
            return member
    return value


def _coerce_tuple(value: object, args: tuple[object, ...], depth: int) -> object:
    if not _is_list_or_tuple(value):
        return value
    if not args:
        return tuple(value)
    if len(args) == 2 and args[1] is Ellipsis:
        return tuple(_coerce_value(item, args[0], depth + 1) for item in value)
    if args == ((),):
        return () if not value else value
    return tuple(
        _coerce_value(item, args[idx], depth + 1) if idx < len(args) else item
        for idx, item in enumerate(value)
    )


def _coerce_set(
    value: object,
    target: type[set[object]] | type[frozenset[object]],
    args: tuple[object, ...],
    depth: int,
) -> object:
    if not _is_collection_literal(value):
        return value
    elem_type = _unwrap_annotation(args[0]) if args else object
    items = [_coerce_value(item, args[0] if args else object, depth + 1) for item in value]
    seen: dict[object, type] = {}
    for item in items:
        try:
            prev = seen.get(item)
        except TypeError:
            return value
        if prev is None:
            seen[item] = type(item)
        elif prev is not type(item):
            if (prev is bool or type(item) is bool) or not (
                elem_type is float and {prev, type(item)} == {int, float}
            ):
                return value
    return target(items)


def _coerce_union(value: object, args: tuple[object, ...], depth: int) -> object:
    if value is None and NoneType in args:
        return None
    for branch in args:
        if branch is NoneType:
            continue
        candidate = _coerce_value(value, branch, depth + 1)
        if candidate is not value and _validates_strict(branch, candidate):
            return candidate
        if candidate is value and _validates_strict(branch, value):
            return value
    return value


def _coerce_mapping(value: object, args: tuple[object, ...], depth: int) -> object:
    if not isinstance(value, Mapping) or len(args) != 2:
        return value
    key_type, val_type = args
    result: dict[object, object] = {}
    for key, item in value.items():
        new_key = _coerce_value(key, key_type, depth + 1)
        if not isinstance(new_key, Hashable):
            new_key = key
        result[new_key] = _coerce_value(item, val_type, depth + 1)
    return result


def _coerce_model(
    model: type[BaseModel], arguments: Mapping[str, object], depth: int
) -> dict[str, object]:
    if depth > 64:
        return dict(arguments)
    updated = dict(arguments)
    for name, field in model.model_fields.items():
        key = _field_key(name, field)
        if key not in updated:
            continue
        annotation = field.rebuild_annotation()
        if _needs_coercion(annotation):
            updated[key] = _coerce_value(updated[key], annotation, depth + 1)
    return updated


def _coerce_value(value: object, annotation: object, depth: int) -> object:
    if depth > 64:
        return value
    unwrapped = _unwrap_annotation(annotation)
    if isinstance(unwrapped, type):
        if issubclass(unwrapped, Enum):
            return _coerce_enum(unwrapped, value)
        if issubclass(unwrapped, BaseModel):
            return (
                _coerce_model(unwrapped, value, depth + 1)
                if isinstance(value, Mapping)
                else value
            )
    origin, args = get_origin(unwrapped), get_args(unwrapped)
    if origin in (Union, UnionType):
        return _coerce_union(value, args, depth)
    if origin is tuple or unwrapped is tuple:
        return _coerce_tuple(value, args, depth)
    if origin in (set, frozenset) or unwrapped in (set, frozenset):
        target = frozenset if (origin is frozenset or unwrapped is frozenset) else set
        return _coerce_set(value, target, args, depth)
    if origin in (list, Sequence) and isinstance(value, list) and args:
        return [_coerce_value(item, args[0], depth + 1) for item in value]
    if origin in (dict, Mapping):
        return _coerce_mapping(value, args, depth)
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
        if field.is_required() or field.default_factory is not None:
            continue
        adapter: TypeAdapter[object] = TypeAdapter(field.rebuild_annotation())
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
        if "ctx" in arguments:
            raise ArgumentError(self.name, ("ctx: supplied by Hermes",))
        payload = (
            _coerce_model(self.params, arguments, 0)
            if _needs_coercion(self.params)
            else arguments
        )
        try:
            return self.params.model_validate(payload)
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
    inputs: dict[str, tuple[object, object]] = {}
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
        params = _make_params(name, inputs)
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
