"""Inert declarations and the adapter to the existing register(ctx) protocol."""

from __future__ import annotations

import inspect
import json
import math
from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
from copy import deepcopy
from dataclasses import dataclass, field
from functools import wraps
from pathlib import Path
from types import UnionType
from typing import (
    TYPE_CHECKING,
    Any,
    Awaitable,
    Callable,
    Generator,
    Literal,
    Optional,
    TypeAlias,
    TypeVar,
    Union,
    get_args,
    get_origin,
    get_type_hints,
    overload,
)

from .services import Services
from .types import (
    ContractViolationError,
    HostRefusedError,
    PluginMetadata,
    StaleGenerationError,
    ToolError,
    ToolResult,
)

if TYPE_CHECKING:
    from .hooks import Event, Hook
    from .middleware import Around, Forward, Next, Return, Rewrite

E = TypeVar("E", bound="Event")
R = TypeVar("R")
M = TypeVar("M")
P = TypeVar("P")
V = TypeVar("V")
Handler: TypeAlias = Callable[..., Any]
F = TypeVar("F", bound=Handler)
Schema: TypeAlias = dict[str, Any]


@dataclass(frozen=True, slots=True)
class Declaration:
    kind: str
    name: str
    handler: Handler
    schema: Schema | None = None
    hold: bool = False
    options: dict[str, Any] = field(default_factory=dict)


class _Generation:
    def __init__(self, ctx: Any):
        self.ctx = ctx
        self.active = True
        self.cleanup = ExitStack()

    def close(self) -> None:
        # Fence in-flight calls before any potentially slow author cleanup.
        self.active = False
        self.cleanup.close()


class _Invocation:
    def __init__(self, generation: _Generation):
        self.generation = generation
        self._services: Services | None = None
        self.active = False

    @property
    def services(self) -> Services:
        self.check()
        if self._services is None:
            self._services = Services(self.generation.ctx, self.check)
        return self._services

    def check(self) -> None:
        if not self.active or not self.generation.active or _scope.get() is not self:
            raise StaleGenerationError("plugin invocation has expired")

    @contextmanager
    def enter(self) -> Generator[None, None, None]:
        self.active = True
        token = _scope.set(self)
        try:
            self.check()
            yield
            self.check()
        finally:
            self.active = False
            _scope.reset(token)


_scope: ContextVar[Optional[_Invocation]] = ContextVar(
    "plugin_invocation", default=None
)


def current() -> Services:
    """Get services only during the current, still-loaded plugin invocation."""
    call = _scope.get()
    if call is None:
        raise StaleGenerationError("no plugin invocation")
    return call.services


def _active() -> bool:
    call = _scope.get()
    return call is not None and call.active and call.generation.active


def _name(fn: Handler) -> str:
    return getattr(fn, "__name__", type(fn).__name__)


def _is_async(fn: Handler) -> bool:
    return inspect.iscoroutinefunction(fn) or inspect.iscoroutinefunction(
        type(fn).__call__
    )


def _scoped(generation: _Generation, fn: Handler) -> Handler:
    # Preserve the signature (notably command keyword injection) and coroutine bit.
    if _is_async(fn):

        @wraps(fn)
        async def invoke_async(*args: Any, **kwargs: Any) -> Any:
            with _Invocation(generation).enter():
                return await fn(*args, **kwargs)

        return invoke_async

    @wraps(fn)
    def invoke(*args: Any, **kwargs: Any) -> Any:
        call = _Invocation(generation)
        with call.enter():
            result = fn(*args, **kwargs)
        if not inspect.isawaitable(result):
            return result

        # Legacy sync callbacks can return an awaitable. Do not leak an active
        # context to their caller between creating and awaiting it.
        async def finish() -> Any:
            if not generation.active and inspect.iscoroutine(result):
                result.close()
            with call.enter():
                return await result

        return finish()

    return invoke


_TYPES = {
    str: "string",
    bool: "boolean",
    int: "integer",
    float: "number",
    type(None): "null",
}


def _schema_type(hint: Any) -> Schema:
    origin = get_origin(hint) or hint
    args = get_args(hint)
    if hint is Any:
        return {}
    if hint in _TYPES:
        return {"type": _TYPES[hint]}
    if origin in (Union, UnionType) and len(args) == 2 and type(None) in args:
        inner = next(t for t in args if t is not type(None))
        return {"anyOf": [_schema_type(inner), {"type": "null"}]}
    if origin is Literal and args and all(type(x) in _TYPES for x in args):
        kinds = {type(x) for x in args}
        json.dumps(args, allow_nan=False)
        spec = _schema_type(type(args[0])) if len(kinds) == 1 else {}
        return {**spec, "enum": list(args)}
    if origin is list:
        return {"type": "array", "items": _schema_type(args[0]) if args else {}}
    if origin is dict and (not args or args[0] is str):
        return {
            "type": "object",
            "additionalProperties": _schema_type(args[1]) if args else {},
        }
    raise ContractViolationError(f"unsupported tool annotation: {hint!r}")


def _matches(value: Any, spec: Schema) -> bool:
    if "anyOf" in spec:
        return any(_matches(value, option) for option in spec["anyOf"])
    if "enum" in spec:
        return any(
            type(value) is type(choice) and value == choice for choice in spec["enum"]
        )
    kind = spec.get("type")
    if type(value) is list:
        return kind in (None, "array") and all(
            _matches(x, spec.get("items", {})) for x in value
        )
    if type(value) is dict:
        return kind in (None, "object") and all(
            type(k) is str and _matches(v, spec.get("additionalProperties", {}))
            for k, v in value.items()
        )
    if type(value) is float and not math.isfinite(value):
        return False
    if kind == "number" and type(value) is int:
        return True
    return type(value) in _TYPES and kind in (None, _TYPES[type(value)])


def _normalize_value(value: Any, spec: Schema) -> Any:
    """Project validated JSON numbers into floats without mutating caller data."""
    if "anyOf" in spec:
        option = next(part for part in spec["anyOf"] if _matches(value, part))
        return _normalize_value(value, option)
    kind = spec.get("type")
    if kind == "number" and type(value) is int:
        try:
            return float(value)
        except OverflowError as exc:
            raise ContractViolationError("number outside the float range") from exc
    if kind == "array":
        return [_normalize_value(item, spec["items"]) for item in value]
    if kind == "object":
        return {
            key: _normalize_value(item, spec["additionalProperties"])
            for key, item in value.items()
        }
    return value


def _parameters(fn: Handler, signature: inspect.Signature) -> Schema:
    hints = get_type_hints(fn)
    props: Schema = {}
    required = []
    for key, param in signature.parameters.items():
        if (
            param.kind not in (param.POSITIONAL_OR_KEYWORD, param.KEYWORD_ONLY)
            or key not in hints
        ):
            raise ContractViolationError(
                f"{_name(fn)}.{key}: expected a typed keyword parameter"
            )
        spec = _schema_type(hints[key])
        if param.default is param.empty:
            required.append(key)
        elif not _matches(param.default, spec):
            raise ContractViolationError(f"{_name(fn)}.{key}: incompatible default")
        else:
            spec["default"] = _normalize_value(deepcopy(param.default), spec)
        props[key] = spec
    return {
        "type": "object",
        "properties": props,
        "required": required,
        "additionalProperties": False,
    }


def _encode(result: Any) -> str:
    if isinstance(result, ToolResult):
        result = result.value
    if isinstance(result, ToolError):
        result = {
            "error": result.message,
            "code": result.code,
            "retryable": result.retryable,
        }
    if isinstance(result, str):
        return result
    try:
        return json.dumps(result, allow_nan=False)
    except (TypeError, ValueError, RecursionError) as exc:
        if inspect.iscoroutine(result):
            result.close()
        raise ContractViolationError("tool result must be JSON serializable") from exc


def _tool(
    fn: Handler, name: str, description: str | None, is_async: bool, options: Schema
) -> Declaration:
    signature = inspect.signature(fn)
    params = _parameters(fn, signature)
    schema = {
        "name": name,
        "description": description
        if description is not None
        else inspect.getdoc(fn) or name,
        "parameters": deepcopy(params),
    }

    def call(args: dict[str, Any]) -> Any:
        if type(args) is not dict:
            raise ContractViolationError(f"{name}: expected argument object")
        try:
            signature.bind(**args)
        except TypeError as exc:
            raise ContractViolationError(f"{name}: {exc}") from exc
        values = args.copy()
        for key, spec in params["properties"].items():
            if key not in values:
                values[key] = deepcopy(spec["default"])
            elif not _matches(values[key], spec):
                raise ContractViolationError(
                    f"{name}.{key}: invalid argument type or value"
                )
            else:
                values[key] = _normalize_value(values[key], spec)
        return fn(**values)

    def run(args: dict[str, Any], **_: Any) -> str:
        return _encode(call(args))

    async def run_async(args: dict[str, Any], **_: Any) -> str:
        result = call(args)
        return _encode(await result if inspect.isawaitable(result) else result)

    if is_async:
        options["is_async"] = True
    return Declaration(
        "tool", name, run_async if is_async else run, schema, options=options
    )


def _accepts(fn: Handler, keyword: str) -> bool:
    params = inspect.signature(fn).parameters
    return keyword in params or any(p.kind == p.VAR_KEYWORD for p in params.values())


def _adapt(d: Declaration) -> Handler:
    if d.kind == "hook":
        from . import hooks

        if _accepts(hooks.adapt, "active"):
            return hooks.adapt(d.name, d.handler, active=_active)
        return hooks.adapt(d.name, d.handler)
    if d.kind == "middleware":
        from . import middleware

        return middleware.adapt(d.name, d.handler, active=_active)
    return d.handler


_PROVIDER_REGISTRARS: dict[str, str] = {
    "tts": "register_tts_provider",
    "transcription": "register_transcription_provider",
    "browser": "register_browser_provider",
    "delegation": "register_delegation_provider",
    "terminal_env": "register_terminal_environment_provider",
    "memory": "register_memory_provider",
}


def _provider(ctx: Any, role: str, factory: Handler) -> Any:
    method_name = _PROVIDER_REGISTRARS.get(role)
    if method_name is None:
        raise HostRefusedError(f"unsupported provider role: {role}")
    register = getattr(ctx, "register_provider", None)
    if register is not None:
        return register(role, factory)
    # The native context has instance registrars, not a generic factory registry.
    registrar = getattr(ctx, method_name, None)
    if registrar is None:
        raise HostRefusedError(f"unsupported provider role: {role}")
    handle = registrar(factory())
    if handle is None and role != "memory":
        raise HostRefusedError(f"host refused provider: {role}")
    return handle


def _bind_native(generation: _Generation, d: Declaration, call: Handler) -> Any:
    ctx = generation.ctx
    if d.kind == "cli_command":
        setup = d.options["setup"]
        return ctx.register_cli_command(
            d.name,
            d.options["description"],
            _scoped(generation, setup) if setup else lambda parser: None,
            call,
        )
    if d.kind == "prompt_section":
        if hasattr(ctx, "register_prompt_section"):
            return ctx.register_prompt_section(d.name, call, **d.options)
        return ctx.register_system_prompt_section(d.name, call)
    if d.kind == "session_env":
        return ctx.register_session_env(list(d.options["names"]), call)
    if d.kind == "idle_task":
        return ctx.register_idle_task(
            d.name, call, interval_hours=d.options["interval_seconds"] / 3600.0
        )
    if d.kind in ("skill", "locale"):
        return getattr(ctx, f"register_{d.kind}")(d.name, d.options["path"])
    if d.kind == "provider":
        return _provider(ctx, d.name, call)
    return getattr(ctx, f"register_{d.kind}")(d.name, call, **d.options)


def _bind(generation: _Generation, d: Declaration) -> None:
    ctx = generation.ctx
    if d.kind == "unload":
        # Only this cleanup call gets a fresh lease; the original load is revoked.
        generation.cleanup.callback(_scoped(_Generation(ctx), d.handler))
        return
    call = _scoped(generation, _adapt(d))
    if d.kind == "tool":
        handle = ctx.register_tool(
            name=d.name, schema=deepcopy(d.schema), handler=call, **d.options
        )
    elif d.kind == "hook":
        handle = ctx.register_hook(d.name, call, hold_stream=d.hold)
    else:
        handle = _bind_native(generation, d, call)
    if handle is False or (handle is None and d.kind in ("tool", "command")):
        raise HostRefusedError(f"host refused {d.kind}: {d.name}")


def _noop() -> None:
    """Placeholder for content-only declarations."""


class Plugin:
    """Declare once at import, then expose ``register = plugin.register`` to the host."""

    def __init__(self, name: str, version: str = "0.0.0", description: str = ""):
        if not isinstance(name, str) or not name.strip():
            raise ValueError("plugin name is required")
        self.metadata = PluginMetadata(name, version, description)
        self._declarations: list[Declaration] = []

    @property
    def name(self) -> str:
        return self.metadata.name

    @property
    def version(self) -> str:
        return self.metadata.version

    @property
    def description(self) -> str:
        return self.metadata.description

    @property
    def declarations(self) -> tuple[Declaration, ...]:
        return tuple(self._declarations)

    def _add(self, item: Declaration) -> None:
        if not isinstance(item.name, str) or not item.name.strip():
            raise ValueError(f"{item.kind} name is required")
        if not callable(item.handler):
            raise TypeError(f"expected callable {item.kind}")
        if item.kind not in ("hook", "middleware", "unload", "session_env") and any(
            d.kind == item.kind and d.name == item.name for d in self._declarations
        ):
            raise ValueError(f"duplicate {item.kind}: {item.name}")
        self._declarations.append(item)

    @overload
    def tool(self, fn: F, /) -> F: ...

    @overload
    def tool(
        self,
        *,
        name: str | None = ...,
        description: str | None = ...,
        toolset: str | None = ...,
        override: bool = ...,
        default_platforms: tuple[str, ...] | list[str] = ...,
        is_async: bool | None = ...,
    ) -> Callable[[F], F]: ...

    def tool(
        self,
        fn: F | None = None,
        /,
        *,
        name: str | None = None,
        description: str | None = None,
        toolset: str | None = None,
        override: bool = False,
        default_platforms: tuple[str, ...] | list[str] = (),
        is_async: bool | None = None,
    ) -> F | Callable[[F], F]:
        """Infer a closed JSON schema; only declared, type-correct arguments reach the author."""

        def decorate(callback: F) -> F:
            if _is_async(callback) and is_async is False:
                raise TypeError("async tools cannot declare is_async=False")
            if inspect.isasyncgenfunction(callback) or inspect.isgeneratorfunction(
                callback
            ):
                raise TypeError("tools must return a value, not a generator")
            options: Schema = {"toolset": self.name if toolset is None else toolset}
            if override:
                options["override"] = True
            if default_platforms:
                if isinstance(default_platforms, str):
                    raise TypeError(
                        "default_platforms must be a sequence of platform names"
                    )
                options["default_platforms"] = tuple(default_platforms)
            self._add(
                _tool(
                    callback,
                    _name(callback) if name is None else name,
                    description,
                    _is_async(callback) if is_async is None else is_async,
                    options,
                )
            )
            return callback

        return decorate(fn) if fn is not None else decorate

    def _callback(
        self, kind: str, name: str, *, hold: bool = False, **options: Any
    ) -> Callable[[F], F]:
        def decorate(fn: F) -> F:
            self._add(Declaration(kind, name, fn, hold=hold, options=options))
            return fn

        return decorate

    def on(
        self, token: Hook[E, R], *, hold_stream: bool = False
    ) -> Callable[[Callable[[E], R | Awaitable[R]]], Callable[[E], R | Awaitable[R]]]:
        if hold_stream and token.name != "transform_llm_output":
            raise TypeError("only a reply transform can hold the stream")
        return self._callback("hook", token.name, hold=hold_stream)

    def rewrite(
        self, token: Rewrite[M, R]
    ) -> Callable[[Callable[[M], R | None]], Callable[[M], R | None]]:
        if not token.name.endswith("_request"):
            raise TypeError("expected request middleware")
        return self._callback("middleware", token.name)

    def around(
        self, token: Around[M, P, V]
    ) -> Callable[
        [Callable[[M, Next[P, V]], Return[V] | Forward[V]]],
        Callable[[M, Next[P, V]], Return[V] | Forward[V]],
    ]:
        if not token.name.endswith("_execution"):
            raise TypeError("expected execution middleware")
        return self._callback("middleware", token.name)

    def command(self, name: str, description: str = "") -> Callable[[F], F]:
        return self._callback("command", name, description=description)

    def cli_command(
        self, name: str, description: str = "", setup: Handler | None = None
    ) -> Callable[[F], F]:
        return self._callback("cli_command", name, description=description, setup=setup)

    def rpc(self, name: str) -> Callable[[F], F]:
        return self._callback("rpc", name)

    def prompt_section(self, name: str, priority: int = 0) -> Callable[[F], F]:
        return self._callback("prompt_section", name, priority=priority)

    @overload
    def session_env(self, fn: F, /) -> F: ...

    @overload
    def session_env(
        self, *, names: tuple[str, ...] | list[str]
    ) -> Callable[[F], F]: ...

    def session_env(
        self, fn: F | None = None, /, *, names: tuple[str, ...] | list[str] = ()
    ) -> F | Callable[[F], F]:
        """Declare a session resolver. Bare decorator declares the function name as its single key."""

        def decorate(callback: F) -> F:
            keys = tuple(names) or (_name(callback),)
            self._add(
                Declaration(
                    "session_env", _name(callback), callback, options={"names": keys}
                )
            )
            return callback

        return decorate(fn) if fn is not None else decorate

    def skill(self, name: str, path: str | Path) -> None:
        self._add(Declaration("skill", name, _noop, options={"path": Path(path)}))

    def locale(self, lang_id: str, path: str | Path) -> None:
        self._add(Declaration("locale", lang_id, _noop, options={"path": Path(path)}))

    def idle_task(self, name: str, interval_seconds: float = 3600) -> Callable[[F], F]:
        if (
            isinstance(interval_seconds, bool)
            or not math.isfinite(interval_seconds)
            or interval_seconds <= 0
        ):
            raise ValueError("idle interval must be finite and positive")
        return self._callback("idle_task", name, interval_seconds=interval_seconds)

    @overload
    def provider(self, role: str, factory: F) -> F: ...

    @overload
    def provider(self, role: str) -> Callable[[F], F]: ...

    def provider(self, role: str, factory: F | None = None) -> F | Callable[[F], F]:
        """Declare a factory without instantiating the provider during import."""

        def declare(fn: F) -> F:
            self._add(Declaration("provider", role, fn))
            return fn

        return declare(factory) if factory is not None else declare

    def on_unload(self, fn: F) -> F:
        if _is_async(fn):
            raise TypeError("unload callbacks must be synchronous")
        self._add(Declaration("unload", _name(fn), fn))
        return fn

    def manifest_summary(self) -> dict[str, list[str]]:
        """Inspect names without loading adapters, providers, skills, or host state."""
        groups = {
            "tools": ("tool",),
            "hooks": ("hook",),
            "middleware": ("middleware",),
            "commands": ("command", "cli_command"),
            "providers": ("provider",),
        }
        return {
            key: [d.name for d in self._declarations if d.kind in kinds]
            for key, kinds in groups.items()
        }

    def register(self, ctx: Any) -> None:
        """Bind a fresh generation. Multiple hosts can load the same declarations independently."""
        # Host proxies may expose a forwarding callable or an inert property
        # instead of a string. Never replace the registry key on the context.
        declared = getattr(ctx, "plugin_name", None)
        if not isinstance(declared, str) or not declared:
            declared = getattr(getattr(ctx, "manifest", None), "name", None)
        if not isinstance(declared, str) or not declared:
            key = ctx.plugin_id
            declared = key if key == self.name else key.rsplit("/", 1)[-1]
        if declared != self.name:
            raise HostRefusedError("plugin identity mismatch")
        generation = _Generation(ctx)
        ctx.on_unload(generation.close)
        try:
            # Native hosts may lack priority, so preserve stable priority order within
            # the prompt slots without reordering any other declarations.
            items = self.declarations
            prompts = iter(
                sorted(
                    (d for d in items if d.kind == "prompt_section"),
                    key=lambda d: -d.options["priority"],
                )
            )
            for d in items:
                if not generation.active:
                    raise StaleGenerationError("plugin unloaded during registration")
                _bind(generation, next(prompts) if d.kind == "prompt_section" else d)
        except BaseException:
            generation.close()
            raise
