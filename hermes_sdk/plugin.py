"""Typed declarations for tools and model events."""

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
    signature,
)
from types import FunctionType, MappingProxyType, MethodType, SimpleNamespace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, TypeVar, get_type_hints, overload

from pydantic import BaseModel, ConfigDict, TypeAdapter, ValidationError, create_model

from . import surface
from .commands import (
    AuxiliaryTask,
    CliArgument,
    CliCommand,
    CliHandler,
    Extension,
    Rpc,
    RpcHandler,
    Skill,
    SlashCommand,
    SlashHandler,
)
from .events import HookContext, ModelOutput, ToolCall
from .hooks import Hook, OutputHook, model
from .middleware import Middleware, MiddlewareContext, Next, _TARGETS
from .platform import DirectHandler, GraphHandler, Platform, PlatformHandler
from .services import Services, SetupContext

if TYPE_CHECKING:
    from .providers import MemoryProvider, Provider, TranscriptionProvider, TTSProvider

if sys.version_info >= (3, 14):
    from annotationlib import Format

OutputHandler = Callable[[HookContext, ModelOutput], str | None]
_F = TypeVar("_F", bound=Callable[..., object])
SpeechFactory = Callable[[Services], "TTSProvider | TranscriptionProvider"]
Setup = Callable[[SetupContext], Callable[[], None] | None]
_Setup = TypeVar("_Setup", bound=Setup)
_Output = TypeVar("_Output", bound=OutputHandler)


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
    available: Callable[[Services], bool] | None
    toolset: str | None
    emoji: str
    requires_env: tuple[str, ...]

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


def _declare(
    fn: Callable[..., object],
    available: Callable[[Services], bool] | None,
    toolset: str | None,
    emoji: str,
    requires_env: tuple[str, ...],
) -> Tool:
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
    )


def availability_check(predicate: Callable[..., bool]) -> Callable[[Services], bool]:
    """Normalize a declared predicate once, without running it during inspection."""
    if (
        iscoroutinefunction(predicate)
        or isgeneratorfunction(predicate)
        or isasyncgenfunction(predicate)
    ):
        raise TypeError("available must be a synchronous predicate")
    sig = signature(predicate)
    try:
        sig.bind()
    except TypeError:
        try:
            sig.bind(None)
        except TypeError as exc:
            raise TypeError("available expects () or (services)") from exc
        return predicate
    return lambda services: predicate()


_Event = TypeVar("_Event")
_Answer = TypeVar("_Answer")
Handler = Callable[[HookContext, _Event], _Answer]


@dataclass(frozen=True, slots=True)
class Subscription:
    hook: Hook[Any, Any]
    callback: Handler[Any, Any]
    hold_stream: bool


@dataclass(frozen=True, slots=True)
class Wrapper:
    target: Middleware[Any]
    callback: Callable[..., object]


class Plugin:
    """Export a module-level `plugin` to declare tools and event handlers."""

    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}
        self._platforms: dict[str, Platform] = {}
        self._platform_handlers: list[PlatformHandler] = []
        self._subscriptions: list[Subscription] = []
        self._wrappers: list[Wrapper] = []
        self._setup: Setup | None = None
        self._surfaces: list[surface.Surface] = []
        self._extensions: dict[tuple[type, str], Extension] = {}
        self._providers: dict[tuple[type, str], Provider] = {}
        self._speech: list[SpeechFactory] = []
        self._memory: Callable[[], MemoryProvider] | None = None

    def include(self, group: "Plugin") -> None:
        """Copy a feature's declarations in order. Only the root plugin owns setup."""
        if group is self or group._setup is not None:
            raise ValueError("Include a separate feature group without setup")
        duplicate = self._tools.keys() & group._tools.keys()
        if duplicate:
            raise ValueError(f"Duplicate tools: {sorted(duplicate)}")
        if any(item in self._subscriptions for item in group._subscriptions):
            raise ValueError("Duplicate event handler")
        if self._extensions.keys() & group._extensions.keys():
            raise ValueError("Duplicate command or skill")
        if self._providers.keys() & group._providers.keys() or (
            self._memory and group._memory
        ):
            raise ValueError("Duplicate provider")
        if any(item in self._wrappers for item in group._wrappers):
            raise ValueError("Duplicate middleware handler")
        if overlap := self._platforms.keys() & group._platforms.keys():
            raise ValueError(f"Duplicate platforms: {sorted(overlap)}")
        if any(item in self._platform_handlers for item in group._platform_handlers):
            raise ValueError("Duplicate platform handler")
        self._platform_handlers.extend(group._platform_handlers)
        self._platforms.update(group._platforms)
        self._wrappers.extend(group._wrappers)
        self._providers.update(group._providers)
        self._speech.extend(group._speech)
        self._memory = self._memory or group._memory
        self._extensions.update(group._extensions)
        self._tools.update(group._tools)
        self._subscriptions.extend(group._subscriptions)
        self._surfaces.extend(group._surfaces)

    def provider(self, instance: "Provider") -> None:
        """Publish a media, browser, terminal or model provider through its native registry."""
        from .providers import identity

        key = identity(instance)
        if key in self._providers:
            raise ValueError(f"Duplicate provider: {key[1]}")
        self._providers[key] = instance

    @property
    def providers(self) -> tuple["Provider", ...]:
        return tuple(self._providers.values())

    def speech(self, factory: SpeechFactory) -> None:
        """Build a TTSProvider or TranscriptionProvider with this activation's Services."""
        signature(factory).bind(None)
        self._speech.append(factory)

    @property
    def speech_factories(self) -> tuple[SpeechFactory, ...]:
        return tuple(self._speech)

    def memory(self, factory: Callable[[], "MemoryProvider"]) -> None:
        """Give each memory manager its own provider instead of sharing a session-bound instance."""
        if self._memory is not None:
            raise ValueError("Only one memory factory is allowed")
        signature(factory).bind()
        self._memory = factory

    @property
    def memory_factory(self) -> Callable[[], "MemoryProvider"] | None:
        return self._memory

    @property
    def extensions(self) -> tuple[Extension, ...]:
        return tuple(self._extensions.values())

    def _add(self, item: Extension) -> None:
        key = type(item), item.name
        token = item.name.replace(".", "_") if isinstance(item, Rpc) else item.name
        words = token.split(" ") if isinstance(item, CliCommand) else [token]
        if not all(
            word.replace("-", "_").isidentifier() and not word.startswith("-")
            for word in words
        ):
            raise ValueError(f"Invalid extension name: {item.name}")
        if key in self._extensions:
            raise ValueError(f"Duplicate {type(item).__name__}: {item.name}")
        self._extensions[key] = item

    def command(
        self,
        name: str,
        description: str = "",
        *,
        args_hint: str = "",
        argument_mode: Literal["options", "text", "mixed"] | None = None,
        busy_policy: Literal["dispatch"] | None = None,
    ) -> Callable[[SlashHandler], SlashHandler]:
        """Handle a slash command with (CommandContext, raw_args), even when tools are hidden."""

        def declare(fn: SlashHandler) -> SlashHandler:
            signature(fn).bind(None, "")
            self._add(
                SlashCommand(
                    name.removeprefix("/").lower(),
                    fn,
                    description or getdoc(fn) or name,
                    args_hint,
                    argument_mode,
                    busy_policy,
                )
            )
            return fn

        return declare

    def cli_command(
        self,
        name: str,
        description: str = "",
        *,
        arguments: tuple[CliArgument, ...] = (),
    ) -> Callable[[CliHandler], CliHandler]:
        """Declare a local CLI action. Hermes parses only the declared arguments before dispatch.

        A name with spaces declares a subcommand: `"fish speak"` runs as
        `hermes fish speak`. The handler receives the options declared on each
        parent command as well. A command with subcommands takes only options.
        """

        def declare(fn: CliHandler) -> CliHandler:
            signature(fn).bind(None, {})
            if (
                iscoroutinefunction(fn)
                or isgeneratorfunction(fn)
                or isasyncgenfunction(fn)
            ):
                raise TypeError(
                    "CLI commands must return a string or None synchronously"
                )
            if len(
                {a.name.removeprefix("--").replace("-", "_") for a in arguments}
            ) != len(arguments):
                raise ValueError("Duplicate CLI arguments")
            self._add(
                CliCommand(
                    name, fn, description or getdoc(fn) or name, tuple(arguments)
                )
            )
            return fn

        return declare

    def rpc(self, name: str) -> Callable[[RpcHandler], RpcHandler]:
        """Serve a session RPC under plugin.<plugin_id>.<name>."""

        def declare(fn: RpcHandler) -> RpcHandler:
            signature(fn).bind(None, {})
            self._add(Rpc(name, fn))
            return fn

        return declare

    def auxiliary_task(
        self,
        name: str,
        *,
        display_name: str,
        description: str,
        defaults: dict[str, object] | None = None,
        inherit_from: str | None = None,
    ) -> None:
        """Declare a named auxiliary model task; Hermes owns routing and override policy."""
        self._add(
            AuxiliaryTask(
                name, display_name, description, dict(defaults or {}), inherit_from
            )
        )

    def skill(self, name: str, path: str | Path, description: str = "") -> None:
        """Publish a read-only skill from a package-relative file."""
        location = Path(path)
        if location.is_absolute() or ".." in location.parts:
            raise ValueError("Skill path must be relative to the plugin package")
        self._add(Skill(name, location, description))

    def platform(self, platform: Platform) -> None:
        """Declare a gateway text transport without exposing its native client."""
        if platform.name in self._platforms:
            raise ValueError(f"Duplicate platform: {platform.name}")
        self._platforms[platform.name] = platform

    @property
    def platforms(self) -> tuple[Platform, ...]:
        """Platform declarations in registration order."""
        return tuple(self._platforms.values())

    @overload
    def platform_handler(
        self, action: Literal["discord.dm"]
    ) -> Callable[[DirectHandler], DirectHandler]: ...

    @overload
    def platform_handler(
        self, action: Literal["msgraph_webhook"]
    ) -> Callable[[GraphHandler], GraphHandler]: ...

    def platform_handler(
        self, action: Literal["discord.dm", "msgraph_webhook"]
    ) -> Callable[..., Any]:
        """Observe authorized Discord DMs or accept verified Microsoft Graph notifications."""
        if action not in ("discord.dm", "msgraph_webhook"):
            raise ValueError("Expected discord.dm or msgraph_webhook")

        def subscribe(fn: DirectHandler | GraphHandler) -> DirectHandler | GraphHandler:
            if not iscoroutinefunction(fn):
                raise TypeError("Expected an async platform handler")
            signature(fn).bind(None)
            handler = PlatformHandler(action, fn)
            if handler in self._platform_handlers:
                raise ValueError("Duplicate platform handler")
            self._platform_handlers.append(handler)
            return fn

        return subscribe

    @property
    def platform_handlers(self) -> tuple[PlatformHandler, ...]:
        """Platform listeners in registration order."""
        return tuple(self._platform_handlers)

    @property
    def surfaces(self) -> tuple[surface.Surface, ...]:
        """Display and session declarations in inclusion order."""
        return tuple(self._surfaces)

    def approval_transport(self, name: str, present: surface.Presenter) -> None:
        """Declare a sync or async presenter. Return `request.respond(choice)` for the displayed request."""
        if not callable(present):
            raise TypeError("An approval transport needs a presenter")
        self._surfaces.append(surface.ApprovalTransport(name, present))

    def system_prompt_section(
        self, id: str, content: surface.PromptContent, *, max_chars: int = 4_000
    ) -> None:
        """Add text or a renderer receiving a PromptSession. Oversize sections are skipped."""
        if not isinstance(content, str) and (
            not callable(content) or iscoroutinefunction(content)
        ):
            raise TypeError("Pass text or a synchronous prompt renderer")
        self._surfaces.append(surface.SystemPromptSection(id, content, max_chars))

    def redaction_patterns(self, patterns: list[str] | tuple[str, ...]) -> None:
        """Add token regexes for the process lifetime. Invalid patterns and short prefixes (<2) are skipped."""
        if isinstance(patterns, str):
            raise TypeError("Pass a sequence of redaction patterns, not one string")
        self._surfaces.append(surface.RedactionPatterns(tuple(patterns)))

    def session_env(
        self, names: str | list[str] | tuple[str, ...], resolver: surface.Resolver
    ) -> None:
        """Resolve named variables for each child process. HERMES_* names remain host-owned."""
        if not callable(resolver) or iscoroutinefunction(resolver):
            raise TypeError("Pass a synchronous session environment resolver")
        keys = (names,) if isinstance(names, str) else tuple(names)
        self._surfaces.append(surface.SessionEnv(keys, resolver))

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
    def tool(
        self,
        fn: _F,
        *,
        available: Callable[[], bool] | Callable[[Services], bool] | None = None,
        toolset: str | None = None,
        emoji: str = "",
        requires_env: tuple[str, ...] = (),
    ) -> _F: ...

    @overload
    def tool(
        self,
        *,
        available: Callable[[], bool] | Callable[[Services], bool] | None = None,
        toolset: str | None = None,
        emoji: str = "",
        requires_env: tuple[str, ...] = (),
    ) -> Callable[[_F], _F]: ...

    def tool(
        self,
        fn: _F | None = None,
        *,
        available: Callable[[], bool] | Callable[[Services], bool] | None = None,
        toolset: str | None = None,
        emoji: str = "",
        requires_env: tuple[str, ...] = (),
    ) -> Callable[..., object]:
        """Declare a tool. The toolset defaults to the plugin ID. Keep an existing toolset
        name to preserve user selections. The display icon and environment names describe
        the tool; only `available` controls listing. Hermes supplies the first `ToolCall`.
        """
        check = availability_check(available) if available is not None else None
        if toolset is not None and (
            not isinstance(toolset, str) or not toolset.strip()
        ):
            raise ValueError("toolset must be a nonempty name")
        if not isinstance(emoji, str):
            raise TypeError("emoji must be a string")
        if not isinstance(requires_env, tuple) or not all(
            isinstance(name, str) and name.strip() for name in requires_env
        ):
            raise TypeError("requires_env must be a tuple of environment names")

        def declare(callback: Callable[..., object]) -> Callable[..., object]:
            tool = _declare(callback, check, toolset, emoji, requires_env)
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

    @property
    def wrappers(self) -> tuple[Wrapper, ...]:
        """Declared middleware in registration order."""
        return tuple(self._wrappers)

    def middleware(self, target: Middleware[_F]) -> Callable[[_F], _F]:
        """Rewrite a request or wrap execution with a synchronous handler."""
        if (
            not isinstance(target, Middleware)
            or _TARGETS.get(target.name) is not target
        ):
            raise TypeError(
                "Select a middleware target, such as middleware.llm_request"
            )

        def declare(fn: _F) -> _F:
            name, fields = _parameters(fn)
            expected = (MiddlewareContext, target.event) + (
                (Next,) if target.execution else ()
            )
            if len(fields) != len(expected) or any(
                field.kind
                not in (Parameter.POSITIONAL_ONLY, Parameter.POSITIONAL_OR_KEYWORD)
                or field.annotation not in (Parameter.empty, annotation)
                for field, annotation in zip(fields, expected)
            ):
                raise TypeError(
                    f"{name}: expected {', '.join(t.__name__ for t in expected)}"
                )
            self._wrappers.append(Wrapper(target, fn))
            return fn

        return declare

    def owns(self, callback: Callable[..., object]) -> bool:
        """Whether this callback is already part of the declaration."""
        return (
            self._setup is callback
            or self._memory is callback
            or any(factory is callback for factory in self._speech)
            or any(p._owns(callback) for p in self._platforms.values())
            or any(h.callback is callback for h in self._platform_handlers)
            or any(
                isinstance(item, (SlashCommand, CliCommand, Rpc))
                and item.callback is callback
                for item in self.extensions
            )
            or any(t.function is callback for t in self._tools.values())
            or any(item.callback is callback for item in self._subscriptions)
            or any(item.callback is callback for item in self._wrappers)
            or any(
                (
                    isinstance(item, surface.ApprovalTransport)
                    and item.present is callback
                )
                or (
                    isinstance(item, surface.SystemPromptSection)
                    and item.content is callback
                )
                or (isinstance(item, surface.SessionEnv) and item.resolver is callback)
                for item in self._surfaces
            )
        )

    def declarations(self) -> dict[str, list[str]]:
        """Names to publish with the package, independent of current availability."""
        return {
            "provides_tools": sorted(self._tools),
            "provides_middleware": sorted(
                {item.target.name for item in self._wrappers}
            ),
            "provides_hooks": sorted({item.hook.name for item in self._subscriptions}),
        }
