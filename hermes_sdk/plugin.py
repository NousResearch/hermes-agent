"""Compose declarations without invoking plugin code."""

import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from inspect import Parameter, getdoc, isasyncgenfunction, iscoroutinefunction, isgeneratorfunction
from pathlib import Path
from typing import TYPE_CHECKING, Literal, TypeVar, cast, overload

from .tools import Tool, availability_check, declaration, declare_tool, parameters
from . import surface
from .commands import (
    AuxiliaryTask,
    CliArgument,
    CliCommand,
    CliHandler,
    Extension,
    IdleHandler,
    IdleTask,
    LocaleDir,
    Rpc,
    RpcHandler,
    Skill,
    SlashCommand,
    SlashHandler,
)
from .invocation import HookContext
from .snapshots import ModelOutput
from .hooks import Hook, OutputHook, model
from .middleware import Middleware, MiddlewareContext, Next, _TARGETS
from .platform import (
    Button,
    ButtonHandler,
    HttpMethod,
    HttpRoute,
    Platform,
    RouteHandler,
    WorkerAuthorize,
    WorkerWs,
    WorkerWsHandler,
)
from .services import ModelServices, Services, SetupContext

if TYPE_CHECKING:
    from cron.blueprint_catalog import BlueprintSlot

    from .models import ModelProvider
    from .providers import MemoryProvider, Provider, ProviderProfile, TranscriptionProvider, TTSProvider

OutputHandler = Callable[[HookContext, ModelOutput], str | None]
_F = TypeVar("_F", bound=Callable[..., object])
ModelFactory = Callable[[ModelServices], "ProviderProfile | ModelProvider"]
ProviderFactory = Callable[[Services], "Provider"]
SpeechFactory = Callable[[Services], "TTSProvider | TranscriptionProvider"]
Setup = Callable[[SetupContext], Callable[[], None] | None]
_Setup = TypeVar("_Setup", bound=Setup)
_Output = TypeVar("_Output", bound=OutputHandler)
_Idle = TypeVar("_Idle", bound=IdleHandler)

_Event = TypeVar("_Event")
_Answer = TypeVar("_Answer")
Handler = Callable[[HookContext, _Event], _Answer]


@dataclass(frozen=True, slots=True)
class Subscription:
    hook: Hook[object, object]
    callback: Callable[..., object]
    hold_stream: bool


@dataclass(frozen=True, slots=True)
class Wrapper:
    target: Middleware[Callable[..., object]]
    callback: Callable[..., object]


def _cli_options(arg: CliArgument) -> set[str]:
    """Every name argparse accepts for *arg*, including a negatable flag's ``--no-<name>``."""
    names = {arg.name, *arg.aliases}
    return names | {f"--no-{name[2:]}" for name in names if arg.negatable and name.startswith("--")}


def _check_cli_options(command: CliCommand) -> None:
    seen: set[str] = set()
    for arg in command.arguments:
        options = _cli_options(arg)
        if clash := seen & options:
            raise ValueError(f"{command.name}: {min(clash)} is declared twice, once by a negatable flag or an alias")
        seen |= options


def _check_cli_aliases(commands: list[CliCommand]) -> None:
    """An alias replaces the last word of its command, so it must not spell another command or group."""
    words = [command.name.split(" ") for command in commands]
    taken = {tuple(path[:end]) for path in words for end in range(1, len(path) + 1)}
    for command, path in zip(commands, words):
        for alias in command.aliases:
            spelled = (*path[:-1], alias)
            if spelled in taken:
                raise ValueError(f"{command.name}: alias {alias!r} is already a command")
            taken.add(spelled)


def _check_cli_tree(items: tuple[Extension, ...]) -> None:
    commands = [item for item in items if isinstance(item, CliCommand)]
    _check_cli_aliases(commands)
    for command in commands:
        _check_cli_options(command)
        children = [other for other in commands if other.name.startswith(command.name + " ")]
        if not children:
            continue
        if any(not arg.is_option for arg in command.arguments):
            raise ValueError(f"{command.name}: a command with subcommands cannot take positional arguments")
        parent_dests = {arg.dest for arg in command.arguments}
        parent_options = {option for arg in command.arguments for option in _cli_options(arg)}
        for child in children:
            for arg in child.arguments:
                if arg.dest in parent_dests or _cli_options(arg) & parent_options:
                    raise ValueError(
                        f"{child.name}: {arg.name} repeats an argument of a parent command ({command.name})"
                    )


def _platform_names(names: Sequence[str] | None) -> tuple[str, ...]:
    if names is None:
        return ()
    # A one-shot iterator would be spent by the check and leave the tool unrestricted.
    if (not isinstance(names, Sequence) or isinstance(names, (str, bytes))
            or not all(isinstance(name, str) and name.strip() for name in names)):
        raise TypeError("default_platforms must be a sequence of platform names")
    return tuple(name.strip().lower() for name in names)


@dataclass(frozen=True, slots=True)
class Blueprint:
    key: str
    title: str
    description: str
    schedule_template: str
    prompt_template: str
    category: str
    slots: tuple["BlueprintSlot", ...]
    deliver_default: str
    skills: tuple[str, ...]
    tags: tuple[str, ...]


class Plugin:
    """Export a module-level `plugin` to declare tools and event handlers."""

    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}
        self._platforms: dict[str, Platform] = {}
        self._endpoints: dict[str, Button | HttpRoute | WorkerWs] = {}
        self._subscriptions: list[Subscription] = []
        self._wrappers: list[Wrapper] = []
        self._setup: Setup | None = None
        self._surfaces: list[surface.Surface] = []
        self._extensions: dict[tuple[type, str], Extension] = {}
        self._providers: dict[tuple[type, str], Provider] = {}
        self._models: list[ModelFactory] = []
        self._factories: list[ProviderFactory] = []
        self._optional: list[Provider | ProviderFactory] = []
        self._speech: list[SpeechFactory] = []
        self._memory: Callable[[], MemoryProvider] | None = None
        self._blueprints: dict[str, Blueprint] = {}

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
        _check_cli_tree(self.extensions + group.extensions)
        if overlap := self._blueprints.keys() & group._blueprints.keys():
            raise ValueError(f"Duplicate blueprints: {sorted(overlap)}")
        self._blueprints.update(group._blueprints)
        if overlap := self._endpoints.keys() & group._endpoints.keys():
            raise ValueError(f"Duplicate endpoints: {sorted(overlap)}")
        self._platforms.update(group._platforms)
        self._endpoints.update(group._endpoints)
        self._wrappers.extend(group._wrappers)
        self._providers.update(group._providers)
        self._models.extend(group._models)
        self._factories.extend(group._factories)
        self._optional.extend(group._optional)
        self._speech.extend(group._speech)
        self._memory = self._memory or group._memory
        self._extensions.update(group._extensions)
        self._tools.update(group._tools)
        self._subscriptions.extend(group._subscriptions)
        self._surfaces.extend(group._surfaces)

    def provider(self, instance: "Provider | ProviderFactory", *, optional: bool = False) -> None:
        """Register an instance or a factory receiving this activation's Services.

        Use `model_provider` for a model package's narrower ModelServices and `memory` for
        session-owned memory. An instance that implements `__call__` remains an instance.

        Hermes refuses some providers by install source or plugin isolation, which stops the whole
        plugin from loading. With `optional=True` it logs a warning, skips that provider and loads the
        rest. An error raised by the factory itself still stops the plugin.
        """
        from .providers import identity, is_provider

        if callable(instance) and not is_provider(instance):
            declaration(instance).bind(None)
            self._factories.append(cast(ProviderFactory, instance))
            if optional:
                self._optional.append(cast(ProviderFactory, instance))
            return
        key = identity(instance)
        if key in self._providers:
            raise ValueError(f"Duplicate provider: {key[1]}")
        self._providers[key] = cast("Provider", instance)
        if optional:
            self._optional.append(cast("Provider", instance))

    @property
    def providers(self) -> tuple["Provider", ...]:
        """Provider instances in registration order."""
        return tuple(self._providers.values())

    @property
    def provider_factories(self) -> tuple[ProviderFactory, ...]:
        """Provider factories in registration order."""
        return tuple(self._factories)

    @property
    def optional_providers(self) -> tuple["Provider | ProviderFactory", ...]:
        """The provider instances and factories declared with `optional=True`."""
        return tuple(self._optional)

    def model_provider(self, factory: ModelFactory) -> None:
        """Build a ModelProvider or ProviderProfile with package storage in a model-provider plugin."""
        declaration(factory).bind(None)
        self._models.append(factory)

    @property
    def model_factories(self) -> tuple[ModelFactory, ...]:
        """Model provider factories in registration order."""
        return tuple(self._models)

    def speech(self, factory: SpeechFactory) -> None:
        """Build a TTSProvider or TranscriptionProvider with this activation's Services."""
        declaration(factory).bind(None)
        self._speech.append(factory)

    @property
    def speech_factories(self) -> tuple[SpeechFactory, ...]:
        """Speech provider factories in registration order."""
        return tuple(self._speech)

    def memory(self, factory: Callable[[], "MemoryProvider"]) -> None:
        """Give each memory manager its own provider instead of sharing a session-bound instance."""
        if self._memory is not None:
            raise ValueError("Only one memory factory is allowed")
        declaration(factory).bind()
        self._memory = factory

    @property
    def memory_factory(self) -> Callable[[], "MemoryProvider"] | None:
        """The declared memory provider factory, if any."""
        return self._memory

    @property
    def extensions(self) -> tuple[Extension, ...]:
        """Commands, skills, RPC methods, auxiliary tasks, locale directories and idle tasks in registration order."""
        return tuple(self._extensions.values())

    def _add(self, item: Extension) -> None:
        key = type(item), item.name
        token = item.name.replace(".", "_") if isinstance(item, Rpc) else item.name
        words = token.split(" ") if isinstance(item, CliCommand) else [token]
        if not all(
            word.replace("-", "_").isidentifier() and not word.startswith("-")
            for word in (*words, *(item.aliases if isinstance(item, CliCommand) else ()))
        ):
            raise ValueError(f"Invalid extension name: {item.name}")
        if key in self._extensions:
            raise ValueError(f"Duplicate {type(item).__name__}: {item.name}")
        if isinstance(item, CliCommand):
            _check_cli_tree((*self.extensions, item))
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
            declaration(fn).bind(None, "")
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
        aliases: Sequence[str] = (),
    ) -> Callable[[CliHandler], CliHandler]:
        """Declare a local CLI action. Hermes parses only the declared arguments before dispatch.

        A name with spaces declares a subcommand: `"fish speak"` runs as
        `hermes fish speak`. The handler receives the options declared on each
        parent command as well. A command with subcommands takes only options.
        Each of `aliases` is one word that also works in place of the last word of `name`:
        `"fish list"` with `aliases=("ls",)` also runs as `hermes fish ls`.
        Hermes skips an alias of a top-level command, with a warning, when Hermes or another
        plugin already uses that name. Another plugin's command of that name replaces the alias.
        """
        if isinstance(aliases, str):
            raise TypeError("Pass CLI aliases as a sequence, not one string")

        def declare(fn: CliHandler) -> CliHandler:
            declaration(fn).bind(None, {})
            if (
                iscoroutinefunction(fn)
                or isgeneratorfunction(fn)
                or isasyncgenfunction(fn)
            ):
                raise TypeError(
                    "CLI commands must return a string or None synchronously"
                )
            if len({a.dest for a in arguments}) != len(arguments):
                raise ValueError("Duplicate CLI arguments")
            self._add(
                CliCommand(
                    name, fn, description or getdoc(fn) or name, tuple(arguments), tuple(aliases)
                )
            )
            return fn

        return declare

    def rpc(self, name: str) -> Callable[[RpcHandler], RpcHandler]:
        """Serve a session RPC under plugin.<plugin_id>.<name>."""

        def declare(fn: RpcHandler) -> RpcHandler:
            declaration(fn).bind(None, {})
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

    def blueprint(
        self,
        key: str,
        *,
        title: str,
        description: str,
        schedule_template: str,
        prompt_template: str,
        category: str = "general",
        slots: Sequence["BlueprintSlot"] = (),
        deliver_default: str = "origin",
        skills: Sequence[str] = (),
        tags: Sequence[str] = (),
    ) -> None:
        """Offer an Automation Blueprint as `<plugin name>:<key>` in `/blueprint` and the automations gallery.

        The templates take `{slot}` placeholders; `{minute}` and `{hour}` come from a slot named `time`
        and `{dow}` from one named `recurrence` or `day`. Hermes checks the templates when the plugin
        activates and refuses the activation for a blueprint it cannot fill.
        """
        from cron.blueprint_catalog import BlueprintSlot

        if not isinstance(key, str) or not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,63}", key):
            raise ValueError(f"Invalid blueprint key {key!r}: use lowercase letters, digits, '-' or '_'")
        if key in self._blueprints:
            raise ValueError(f"Duplicate blueprint: {key}")
        if any(isinstance(group, str) for group in (slots, skills, tags)):
            raise TypeError("Pass slots, skills and tags as sequences, not one string")
        if not all(isinstance(slot, BlueprintSlot) for slot in slots):
            raise TypeError("Blueprint slots must be BlueprintSlot values")
        self._blueprints[key] = Blueprint(
            key, title, description, schedule_template, prompt_template, category,
            tuple(slots), deliver_default, tuple(skills), tuple(tags),
        )

    @property
    def blueprints(self) -> tuple[Blueprint, ...]:
        """Automation Blueprint declarations in registration order."""
        return tuple(self._blueprints.values())

    def locale_dir(self, path: str | Path) -> None:
        """Publish language packs: the `<lang>[.tui|.desktop].yaml` files of a package-relative directory.

        Hermes adds them while the plugin is enabled and skips a broken file with a warning.
        """
        location = Path(path)
        if location.is_absolute() or ".." in location.parts:
            raise ValueError("Locale path must be relative to the plugin package")
        key = LocaleDir, location.as_posix()
        if key in self._extensions:
            raise ValueError(f"Duplicate LocaleDir: {location.as_posix()}")
        self._extensions[key] = LocaleDir(location.as_posix(), location)

    def idle_task(
        self,
        name: str,
        *,
        interval_hours: float,
        min_idle_hours: float = 2.0,
        first_run: Literal["defer", "immediate"] = "defer",
    ) -> Callable[[_Idle], _Idle]:
        """Run a handler on its own thread while Hermes is idle, at most once per `interval_hours`.

        The handler receives `(services, run)` and may return a short summary. A run starts only after
        `min_idle_hours` without activity, and the first waits one interval unless `first_run` is
        `"immediate"`. Intervals under one hour count as one. `hermes plugins idle-tasks` lists the
        runs and pauses or resumes the task.
        """
        if first_run not in ("defer", "immediate"):
            raise ValueError("first_run must be 'defer' or 'immediate'")

        def declare(fn: _Idle) -> _Idle:
            parameters(fn)
            declaration(fn).bind(None, None)
            self._add(IdleTask(name, fn, float(interval_hours), float(min_idle_hours), first_run))
            return fn

        return declare

    def platform(self, platform: Platform) -> None:
        """Declare a gateway transport. Hermes builds one with `create` for each gateway adapter."""
        if platform.name in self._platforms:
            raise ValueError(f"Duplicate platform: {platform.name}")
        self._platforms[platform.name] = platform

    @property
    def platforms(self) -> tuple[Platform, ...]:
        """Platform declarations in registration order."""
        return tuple(self._platforms.values())

    def _endpoint(self, key: str, endpoint: Button | HttpRoute | WorkerWs) -> None:
        if isinstance(endpoint, WorkerWs):
            declaration(endpoint.callback).bind(None, None, None)
            declaration(endpoint.authorize).bind(None, None)
        else:
            declaration(endpoint.callback).bind(None, None)
        if key in self._endpoints:
            raise ValueError(f"Duplicate endpoint: {key}")
        self._endpoints[key] = endpoint

    def button(self, prefix: str) -> Callable[[ButtonHandler], ButtonHandler]:
        """Receive authorized taps on Telegram inline buttons whose data `button_data(prefix, ...)` made.

        The handler gets (Services, ButtonPress); returned text answers the tap.
        """

        def declare(fn: ButtonHandler) -> ButtonHandler:
            self._endpoint(f"button {prefix}", Button(prefix, fn))
            return fn

        return declare

    def http_route(self, method: HttpMethod, path: str) -> Callable[[RouteHandler], RouteHandler]:
        """Serve `method /plugins/<plugin id><path>` on the API server to callers with its key.

        The handler gets (Services, RouteRequest) and returns a RouteResponse.
        `{name}` segments of `path` arrive in `RouteRequest.params`.
        """

        def declare(fn: RouteHandler) -> RouteHandler:
            self._endpoint(f"{method} {path}", HttpRoute(method, path, fn))
            return fn

        return declare

    def worker_ws(
        self, protocol: str, *, authorize: WorkerAuthorize, auth_header: str = "x-hermes-device-token"
    ) -> Callable[[WorkerWsHandler], WorkerWsHandler]:
        """Serve remote workers that connect to `/api/ws` with the subprotocol `protocol`.

        `protocol` is `hermes-worker.<plugin id>.v<number>`. `authorize(services, upgrade)` gets the
        `WorkerUpgrade` without Hermes' own credentials and returns a `WorkerPrincipal` whose `plugin_id`
        is this plugin's, or `None` to refuse. Only then does the async handler get
        (Services, WebSocket, WorkerPrincipal) and accept the socket. `auth_header` names the header that
        carries the worker's token.

        Only the profile Hermes started with serves workers. In any other profile Hermes logs a warning,
        leaves the endpoint out and loads the rest. Requires `plugins.isolation: in_process`.
        """

        def declare(fn: WorkerWsHandler) -> WorkerWsHandler:
            self._endpoint(f"worker {protocol}", WorkerWs(protocol, fn, authorize, auth_header))
            return fn

        return declare

    @property
    def endpoints(self) -> tuple[Button | HttpRoute | WorkerWs, ...]:
        """Button, API route and worker WebSocket declarations in registration order."""
        return tuple(self._endpoints.values())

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
        self, id: str, content: surface.PromptContent, *, max_chars: int | None = None
    ) -> None:
        """Add text or a renderer receiving a PromptSession.

        All sections share one limit, sized to the session's context window. `max_chars` is a lower limit
        of this section's own. A section over either is replaced by a short stub naming the file with its
        full text.

        A renderer that declares a `services` parameter also receives this activation's Services.
        """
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
        name, fields = parameters(fn)
        if len(fields) != 1 or fields[0].annotation not in (
            Parameter.empty,
            SetupContext,
        ):
            raise TypeError(f"{name}: setup expects (ctx: SetupContext)")
        if fields[0].kind not in (Parameter.POSITIONAL_ONLY, Parameter.POSITIONAL_OR_KEYWORD):
            raise TypeError(f"{name}: setup expects one positional context")
        self._setup = fn
        return fn

    @property
    def initializer(self) -> Setup | None:
        """The declared setup callback, if any."""
        return self._setup

    @property
    def tools(self) -> tuple[Tool, ...]:
        """Tool declarations in registration order."""
        return tuple(self._tools.values())

    @property
    def subscriptions(self) -> tuple[Subscription, ...]:
        """Hook subscriptions in registration order."""
        return tuple(self._subscriptions)

    @overload
    def tool(
        self,
        fn: _F,
        *,
        available: Callable[[], bool] | Callable[[Services], bool] | None = None,
        toolset: str | None = None,
        summary: str = "",
        emoji: str = "",
        requires_env: tuple[str, ...] = (),
        default_platforms: Sequence[str] | None = None,
    ) -> _F: ...

    @overload
    def tool(
        self,
        *,
        available: Callable[[], bool] | Callable[[Services], bool] | None = None,
        toolset: str | None = None,
        summary: str = "",
        emoji: str = "",
        requires_env: tuple[str, ...] = (),
        default_platforms: Sequence[str] | None = None,
    ) -> Callable[[_F], _F]: ...

    def tool(
        self,
        fn: _F | None = None,
        *,
        available: Callable[[], bool] | Callable[[Services], bool] | None = None,
        toolset: str | None = None,
        summary: str = "",
        emoji: str = "",
        requires_env: tuple[str, ...] = (),
        default_platforms: Sequence[str] | None = None,
    ) -> Callable[..., object]:
        """Declare a tool. The toolset defaults to the plugin ID. Keep an existing toolset
        name to preserve user selections. The display icon and environment names describe
        the tool; only `available` controls listing. Hermes supplies the first `ToolCall`.

        `default_platforms` names the platforms where the tool starts enabled until the user saves
        a choice in `hermes tools`. A toolset is limited this way only when each of its tools
        names platforms; without it the tool starts enabled everywhere.
        """
        check = availability_check(available) if available is not None else None
        if toolset is not None and (
            not isinstance(toolset, str) or not toolset.strip()
        ):
            raise ValueError("toolset must be a nonempty name")
        if not isinstance(summary, str) or (summary and len(summary.strip().splitlines()) != 1):
            raise ValueError("summary must be a single line of text")
        if not isinstance(emoji, str):
            raise TypeError("emoji must be a string")
        if not isinstance(requires_env, tuple) or not all(
            isinstance(name, str) and name.strip() for name in requires_env
        ):
            raise TypeError("requires_env must be a tuple of environment names")
        platforms = _platform_names(default_platforms)

        def declare(callback: Callable[..., object]) -> Callable[..., object]:
            tool = declare_tool(callback, check, toolset, emoji, requires_env, summary=summary.strip(),
                                default_platforms=platforms)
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
        self, event: Hook[object, object], *, hold_stream: bool = False
    ) -> Callable[..., object]:
        """Subscribe to a domain event. A held response waits for the output transforms before delivery."""
        if not isinstance(event, Hook):
            raise TypeError("Select a hook from a domain, such as model.output")
        if hold_stream and event is not model.output:
            raise ValueError("Only model.output can hold the stream")

        def subscribe(fn: _F) -> _F:
            name, fields = parameters(fn)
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
            name, fields = parameters(fn)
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

    @staticmethod
    def _owns_tool(item: Tool, callback: Callable[..., object]) -> bool:
        return (
            item.function is callback
            or item.available is callback
            or getattr(item.available, "__wrapped__", None) is callback
        )

    @staticmethod
    def _owns_surface(item: surface.Surface, callback: Callable[..., object]) -> bool:
        return (
            (isinstance(item, surface.ApprovalTransport) and item.present is callback)
            or (
                isinstance(item, surface.SystemPromptSection)
                and item.content is callback
            )
            or (isinstance(item, surface.SessionEnv) and item.resolver is callback)
        )

    def owns(self, callback: Callable[..., object]) -> bool:
        """Whether this callback is already part of the declaration."""
        if self._setup is callback or self._memory is callback:
            return True
        if any(
            factory is callback
            for factory in (*self._models, *self._speech, *self._factories)
        ):
            return True
        if any(p._owns(callback) for p in self._platforms.values()):
            return True
        if any(
            e.callback is callback or (isinstance(e, WorkerWs) and e.authorize is callback)
            for e in self._endpoints.values()
        ):
            return True
        if any(
            isinstance(item, (SlashCommand, CliCommand, Rpc, IdleTask))
            and item.callback is callback
            for item in self.extensions
        ):
            return True
        if any(self._owns_tool(item, callback) for item in self._tools.values()):
            return True
        if any(
            item.callback is callback for item in (*self._subscriptions, *self._wrappers)
        ):
            return True
        return any(self._owns_surface(item, callback) for item in self._surfaces)

    def declarations(self) -> dict[str, list[str]]:
        """Names to publish with the package, independent of current availability."""
        return {
            "provides_tools": sorted(self._tools),
            "provides_middleware": sorted(
                {item.target.name for item in self._wrappers}
            ),
            "provides_hooks": sorted({item.hook.name for item in self._subscriptions}),
        }
