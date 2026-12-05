"""``Plugin``: declare tools, hooks, commands and providers with decorators; Hermes applies them at load.

Decorators only record what the plugin declares. Nothing touches Hermes until the plugin manager calls
``register(ctx)``, which replays every declaration onto that ``ctx`` in order. So importing a plugin
module has no side effect, and the same module loads unchanged in-process or under
``plugins.isolation: host`` (where ``ctx`` is a remote proxy with the same methods).
"""

from __future__ import annotations

import importlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from sqlite3 import Connection
from typing import Any, Callable, Protocol, TypeVar

from hermes_sdk.hooks import HookName
from hermes_sdk.schema import ToolSpec, tool_spec

__all__ = ["Context", "Plugin", "ToolError"]

F = TypeVar("F", bound=Callable[..., Any])


class ToolError(Exception):
    """Raise from a tool to hand the model an error result (``{"error": message}``) instead of a crash."""


class Context(Protocol):
    """The part of Hermes's ``PluginContext`` the SDK drives. ``Plugin.context`` returns the full object."""

    @property
    def plugin_id(self) -> str: ...
    def register_tool(self, name: str, toolset: str, schema: dict, handler: Callable, **options: Any) -> Any: ...
    def register_hook(self, hook_name: str, callback: Callable) -> Any: ...
    def register_command(self, name: str, handler: Callable, **options: Any) -> Any: ...
    def get_config(self, key: str, default: Any = None) -> Any: ...


# A provider object is handed to the ``ctx`` method for the first base class it subclasses. Bases are
# resolved at ``register(ctx)`` time, so a plugin that provides nothing never imports them.
_PROVIDER_REGISTRARS: tuple[tuple[str, str], ...] = (
    ("agent.memory_provider:MemoryProvider", "register_memory_provider"),
    ("agent.context_engine:ContextEngine", "register_context_engine"),
    ("agent.context_references:ContextReferenceProvider", "register_context_reference"),
    ("agent.web_search_provider:WebSearchProvider", "register_web_search_provider"),
    ("agent.image_gen_provider:ImageGenProvider", "register_image_gen_provider"),
    ("agent.video_gen_provider:VideoGenProvider", "register_video_gen_provider"),
    ("agent.tts_provider:TTSProvider", "register_tts_provider"),
    ("agent.transcription_provider:TranscriptionProvider", "register_transcription_provider"),
    ("agent.browser_provider:BrowserProvider", "register_browser_provider"),
    ("agent.terminal_env_provider:TerminalEnvironmentProvider", "register_terminal_environment_provider"),
    ("agent.delegation_provider:DelegationProvider", "register_delegation_provider"),
    ("agent.secret_sources.base:SecretSource", "register_secret_source"),
)


def _registrar_for(provider: object) -> str:
    for ref, method in _PROVIDER_REGISTRARS:
        module, attr = ref.split(":")
        if isinstance(provider, getattr(importlib.import_module(module), attr)):
            return method
    raise TypeError(f"{type(provider).__name__} subclasses no provider base the SDK registers "
                    f"(see hermes_sdk.providers)")


@dataclass(frozen=True)
class _Tool:
    spec: ToolSpec
    fn: Callable[..., Any]
    toolset: str
    options: dict[str, Any]

    def apply(self, ctx: Any) -> None:
        ctx.register_tool(name=self.spec.name, toolset=self.toolset, schema=self.spec.schema(),
                          handler=_handler(self.spec, self.fn), is_async=self.spec.is_async, **self.options)


@dataclass(frozen=True)
class _Hook:
    name: str
    fn: Callable[..., Any]

    def apply(self, ctx: Any) -> None:
        ctx.register_hook(self.name, self.fn)


@dataclass(frozen=True)
class _Command:
    name: str
    fn: Callable[..., Any]
    options: dict[str, Any]

    def apply(self, ctx: Any) -> None:
        ctx.register_command(self.name, self.fn, **self.options)


@dataclass(frozen=True)
class _Provider:
    provider: object

    def apply(self, ctx: Any) -> None:
        getattr(ctx, _registrar_for(self.provider))(self.provider)


@dataclass(frozen=True)
class _OnLoad:
    fn: Callable[[Any], Any]

    def apply(self, ctx: Any) -> None:
        self.fn(ctx)


def _encode(result: Any) -> str:
    return result if isinstance(result, str) else json.dumps(result, ensure_ascii=False, default=str)


def _error(message: str) -> str:
    from tools.registry import tool_error
    return tool_error(message)


def _bind(spec: ToolSpec, args: dict[str, Any] | None) -> dict[str, Any] | str:
    """The model's arguments narrowed to the tool's parameters, or an error result naming the missing ones.

    The registry checks required arguments only for built-in tools, so for a plugin tool this is the
    boundary; the schema came from the signature, so a missing one would otherwise be a ``TypeError``.
    """
    args = args or {}
    missing = [name for name in spec.parameters.get("required", ()) if name not in args]
    if missing:
        return _error(f"{spec.name} is missing required argument(s): {', '.join(missing)}. "
                      f"The tool was NOT invoked.")
    declared = spec.parameters["properties"]
    return {name: value for name, value in args.items() if name in declared}


def _handler(spec: ToolSpec, fn: Callable[..., Any]) -> Callable[..., Any]:
    """Adapt ``fn(**params)`` to the registry's ``handler(args)`` shape. No ``functools.wraps``: the
    registry reads the handler's signature to pick which session keywords to pass, and must see ``args``."""
    if spec.is_async:
        async def run_async(args: dict[str, Any]) -> str:
            bound = _bind(spec, args)
            if isinstance(bound, str):
                return bound
            try:
                return _encode(await fn(**bound))
            except ToolError as exc:
                return _error(str(exc))
        return run_async

    def run(args: dict[str, Any]) -> str:
        bound = _bind(spec, args)
        if isinstance(bound, str):
            return bound
        try:
            return _encode(fn(**bound))
        except ToolError as exc:
            return _error(str(exc))
    return run


@dataclass
class Plugin:
    """One Hermes plugin. ``name`` is the manifest's ``name`` and keys the plugin's data directory.

    Declare what the plugin adds with the decorators, then expose ``register = plugin.register`` from the
    plugin's ``__init__.py``; that is the function Hermes calls.
    """

    name: str
    _declared: list[Any] = field(default_factory=list, repr=False)
    _ctx: Any = field(default=None, repr=False)

    def tool(
        self, fn: F | None = None, *, toolset: str | None = None, name: str | None = None,
        description: str | None = None, emoji: str = "", requires_env: list[str] | None = None,
        check: Callable[[], bool] | None = None, platforms: tuple[str, ...] = (),
    ) -> Any:
        """Register ``fn`` as a model tool. Its schema comes from the signature and the docstring.

        Args:
            toolset: The toolset users turn on in ``hermes tools``. Defaults to the plugin name.
            name: The tool name the model calls. Defaults to the function name.
            description: Overrides the docstring's first paragraph.
            emoji: Shown beside the tool's activity line.
            requires_env: Secrets the tool needs; it is hidden while any is unset.
            check: Returns False while the tool cannot run (a service is unreachable, not opted in).
            platforms: Platforms the toolset defaults on for. Empty means every platform.
        """
        def decorate(target: F) -> F:
            options: dict[str, Any] = {"emoji": emoji, "default_platforms": platforms}
            if requires_env:
                options["requires_env"] = requires_env
            if check is not None:
                options["check_fn"] = check
            spec = tool_spec(target, name=name, description=description)
            self._declared.append(_Tool(spec, target, toolset or self.name, options))
            return target
        return decorate(fn) if fn is not None else decorate

    def hook(self, name: HookName) -> Callable[[F], F]:
        """Call the function on a lifecycle event. It receives the event's fields as keywords it declares."""
        def decorate(fn: F) -> F:
            self._declared.append(_Hook(name, fn))
            return fn
        return decorate

    def command(self, name: str, *, description: str = "", args_hint: str = "") -> Callable[[F], F]:
        """Register an in-session slash command, ``/name``. The function gets the raw argument string."""
        def decorate(fn: F) -> F:
            self._declared.append(_Command(name, fn, {"description": description, "args_hint": args_hint}))
            return fn
        return decorate

    def provide(self, provider: object) -> object:
        """Register a provider instance (memory, web search, TTS, ...) by the base class it subclasses."""
        self._declared.append(_Provider(provider))
        return provider

    def on_load(self, fn: Callable[[Any], Any]) -> Callable[[Any], Any]:
        """Run ``fn(ctx)`` at load, after every earlier declaration: the escape hatch to the full ``ctx``."""
        self._declared.append(_OnLoad(fn))
        return fn

    def register(self, ctx: Any) -> None:
        """Apply every declaration to ``ctx``. Hermes calls this once per load."""
        self._ctx = ctx
        for declaration in self._declared:
            declaration.apply(ctx)

    @property
    def context(self) -> Any:
        """The ``PluginContext`` Hermes loaded this plugin with. Raises before load."""
        if self._ctx is None:
            raise RuntimeError(f"plugin {self.name!r} is not loaded yet; use it from a tool, hook or on_load")
        return self._ctx

    def data_dir(self) -> Path:
        """``<hermes home>/plugin-data/<name>/`` for the active profile, created on first use."""
        from hermes_sdk.paths import data_dir
        return data_dir(self.name)

    def db(self, filename: str = "data.db") -> Connection:
        """A WAL SQLite connection to ``<data dir>/<filename>``; the caller owns transactions."""
        from hermes_sdk.paths import db
        return db(self.name, filename)

    def setting(self, key: str, default: Any = None) -> Any:
        """One value from this plugin's settings (``plugins.entries.<plugin id>.settings.<key>``)."""
        return self.context.get_config(key, default)
