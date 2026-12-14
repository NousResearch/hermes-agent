"""In-memory author harness. Runs real SDK adapters; no host import, disk state or network."""

from __future__ import annotations

import asyncio
import inspect
from contextlib import ExitStack
from copy import deepcopy
from pathlib import Path
from typing import Any, Callable, Mapping, Self

from . import providers
from .plugin import Handler, Plugin
from .types import RegistrationHandle


class _State(dict[str, Any]):
    def set(self, key: str, value: Any) -> None:
        self[key] = value


class RecordingContext:
    """A small ``register(ctx)`` target with inspectable registrations and persistent fixture data."""

    def __init__(
        self,
        plugin_id: str,
        *,
        settings: Mapping[str, Any] | None = None,
        state: Mapping[str, Any] | None = None,
        profile_name: str = "default",
        session_id: str = "",
    ):
        self.plugin_id = plugin_id
        self.settings = deepcopy(dict(settings or {}))
        self.state = _State(deepcopy(dict(state or {})))
        self.profile_name = profile_name
        self.session_id = session_id
        self.messages: list[str] = []
        self.events: list[tuple[str, Any]] = []
        self.generation = 0
        self._cleanup = ExitStack()
        self.tools: dict[str, dict[str, Any]] = {}
        self.hooks: dict[str, list[Handler]] = {}
        self.held_hooks: set[str] = set()
        self.middleware: dict[str, list[Handler]] = {}
        self.commands: dict[str, Handler] = {}
        self.cli_commands: dict[str, tuple[Handler, Handler]] = {}
        self.rpcs: dict[str, Handler] = {}
        self.prompt_sections: dict[str, Handler] = {}
        self.session_env: list[tuple[tuple[str, ...], Handler]] = []
        self.idle_tasks: dict[str, tuple[Handler, float]] = {}
        self.providers: dict[str, Handler] = {}  # Scoped Plugin.provider factories.
        self.provider_instances: dict[str, object] = {}  # Also populated by bind_*.
        self.skills: dict[str, Path] = {}
        self.locales: dict[str, Path] = {}

    def get_config(self, key: str, default: Any = None) -> Any:
        node = self.settings
        for part in key.split("."):
            if not isinstance(node, dict) or part not in node:
                return default
            node = node[part]
        return node

    def set_config(self, key: str, value: Any) -> None:
        node = self.settings
        *parents, last = key.split(".")
        for part in parents:
            node = node.setdefault(part, {})
        node[last] = value

    def session_surface(self) -> str:
        return "test"

    def session_source(self) -> str:
        return "test"

    def session_cwd(self) -> str:
        return ""

    def post_message(self, text: str) -> bool:
        self.messages.append(text)
        return True

    def inject_message(self, content: str, role: str = "user") -> bool:
        return self.post_message(content)

    def emit(self, event: str, payload: Any = None) -> int:
        if not event or ":" in event:
            raise ValueError("expected a bare event name")
        self.events.append((event, payload))
        return 0

    def on_unload(self, callback: Handler) -> None:
        self._cleanup.callback(callback)

    def unload(self) -> None:
        try:
            self._cleanup.close()
        finally:
            for registry in (
                self.tools,
                self.hooks,
                self.held_hooks,
                self.middleware,
                self.commands,
                self.cli_commands,
                self.rpcs,
                self.prompt_sections,
                self.session_env,
                self.idle_tasks,
                self.providers,
                self.provider_instances,
                self.skills,
                self.locales,
            ):
                registry.clear()
            self.generation += 1

    def register_tool(
        self, *, name: str, handler: Handler, **kwargs: Any
    ) -> RegistrationHandle | None:
        if name in self.tools and not kwargs.get("override"):
            return None
        self.tools[name] = dict(name=name, handler=handler, **kwargs)
        return RegistrationHandle("tool", name, self.generation)

    def register_hook(
        self, name: str, callback: Handler, *, hold_stream: bool = False
    ) -> None:
        self.hooks.setdefault(name, []).append(callback)
        if hold_stream:
            self.held_hooks.add(name)

    def register_middleware(self, kind: str, callback: Handler) -> None:
        self.middleware.setdefault(kind, []).append(callback)

    def register_command(
        self, name: str, handler: Handler, description: str = ""
    ) -> RegistrationHandle:
        self.commands[name] = handler
        return RegistrationHandle("command", name, self.generation)

    def register_cli_command(
        self, name: str, help: str, setup_fn: Handler, handler_fn: Handler
    ) -> None:
        self.cli_commands[name] = (setup_fn, handler_fn)

    def register_rpc(self, name: str, handler: Handler) -> None:
        self.rpcs[name] = handler

    def register_system_prompt_section(self, name: str, content: Handler) -> None:
        self.prompt_sections[name] = content

    def register_session_env(
        self, names: list[str] | tuple[str, ...], resolver: Handler
    ) -> None:
        self.session_env.append((tuple(names), resolver))

    def register_idle_task(
        self,
        name: str,
        fn: Handler,
        *,
        interval_hours: float | None = None,
        interval_seconds: float | None = None,
    ) -> None:
        if interval_hours is not None:
            if interval_seconds is not None:
                raise TypeError("supply only one idle interval")
            interval_seconds = interval_hours * 3600.0
        if interval_seconds is None:
            raise TypeError("an idle interval is required")
        self.idle_tasks[name] = (fn, interval_seconds)

    def register_provider(self, role: str, factory: Handler) -> None:
        from .plugin import _PROVIDER_REGISTRARS
        from .types import HostRefusedError

        if role not in _PROVIDER_REGISTRARS:
            raise HostRefusedError(f"unsupported provider role: {role}")
        getattr(self, _PROVIDER_REGISTRARS[role])(factory())
        self.providers[role] = factory

    def _record_provider(self, role: str, provider: object) -> RegistrationHandle:
        contract = providers.PROVIDER_ROLES[role]
        if not isinstance(provider, contract):
            raise TypeError(f"expected a {contract.__name__} instance")
        self.provider_instances[role] = provider
        return RegistrationHandle("provider", role, self.generation)

    def register_tts_provider(
        self, provider: providers.TTSProvider
    ) -> RegistrationHandle:
        return self._record_provider("tts", provider)

    def register_transcription_provider(
        self, provider: providers.TranscriptionProvider
    ) -> RegistrationHandle:
        return self._record_provider("transcription", provider)

    def register_browser_provider(
        self, provider: providers.BrowserProvider
    ) -> RegistrationHandle:
        return self._record_provider("browser", provider)

    def register_delegation_provider(
        self, provider: providers.DelegationProvider
    ) -> RegistrationHandle:
        return self._record_provider("delegation", provider)

    def register_terminal_environment_provider(
        self, provider: providers.TerminalEnvironmentProvider
    ) -> RegistrationHandle:
        return self._record_provider("terminal_env", provider)

    def register_memory_provider(self, provider: providers.MemoryProvider) -> None:
        self._record_provider("memory", provider)

    def register_skill(self, name: str, path: Path) -> None:
        self.skills[name] = path

    def register_locale(self, lang_id: str, path: Path) -> None:
        self.locales[lang_id] = path


async def _await(value: Any) -> Any:
    return await value if inspect.isawaitable(value) else value


def _resolve(value: Any) -> Any:
    if not inspect.isawaitable(value):
        return value
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(_await(value))
    if inspect.iscoroutine(value):
        value.close()
    raise RuntimeError("use ainvoke_tool or afire_hook inside an event loop")


def _args(args: dict[str, Any] | None, kwargs: dict[str, Any]) -> dict[str, Any]:
    if args is not None and kwargs:
        raise TypeError("supply either an argument mapping or keyword arguments")
    return kwargs if args is None else args


class TestHost(RecordingContext):
    """Load a single plugin, exercise it, then unload. Callback errors propagate to the test."""

    __test__ = False

    def __init__(self, plugin: Plugin | str | None = None, **kwargs: Any):
        plugin_id = kwargs.pop("plugin_id", plugin if isinstance(plugin, str) else "")
        super().__init__(plugin_id, **kwargs)
        self._loaded = False
        if isinstance(plugin, Plugin):
            self.register(plugin)

    @property
    def ctx(self) -> RecordingContext:
        return self

    context = ctx

    def register(self, plugin: Plugin) -> Self:
        if self._loaded:
            raise RuntimeError("unload the previous plugin first")
        if not self.plugin_id:
            self.plugin_id = plugin.name
        try:
            plugin.register(self)
        except BaseException:
            self.unload()
            raise
        self._loaded = True
        return self

    load = register

    def unload(self) -> None:
        try:
            super().unload()
        finally:
            self._loaded = False

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc: object) -> None:
        self.unload()

    def invoke_tool(
        self, name: str, /, args: dict[str, Any] | None = None, **kwargs: Any
    ) -> str:
        return _resolve(self.tools[name]["handler"](_args(args, kwargs)))

    call_tool = invoke_tool

    async def ainvoke_tool(
        self, name: str, /, args: dict[str, Any] | None = None, **kwargs: Any
    ) -> str:
        return await _await(self.tools[name]["handler"](_args(args, kwargs)))

    def fire_hook(self, token: Any, **kwargs: Any) -> list[Any]:
        """Return each lowered result in registration order, before any host-specific reducer."""
        callbacks = self.hooks.get(getattr(token, "name", token), ())
        return [_resolve(fn(**kwargs)) for fn in tuple(callbacks)]

    async def afire_hook(self, token: Any, **kwargs: Any) -> list[Any]:
        callbacks = self.hooks.get(getattr(token, "name", token), ())
        return [await _await(fn(**kwargs)) for fn in tuple(callbacks)]

    def run_middleware(
        self, token: Any, next_call: Callable[[Any], Any] | None = None, **kwargs: Any
    ) -> Any:
        """Return the final request payload, or run execution wrappers around ``next_call(payload)``."""
        kind = getattr(token, "name", token)
        callbacks = tuple(self.middleware.get(kind, ()))
        key = "request" if kind.startswith("llm_") else "args"
        payload = kwargs.pop(key)
        kwargs.setdefault("original_" + key, deepcopy(payload))
        if kind.endswith("_request"):
            for fn in callbacks:
                result = fn(**kwargs, **{key: payload})
                if result is not None:
                    payload = result[key]
            return payload

        def dispatch(index: int, value: Any) -> Any:
            if index == len(callbacks):
                return next_call(value) if next_call is not None else value

            def advance(replacement: Any = None) -> Any:
                return dispatch(
                    index + 1, value if replacement is None else replacement
                )

            return callbacks[index](**kwargs, **{key: value}, next_call=advance)

        return dispatch(0, payload)
