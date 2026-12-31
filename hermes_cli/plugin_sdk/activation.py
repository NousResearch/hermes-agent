"""Adapt one plugin activation to the native registrars."""

import json
import logging
import sys
import threading
from collections.abc import Callable, Mapping
from functools import partial, wraps
from inspect import isawaitable, iscoroutinefunction
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

from .adapters import DISPOSED_ERROR, _rebuilt
from .delivery import event_delivered
from .services import bind_services
from .sessions import bind_session

if TYPE_CHECKING:
    from hermes_cli.plugin_host_child import RemotePluginContext
    from hermes_cli.plugins_context import PluginContext
    from hermes_sdk import Plugin, Services, SessionService
    from hermes_sdk.commands import CliCommand, IdleTask, Rpc, SlashCommand
    from hermes_sdk.providers import Provider
    from hermes_sdk.hooks import Event, ModelOutput
    from hermes_sdk.plugin import Subscription
    from hermes_sdk.tools import Tool

    Registrar = PluginContext | RemotePluginContext


_PROVIDER_REGISTRARS: Mapping[tuple[str, str], str] = MappingProxyType({
    ("agent.delegation_provider", "DelegationProvider"): "register_delegation_provider",
    ("agent.web_search_provider", "WebSearchProvider"): "register_web_search_provider",
    ("agent.secret_sources.base", "SecretSource"): "register_secret_source",
    ("agent.context_engine", "ContextEngine"): "register_context_engine",
    ("agent.context_references", "ContextReferenceProvider"): "register_context_reference",
    ("tools.computer_use.backend", "ComputerUseProvider"): "",
    ("agent.tts_provider", "TTSProvider"): "register_tts_provider",
    ("agent.transcription_provider", "TranscriptionProvider"): "register_transcription_provider",
    ("agent.image_gen_provider", "ImageGenProvider"): "register_image_gen_provider",
    ("agent.video_gen_provider", "VideoGenProvider"): "register_video_gen_provider",
    ("agent.browser_page_backend", "BrowserPageBackend"): "register_browser_page_backend",
    ("agent.browser_provider", "BrowserProvider"): "register_browser_provider",
    ("agent.terminal_env_provider", "TerminalEnvironmentProvider"): "register_sdk_terminal",
})


def _once(callback: Callable[[], None]) -> Callable[..., None]:
    """Run *callback* once; another thread waits for it, unless it passes ``wait=False``."""
    if not callable(callback):
        raise TypeError("A cleanup callback must be callable")
    lock, done = threading.Lock(), threading.Event()
    runner: int | None = None

    @wraps(callback)
    def release(*, wait: bool = True) -> None:
        nonlocal runner
        me = threading.get_ident()
        with lock:
            mine = runner is None
            if mine:
                runner = me
        if mine:
            try:
                return callback()
            finally:
                done.set()
        if wait and runner != me:  # a callback that releases itself must not wait for itself
            done.wait()

    return release


def _or_none(call: Callable[..., Any]) -> Callable[..., Any]:
    """*call*, answering ``None`` once the plugin host has released it with the command it belonged to."""
    from hermes_cli.plugin_host_wire import HostCallableReleased

    def ask(*args: object) -> Any:
        try:
            return call(*args)
        except HostCallableReleased:
            return None

    return ask


class ProviderRefused(ValueError):
    """The registrar declined a valid provider: its install source, or a name Hermes already uses."""


class Activation:
    def __init__(self, ctx: "Registrar") -> None:
        self.ctx = ctx
        self._disposed = False
        self.services = bind_services(ctx, is_disposed=self._is_disposed)

    def _is_disposed(self) -> bool:
        return self._disposed

    def transport_services(self, in_use: Callable[[], bool]) -> "Services":
        """One chat transport's own services: they outlive an unload while the gateway has it connected."""
        return bind_services(self.ctx, is_disposed=lambda: self._disposed and not in_use())

    def _check_active(self) -> None:
        if self._disposed:
            raise RuntimeError(DISPOSED_ERROR)

    def dispose(self) -> None:
        """Invalidate retained service handles once this activation unloads."""
        self._disposed = True

    def session(self, session_id: str) -> "SessionService":
        def cwd() -> str:
            self._check_active()
            return self.ctx.session_cwd()

        def surface() -> str:
            self._check_active()
            return self.ctx.session_surface()

        def cron():
            self._check_active()
            return self.ctx.current_cron_execution()

        return bind_session(
            self.ctx,
            session_id,
            cwd,
            surface,
            cron,
            is_disposed=self._is_disposed,
        )

    def tool_handler(self, tool: "Tool") -> Callable[..., str]:
        from hermes_sdk import ToolCall, ToolError
        from hermes_sdk.tools import ArgumentError
        from tools.registry import tool_error

        def handle(
            args: dict[str, object], session_id: str = "", task_id: str | None = None,
            conversation_id: str | None = None, user_task: str | None = None,
        ) -> str:
            try:
                values = tool.parse(args)
            except ArgumentError as refusal:
                logging.getLogger(__name__).debug("Refused tool arguments: %s", refusal)
                return tool_error(
                    f"{refusal} The tool was NOT invoked.",
                    error_type="invalid_arguments",
                )
            call = ToolCall(
                session_id or "",
                task_id=task_id,
                conversation_id=conversation_id or None,
                user_task=user_task or None,
                _interrupted=self.ctx.tool_interrupted,
                _services=self.services,
                _session=self.session(session_id or ""),
            )
            result = tool.run(call, values)
            if isinstance(result, str):
                return result
            if isinstance(result, ToolError):
                payload = json.loads(tool_error(result.message))
                for detail_key, detail_value in result.details.items():
                    if detail_key != "error":
                        payload[detail_key] = detail_value
                return json.dumps(payload, allow_nan=False, ensure_ascii=False)
            return json.dumps(result, allow_nan=False, ensure_ascii=False)

        return handle

    def availability(self, tool: "Tool") -> Callable[[], bool] | None:
        check = tool.available
        if check is None:
            return None

        def available() -> bool:
            return check(self.services) is True

        return available

    def hook_handler(self, subscription: "Subscription") -> Callable[..., object]:
        from hermes_sdk import HookContext
        from hermes_sdk.hooks import lower

        def apply(event: "Event | ModelOutput | dict[str, object]", session_id: str) -> object:
            hook = subscription.hook
            try:
                snapshot = hook.restore(event) if isinstance(event, dict) else event
            except (TypeError, ValueError) as exc:
                return {"uninspectable": str(exc)}  # an exception would lose its type on the plugin host wire
            event_delivered()
            ctx = HookContext(
                self.ctx.plugin_id,
                _services=self.services,
                _session=self.session(session_id),
            )
            return lower(hook, subscription.callback(ctx, snapshot))

        return apply

    def command_handler(self, command: "SlashCommand") -> Callable[..., object]:
        from hermes_sdk import CommandContext

        def invoke(
            raw_args: str,
            *,
            session_id: str = "",
            session_key: str = "",
            platform: str = "",
            source: str = "",
        ) -> object:
            ctx = CommandContext(
                session_id or "",
                session_key or "",
                platform or "",
                source or "",
                _services=self.services,
                _session=self.session(session_id or ""),
            )
            return command.callback(ctx, raw_args)

        if not iscoroutinefunction(command.callback):
            return invoke

        async def run(
            raw_args: str,
            *,
            session_id: str = "",
            session_key: str = "",
            platform: str = "",
            source: str = "",
        ) -> object:
            result = invoke(
                raw_args,
                session_id=session_id,
                session_key=session_key,
                platform=platform,
                source=source,
            )
            return await result if isawaitable(result) else result

        return run

    def cli_handler(
        self, command: "CliCommand"
    ) -> Callable[..., tuple[str, int] | None]:
        from hermes_sdk import CliContext, CliResult
        from hermes_sdk.commands import CliOutbound, CliScalar, CliUI, CliValue

        def invoke(
            values: Mapping[str, "CliScalar | list[CliScalar] | None"],
            *,
            cli_echo: Callable[..., object],
            cli_wait: Callable[[float | None], object],
            cli_choose: Callable[..., int | None],
            cli_checklist: Callable[[str, list[str], list[int]], list[int] | None],
            cli_ask: Callable[[str, str, bool], str | None],
            cli_confirm: Callable[[str, bool], bool],
            cli_model: Callable[..., str | None],
            cli_interactive: bool = False,
            cli_read_input: Callable[[bool, int], str] | None = None,
            cli_open_browser: Callable[[str], bool] | None = None,
            cli_channels: Callable[..., Any] | None = None,
            cli_send: Callable[..., Any] | None = None,
        ) -> tuple[str, int] | None:
            frozen: dict[str, CliValue] = {
                key: tuple(value) if isinstance(value, list) else value
                for key, value in values.items()
            }
            context = CliContext(
                self.ctx.plugin_id, self.services, _echo=cli_echo, _wait=cli_wait, _styled=cli_echo,
                ui=CliUI(cli_choose, cli_checklist, cli_ask, cli_confirm, cli_model, interactive=cli_interactive,
                         _read_input=cli_read_input, _open_browser=cli_open_browser),
                _outbound=CliOutbound(_or_none(cli_channels), _or_none(cli_send)) if cli_channels and cli_send else None,
            )
            result = command.callback(context, frozen)
            if result is None:
                return None
            if isinstance(result, str):
                return result, 0
            if isinstance(result, CliResult):
                return result.text, result.status
            raise TypeError("CLI commands must return str, CliResult or None")

        return invoke

    def rpc_handler(self, rpc: "Rpc") -> Callable[..., object]:
        from hermes_sdk.commands import RpcContext

        def invoke(
            params: Mapping[str, object], *, session_id: str | None = None
        ) -> object:
            return rpc.callback(RpcContext(session_id or "", self.services), params)

        return invoke

    def idle_handler(self, task: "IdleTask") -> Callable[[object], str | None]:
        from hermes_cli.plugins_idle_tasks import IdleTaskRun

        def run(state: object) -> str | None:
            return task.callback(self.services, _rebuilt(IdleTaskRun, state))

        return run

    def bind_extensions(self, declaration: "Plugin") -> None:
        from hermes_sdk.commands import AuxiliaryTask, CliCommand, IdleTask, LocaleDir, Rpc, SlashCommand

        cli: dict[str, list[dict[str, object]]] = {}
        for item in declaration.extensions:
            if isinstance(item, SlashCommand):
                registered = self.ctx.register_command(
                    item.name,
                    self.command_handler(item),
                    description=item.description,
                    args_hint=item.args_hint,
                    argument_mode=item.argument_mode,
                    busy_policy=item.busy_policy,
                )
                if registered is None:
                    raise ValueError(f"Cannot register slash command /{item.name}")
            elif isinstance(item, AuxiliaryTask):
                self.ctx.register_auxiliary_task(
                    item.name,
                    display_name=item.display_name,
                    description=item.description,
                    defaults=item.defaults,
                    inherit_from=item.inherit_from,
                )
            elif isinstance(item, Rpc):
                self.ctx.register_rpc(item.name, self.rpc_handler(item))
            elif isinstance(item, IdleTask):
                self.ctx.register_idle_task(
                    item.name,
                    self.idle_handler(item),
                    interval_hours=item.interval_hours,
                    min_idle_hours=item.min_idle_hours,
                    first_run=item.first_run,
                )
            elif isinstance(item, LocaleDir):
                self.ctx.register_locale_dir(str(item.resolve(self._package_root())))
            elif isinstance(item, CliCommand):
                command, *path = item.name.split(" ")
                fields = [
                    {
                        "name": arg.name,
                        "help": arg.help,
                        "flag": arg.flag,
                        "kind": arg.kind.__name__,
                        "choices": arg.choices,
                        "default": arg.default,
                        "optional": arg.optional,
                        "repeat": arg.repeat,
                        "negatable": arg.negatable,
                        "aliases": arg.aliases,
                        "hidden": arg.hidden,
                    }
                    for arg in item.arguments
                ]
                cli.setdefault(command, []).append(
                    {
                        "path": path,
                        "aliases": item.aliases,
                        "description": item.description,
                        "fields": fields,
                        "handler": self.cli_handler(item),
                        "terminal": True,
                        "outbound": True,
                    }
                )
            else:
                self.ctx.register_skill(
                    item.name, item.resolve(self._package_root()), description=item.description
                )
        for command, actions in cli.items():
            self.ctx.register_cli_action(command, actions)

    def _package_root(self) -> Path:
        root = self.ctx.manifest.path
        if not root:
            raise ValueError("Packaged files need a plugin directory")
        return Path(root)

    def bind_provider(self, provider: "Provider") -> None:
        matched: str | None = None
        for (module_name, attr_name), registrar in _PROVIDER_REGISTRARS.items():
            base = getattr(sys.modules.get(module_name), attr_name, None)
            if isinstance(base, type) and isinstance(provider, base):
                if matched is not None:
                    raise TypeError(
                        "Expected one provider instance. Use plugin.memory(factory) for memory."
                    )
                matched = registrar
        if matched is None:
            for module_name, attr_name in (("providers.base", "ProviderProfile"), ("providers.model", "ModelProvider")):
                model_base = getattr(sys.modules.get(module_name), attr_name, None)
                if isinstance(model_base, type) and isinstance(provider, model_base):
                    raise ValueError(
                        "A model profile belongs in a kind: model-provider package; ship it in a "
                        "directory of this plugin listed under provides_model_providers"
                    )
            raise TypeError("Unknown provider family")
        if not matched:
            return  # computer_use.backend selects the package directory, and its loader imports the driver
        handle = getattr(self.ctx, matched)(provider)
        if matched == "register_context_reference":
            return
        if handle is None:
            raise ProviderRefused(f"Registration refused for provider {getattr(provider, 'name', provider)}")

    def _bind_optional_provider(self, provider: "Provider") -> None:
        """Skip a provider Hermes refuses; a broken declaration (``TypeError``) still fails the load."""
        from hermes_cli.plugin_host_wire import PluginHostUnsupported

        try:
            self.bind_provider(provider)
        except (ProviderRefused, PluginHostUnsupported) as refusal:
            logging.getLogger(__name__).warning(
                "Plugin %s loads without an optional provider: %s", self.ctx.plugin_id, refusal)

    def bind(self, declaration: "Plugin") -> None:
        if declaration.model_factories:
            raise ValueError("Model factories require a kind: model-provider package")
        if declaration.surfaces:
            from hermes_cli.plugin_sdk.surface import bind_surfaces

            bind_surfaces(self.ctx, declaration, self.services)
        if declaration.platforms or declaration.endpoints:
            from hermes_cli.plugin_sdk.platform import bind_endpoints, bind_platforms

            bind_platforms(self.ctx, declaration, self.services, self.transport_services)
            bind_endpoints(self.ctx, declaration, self.services)
        self.bind_extensions(declaration)
        for blueprint in declaration.blueprints:
            registered = self.ctx.register_automation_blueprint(
                blueprint.key,
                title=blueprint.title,
                description=blueprint.description,
                schedule_template=blueprint.schedule_template,
                prompt_template=blueprint.prompt_template,
                category=blueprint.category,
                slots=blueprint.slots,
                deliver_default=blueprint.deliver_default,
                skills=blueprint.skills,
                tags=blueprint.tags,
            )
            if registered is None:
                raise ValueError(f"Cannot register automation blueprint {blueprint.key}")
        optional = {id(item) for item in declaration.optional_providers}
        for provider in declaration.providers:
            (self._bind_optional_provider if id(provider) in optional else self.bind_provider)(provider)
        if declaration.provider_factories or declaration.speech_factories:
            from hermes_sdk.providers import TTSProvider, TranscriptionProvider, identity

            seen = {identity(provider) for provider in declaration.providers}
            for factory in (*declaration.provider_factories, *declaration.speech_factories):
                provider = factory(self.services)
                if factory in declaration.speech_factories and not isinstance(provider, (TTSProvider, TranscriptionProvider)):
                    raise TypeError("Expected a TTSProvider or TranscriptionProvider")
                key = identity(provider)
                if key in seen:
                    raise ValueError(f"Duplicate provider: {key[1]}")
                seen.add(key)
                (self._bind_optional_provider if id(factory) in optional else self.bind_provider)(provider)
        for tool in declaration.tools:
            self.ctx.register_tool(
                name=tool.name,
                toolset=tool.toolset or self.ctx.plugin_id,
                emoji=tool.emoji,
                requires_env=list(tool.requires_env),
                schema=tool.schema,
                description=tool.summary,
                handler=self.tool_handler(tool),
                check_fn=self.availability(tool),
                strict_args=True,
                validate_args=tool.validate,
                default_platforms=tool.default_platforms,
            )
        for sub in declaration.subscriptions:
            self.ctx.register_hook(
                sub.hook.name,
                self.hook_handler(sub),
                hold_stream=sub.hold_stream,
                sdk_phase=sub.hook.phase,
            )

        if declaration.wrappers:
            from hermes_cli.middleware import bind_middleware

            bind_middleware(self, declaration.wrappers)

    def _abandoned(self) -> bool:
        """The load deadline passed, so the loader no longer owns what this worker thread still starts."""
        return getattr(self.ctx, "_load_abandoned", False)

    def _release_abandoned(self, releases: list[Callable[[], object]]) -> None:
        """Release everything this load registered now, not when a replacement load unloads."""
        for release in reversed(releases):
            try:
                release()
            except Exception:
                logging.getLogger(__name__).warning(
                    "Plugin %s cleanup after its load timed out failed", self.ctx.plugin_id, exc_info=True
                )

    def start(self, declaration: "Plugin") -> None:
        from hermes_sdk import SetupContext

        registered: list[Callable[[], object]] = []
        lock, active, want_dispose = threading.Lock(), 0, False
        dispose = _once(self.dispose)

        def request_dispose() -> None:
            """Dispose now, or when the last running cleanup returns: it may still use the services."""
            nonlocal want_dispose
            with lock:
                want_dispose = True
                if active:
                    return
            dispose(wait=False)

        def on_unload(callback: Callable[[], None]) -> object:
            once = _once(callback)

            # The loader may hold the discovery lock, which a cleanup running in the setup thread can need,
            # so only the setup thread waits. Counted before it is claimed: a skipped cleanup is always seen.
            @wraps(callback)
            def release(*, wait: bool = False) -> None:
                nonlocal active
                with lock:
                    active += 1
                try:
                    return once(wait=wait)
                finally:
                    with lock:
                        active -= 1
                        last = want_dispose and not active
                    if last:
                        dispose(wait=False)

            registered.append(partial(release, wait=True))
            return None if self._abandoned() else self.ctx.on_unload(release)

        # Register dispose first so reverse-order unload runs plugin cleanup and task shutdown first,
        # then fences any retained Services/SessionService handles (including after failed setup).
        registered.append(request_dispose)
        # Objects Hermes still holds (in the plugin host: a connected chat platform) and the callbacks a forced
        # reload still delivers use the services until released.
        if not self._abandoned():
            (getattr(self.ctx, "on_released", None) or self.ctx._on_released)(request_dispose)
        setup = declaration.initializer
        try:
            if setup is not None:
                from .tasks import SetupTasks

                tasks = SetupTasks(self.ctx.plugin_id)
                on_unload(tasks.close)
                if not self._abandoned():
                    cleanup = setup(SetupContext(self.ctx.plugin_id, self.services, on_unload, tasks.spawn))
                    if cleanup is not None:
                        on_unload(cleanup)
            if not self._abandoned():
                self.bind(declaration)
        finally:
            if self._abandoned():
                self._release_abandoned(registered)
