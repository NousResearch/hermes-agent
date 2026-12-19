"""Adapt one plugin activation to the native registrars."""

import json
import logging
from collections.abc import Callable, Mapping
from inspect import isawaitable, iscoroutinefunction
from pathlib import Path
from typing import TYPE_CHECKING

from .services import _rebuilt, bind_services, bind_session

if TYPE_CHECKING:
    from hermes_cli.plugin_host_child import RemotePluginContext
    from hermes_cli.plugins_context import PluginContext
    from hermes_sdk import Plugin, SessionService
    from hermes_sdk.commands import CliCommand, IdleTask, Rpc, SlashCommand
    from hermes_sdk.providers import Provider
    from hermes_sdk.hooks import Event, ModelOutput
    from hermes_sdk.plugin import Subscription
    from hermes_sdk.tools import Tool

    Registrar = PluginContext | RemotePluginContext


class Activation:
    def __init__(self, ctx: "Registrar") -> None:
        self.ctx = ctx
        self.services = bind_services(ctx)

    def session(self, session_id: str) -> "SessionService":
        return bind_session(
            self.ctx,
            session_id,
            lambda: self.ctx.session_cwd(),
            lambda: self.ctx.session_surface(),
            lambda: self.ctx.current_cron_execution(),
        )

    def tool_handler(self, tool: "Tool") -> Callable[..., str]:
        from hermes_sdk import ToolCall, ToolError
        from hermes_sdk.tools import ArgumentError
        from tools.registry import tool_error

        def handle(
            args: dict[str, object], session_id: str = "", task_id: str | None = None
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
                _interrupted=self.ctx.tool_interrupted,
                _services=self.services,
                _session=self.session(session_id or ""),
            )
            result = tool.run(call, values)
            if isinstance(result, str):
                return result
            if isinstance(result, ToolError):
                return tool_error(result.message, **result.details)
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
            snapshot = hook.restore(event) if isinstance(event, dict) else event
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
        from hermes_sdk.commands import CliScalar, CliUI, CliValue

        def invoke(
            values: Mapping[str, "CliScalar | list[CliScalar] | None"],
            *,
            cli_echo: Callable[[str], object],
            cli_wait: Callable[[float | None], object],
            cli_choose: Callable[[str, list[str], int], int | None],
            cli_checklist: Callable[[str, list[str], list[int]], list[int] | None],
            cli_ask: Callable[[str, str, bool], str | None],
            cli_confirm: Callable[[str, bool], bool],
            cli_model: Callable[[list[str], str, str], str | None],
        ) -> tuple[str, int] | None:
            frozen: dict[str, CliValue] = {
                key: tuple(value) if isinstance(value, list) else value
                for key, value in values.items()
            }
            context = CliContext(
                self.ctx.plugin_id, self.services, _echo=cli_echo, _wait=cli_wait,
                ui=CliUI(cli_choose, cli_checklist, cli_ask, cli_confirm, cli_model),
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
                    }
                    for arg in item.arguments
                ]
                cli.setdefault(command, []).append(
                    {
                        "path": path,
                        "description": item.description,
                        "fields": fields,
                        "handler": self.cli_handler(item),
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
        from hermes_sdk import providers as spi

        match provider:
            case spi.DelegationProvider():
                handle = self.ctx.register_delegation_provider(provider)
            case spi.WebSearchProvider():
                handle = self.ctx.register_web_search_provider(provider)
            case spi.SecretSource():
                handle = self.ctx.register_secret_source(provider)
            case spi.ContextEngine():
                handle = self.ctx.register_context_engine(provider)
            case spi.ContextReferenceProvider():
                self.ctx.register_context_reference(provider)
                return
            case spi.ComputerUseProvider():
                return  # computer_use.backend selects the package directory, and its loader imports the driver
            case spi.TTSProvider():
                handle = self.ctx.register_tts_provider(provider)
            case spi.TranscriptionProvider():
                handle = self.ctx.register_transcription_provider(provider)
            case spi.ImageGenProvider():
                handle = self.ctx.register_image_gen_provider(provider)
            case spi.VideoGenProvider():
                handle = self.ctx.register_video_gen_provider(provider)
            case spi.BrowserPageBackend():
                handle = self.ctx.register_browser_page_backend(provider)
            case spi.BrowserProvider():
                handle = self.ctx.register_browser_provider(provider)
            case spi.TerminalEnvironmentProvider():
                handle = self.ctx.register_sdk_terminal(provider)
            case spi.ProviderProfile() | spi.ModelProvider():
                raise ValueError(
                    "A model profile belongs in a kind: model-provider package; ship it in a "
                    "directory of this plugin listed under provides_model_providers"
                )
            case _:
                raise TypeError("Unknown provider family")
        if handle is None:
            raise ValueError(f"Registration refused for provider {provider.name}")

    def bind(self, declaration: "Plugin") -> None:
        if declaration.model_factories:
            raise ValueError("Model factories require a kind: model-provider package")
        if declaration.surfaces:
            from hermes_cli.plugin_sdk.surface import bind_surfaces

            bind_surfaces(self.ctx, declaration)
        if declaration.platforms or declaration.endpoints:
            from hermes_cli.plugin_sdk.platform import bind_endpoints, bind_platforms

            bind_platforms(self.ctx, declaration, self.services)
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
        for provider in declaration.providers:
            self.bind_provider(provider)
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
                self.bind_provider(provider)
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

    def start(self, declaration: "Plugin") -> None:
        from hermes_sdk import SetupContext

        setup = declaration.initializer
        if setup is not None:
            from .tasks import SetupTasks

            tasks = SetupTasks(self.ctx.plugin_id)
            self.ctx.on_unload(tasks.close)
            cleanup = setup(SetupContext(self.ctx.plugin_id, self.services, self.ctx.on_unload, tasks.spawn))
            if cleanup is not None:
                self.ctx.on_unload(cleanup)
        self.bind(declaration)
