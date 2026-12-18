"""Bind public declarations to the existing native plugin host."""

import json
import logging
import threading
from collections.abc import Callable, Mapping, Sequence
from inspect import isawaitable, iscoroutinefunction
from pathlib import Path
from types import ModuleType
from typing import TYPE_CHECKING, Any, TypeVar
from urllib.parse import unquote

from hermes_cli.plugin_host_wire import PluginHostUnsupported

if TYPE_CHECKING:
    from hermes_cli.plugin_host_child import RemotePluginContext
    from hermes_cli.plugins_context import PluginContext
    from hermes_sdk import NavigationDecision, OAuthResponse, OAuthStatus, Plugin, SessionService
    from hermes_sdk.commands import CliCommand, Rpc, SlashCommand
    from hermes_sdk.providers import ContextEngine, Provider, ProviderProfile
    from hermes_sdk.plugin import Subscription, Tool

    _Registrar = PluginContext | RemotePluginContext


class HostPolicy:
    """Host-only operations. RPC carries plain decisions, never a matcher or config tree."""

    def __init__(self, home: Callable[[], Path]) -> None:
        self._home = home

    def version(self) -> str:
        from hermes_cli.version_info import get_version_info

        return get_version_info().base_version

    def is_managed(self, key: str) -> bool:
        from hermes_cli.managed_scope import managed_config_keys

        if not all(key.split(".")):
            raise ValueError("Expected a dotted configuration key")
        return any(
            key == pin or key.startswith(pin + ".") or pin.startswith(key + ".")
            for pin in managed_config_keys()
        )

    def redact_registered(self, text: str) -> str:
        from agent.redact import redact_registered_vault_values
        from hermes_cli.plugins_loader import _plugin_home_scope

        with _plugin_home_scope(self._home()):
            return redact_registered_vault_values(text)

    def cache_path(self, path: str) -> str:
        from hermes_cli.plugins_loader import _plugin_home_scope
        from terminal_backends.credential_files import to_agent_visible_cache_path

        with _plugin_home_scope(self._home()):
            return to_agent_visible_cache_path(path)

    def check_read(self, path: str | Path) -> str | None:
        from agent.file_safety import get_read_block_error
        from hermes_cli.plugins_loader import _plugin_home_scope

        with _plugin_home_scope(self._home()):
            return get_read_block_error(str(path))

    def check_write(self, path: str | Path) -> str | None:
        from agent.file_safety import get_write_denied_error
        from hermes_cli.plugins_loader import _plugin_home_scope

        with _plugin_home_scope(self._home()):
            return get_write_denied_error(str(path))

    def check_navigation(self, url: str) -> "NavigationDecision":
        from agent.redact import contains_secret_prefix
        from hermes_cli.plugins_loader import _plugin_home_scope
        from tools.website_policy import check_website_access
        from utils.url_safety import is_always_blocked_url, normalize_url_for_request

        target = normalize_url_for_request(url)
        result: NavigationDecision = {
            "url": None,
            "error": None,
            "host": None,
            "rule": None,
            "source": None,
        }
        if any(
            contains_secret_prefix(s)
            for s in (url, unquote(url), target, unquote(target))
        ):
            result["error"] = (
                "Blocked: URL contains what appears to be an API key or token. "
                "Secrets must not be sent in URLs."
            )
        elif is_always_blocked_url(target):
            result["error"] = "Blocked: URL targets a cloud metadata endpoint"
        else:
            with _plugin_home_scope(self._home()):
                denied = check_website_access(target)
            if denied:
                result.update(
                    error=denied["message"],
                    host=denied["host"],
                    rule=denied["rule"],
                    source=denied["source"],
                )
            else:
                result["url"] = target
        return result


class _Settings:
    def __init__(self, ctx: "_Registrar"):
        self._ctx = ctx

    def get(self, key: str, default: object = None) -> object:
        return self._ctx.get_config(key, default)

    def set(self, key: str, value: object) -> None:
        self._ctx.set_config(key, value)


class _Secrets:
    def __init__(self, ctx: "_Registrar"):
        self._ctx = ctx

    def get(self, name: str) -> str | None:
        return self._ctx.declared_secret(name)

    def location(self) -> str:
        return self._ctx.secret_location()


class _Redaction:
    def __init__(self, ctx: "_Registrar"):
        self._ctx = ctx

    def redact(self, text: str) -> str:
        return self._ctx.redact_text(text, force=True)

    def redact_registered(self, text: str) -> str:
        return self._ctx.policy.redact_registered(text)


class _Llm:
    def __init__(self, ctx: "_Registrar"):
        self._ctx = ctx

    def complete(
        self,
        messages: Sequence[Mapping[str, object]],
        *,
        max_tokens: int | None = None,
        task: str | None = None,
        purpose: str | None = None,
        temperature: float | None = None,
        timeout: float | None = None,
    ) -> str:
        return self._ctx.llm.complete(
            [dict(m) for m in messages],
            max_tokens=max_tokens,
            task=task,
            purpose=purpose,
            temperature=temperature,
            timeout=timeout,
        ).text


_Value = TypeVar("_Value")


class _OAuth:
    def __init__(self, ctx: "_Registrar"):
        self._ctx = ctx

    def status(self, client: str) -> "OAuthStatus":
        from hermes_sdk import OAuthStatus

        return _rebuilt(OAuthStatus, self._ctx.oauth.status(client))

    def request(
        self,
        client: str,
        method: str,
        url: str,
        *,
        json: object = None,
        content: bytes | None = None,
        headers: Mapping[str, str] | None = None,
        timeout: float = 30.0,
    ) -> "OAuthResponse":
        from hermes_sdk import OAuthResponse

        answer = self._ctx.oauth.request(
            client,
            method,
            url,
            json=json,
            content=content,
            headers=None if headers is None else dict(headers),
            timeout=timeout,
        )
        return _rebuilt(OAuthResponse, answer)

    def sign_in(
        self, client: str, *, open_browser: bool = True, timeout: float | None = None
    ) -> "OAuthStatus":
        from hermes_sdk import OAuthStatus

        status = self._ctx.oauth.sign_in(
            client, open_browser=open_browser, timeout=timeout
        )
        return _rebuilt(OAuthStatus, status)

    def sign_out(self, client: str) -> bool:
        return bool(self._ctx.oauth.sign_out(client))


def _rebuilt(cls: type[_Value], value: object) -> _Value:
    """*value* as *cls*: a host-mode answer arrives as a field mapping."""
    if isinstance(value, cls):
        return value
    if isinstance(value, Mapping):
        return cls(**{str(key): field for key, field in value.items()})
    raise TypeError(f"Expected {cls.__name__}, got {type(value).__name__}")


def _media_dir(kind: str) -> Path:
    from agent.provider_media import GENERATED_SUBDIR, cache_dir

    return cache_dir(f"{GENERATED_SUBDIR}/{kind}")


class _Activation:
    def __init__(self, ctx: "_Registrar") -> None:
        from hermes_sdk import Services

        self.ctx = ctx
        self.services = Services(
            _Settings(ctx),
            _Secrets(ctx),
            _Llm(ctx),
            _Redaction(ctx),
            ctx.policy,
            _OAuth(ctx),
            lambda: Path(ctx.state.data_dir),
            _media_dir,
            ctx.has_provider,
        )

    def session(self, session_id: str) -> "SessionService":
        from hermes_sdk import SessionService

        return SessionService(
            session_id,
            lambda: self.ctx.session_cwd(),
            lambda: self.ctx.session_surface(),
        )

    def tool_handler(self, tool: "Tool") -> Callable[..., str]:
        from hermes_sdk import ToolCall, ToolError
        from hermes_sdk.plugin import ArgumentError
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

        def apply(event: Any, session_id: str) -> object:
            hook = subscription.hook
            if isinstance(event, dict):
                event = hook.restore(event)
            ctx = HookContext(
                self.ctx.plugin_id,
                _services=self.services,
                _session=self.session(session_id),
            )
            return lower(hook, subscription.callback(ctx, event))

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
        from hermes_sdk.commands import CliScalar, CliValue

        def invoke(
            values: Mapping[str, "CliScalar | list[CliScalar] | None"],
            *,
            cli_echo: Callable[[str], object],
            cli_wait: Callable[[float | None], object],
        ) -> tuple[str, int] | None:
            frozen: dict[str, CliValue] = {
                key: tuple(value) if isinstance(value, list) else value
                for key, value in values.items()
            }
            context = CliContext(
                self.ctx.plugin_id, self.services, _echo=cli_echo, _wait=cli_wait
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

    def bind_extensions(self, declaration: "Plugin") -> None:
        from hermes_sdk.commands import AuxiliaryTask, CliCommand, Rpc, SlashCommand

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
                root = self.ctx.manifest.path
                if not root:
                    raise ValueError("A packaged skill needs a plugin directory")
                self.ctx.register_skill(
                    item.name, item.resolve(Path(root)), description=item.description
                )
        for command, actions in cli.items():
            self.ctx.register_cli_action(command, actions)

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
            case spi.TTSProvider():
                handle = self.ctx.register_tts_provider(provider)
            case spi.TranscriptionProvider():
                handle = self.ctx.register_transcription_provider(provider)
            case spi.ImageGenProvider():
                handle = self.ctx.register_image_gen_provider(provider)
            case spi.VideoGenProvider():
                handle = self.ctx.register_video_gen_provider(provider)
            case spi.BrowserPageBackend():
                # Vault fills must stay local. Refusing fills must not hide the browser tools.
                try:
                    self.ctx.register_browser_page_backend(provider)
                except PluginHostUnsupported:
                    logging.getLogger(__name__).warning(
                        "Browser page fills unavailable in plugin isolation"
                    )
                return
            case spi.BrowserProvider():
                handle = self.ctx.register_browser_provider(provider)
            case spi.TerminalEnvironmentProvider():
                handle = self.ctx.register_terminal_environment_provider(provider)
            case spi.ProviderProfile():
                raise ValueError(
                    "A model profile belongs in a kind: model-provider package; ship it in a "
                    "directory of this plugin listed under provides_model_providers"
                )
            case _:
                raise TypeError("Unknown provider family")
        if handle is None:
            raise ValueError(f"Registration refused for provider {provider.name}")

    def bind(self, declaration: "Plugin") -> None:
        if declaration.surfaces:
            from hermes_cli.plugin_surface import bind_surfaces

            bind_surfaces(self.ctx, declaration)
        if declaration.platforms or declaration.platform_handlers:
            from hermes_cli.plugin_platform import bind_platforms

            bind_platforms(self.ctx, declaration, self.services)
        self.bind_extensions(declaration)
        for provider in declaration.providers:
            self.bind_provider(provider)
        if declaration.speech_factories:
            from hermes_sdk.providers import TTSProvider, TranscriptionProvider, identity

            seen = {identity(provider) for provider in declaration.providers}
            for factory in declaration.speech_factories:
                speech = factory(self.services)
                if not isinstance(speech, (TTSProvider, TranscriptionProvider)):
                    raise TypeError("Expected a TTSProvider or TranscriptionProvider")
                key = identity(speech)
                if key in seen:
                    raise ValueError(f"Duplicate provider: {key[1]}")
                seen.add(key)
                self.bind_provider(speech)
        for tool in declaration.tools:
            self.ctx.register_tool(
                name=tool.name,
                toolset=tool.toolset or self.ctx.plugin_id,
                emoji=tool.emoji,
                requires_env=list(tool.requires_env),
                schema=tool.schema,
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
            cleanup = setup(
                SetupContext(self.ctx.plugin_id, self.services, self.ctx.on_unload)
            )
            if cleanup is not None:
                self.ctx.on_unload(cleanup)
        self.bind(declaration)


def _declaration(module: object) -> "Plugin | None":
    declaration = vars(module).get("plugin") if isinstance(module, ModuleType) else None
    if declaration is None:
        return None
    from hermes_sdk import Plugin

    if not isinstance(declaration, Plugin):
        return None
    legacy = vars(module).get("register")
    return None if callable(legacy) and not declaration.owns(legacy) else declaration


_notice_lock = threading.Lock()
_notified: set[str] = set()


def legacy_entry(module: object) -> bool:
    """Only a module with an active register function needs the author migration note."""
    return (
        isinstance(module, ModuleType)
        and callable(vars(module).get("register"))
        and _declaration(module) is None
    )


def note_legacy_entry(name: str, source: str) -> None:
    """The parent owns notices so a plugin-host restart cannot repeat one."""
    if source not in {"user", "project"}:
        return
    with _notice_lock:
        if name in _notified:
            return
        _notified.add(name)
    logging.getLogger("hermes_cli.plugins").warning(
        "Plugin %s uses register(ctx). New Python catalog entries use hermes_sdk.Plugin. "
        "No removal is scheduled; support continues for at least one full calendar month "
        "and through two subsequent minor releases after notice.",
        name,
    )


def declared_capabilities(module: object) -> dict[str, list[str]] | None:
    """Read only the exported Plugin that the native loader would select."""
    declaration = _declaration(module)
    if declaration is None:
        return None
    return declaration.declarations()


def publish_profiles(
    module: object, publish: Callable[["ProviderProfile"], None]
) -> None:
    """Replay a model package into its caller's existing staging or capture layer."""
    declaration = _declaration(module)
    if declaration is None:
        return
    from hermes_sdk.providers import ProviderProfile

    if (
        declaration.tools
        or declaration.subscriptions
        or declaration.wrappers
        or declaration.platforms
        or declaration.platform_handlers
        or declaration.surfaces
        or declaration.extensions
        or declaration.initializer
        or declaration.memory_factory
        or declaration.speech_factories
    ):
        raise ValueError("A model-provider package may declare only model profiles")
    for profile in declaration.providers:
        if not isinstance(profile, ProviderProfile):
            raise TypeError("Expected a ProviderProfile in a model-provider package")
        publish(profile)


def declared_engine(module: object) -> "ContextEngine | None":
    """A category lookup needs only a fresh engine, never unrelated tools or profile setup."""
    declaration = _declaration(module)
    if declaration is None:
        return None
    from hermes_sdk.providers import ContextEngine

    engines = [p for p in declaration.providers if isinstance(p, ContextEngine)]
    if len(engines) != 1:
        raise ValueError("Expected one declared context engine")
    return engines[0].clone_for_agent()


def memory_registration(module: object) -> Callable[[Any], None] | None:
    """Memory managers request fresh instances without repeating profile setup or tool registration."""
    declaration = _declaration(module)
    if declaration is None:
        return None
    factory = declaration.memory_factory

    if factory is None:
        raise ValueError("A memory package must declare plugin.memory(factory)")

    def collect(ctx: Any) -> None:
        from hermes_sdk.providers import MemoryProvider

        provider = factory()
        if not isinstance(provider, MemoryProvider):
            raise TypeError("A memory factory must return a MemoryProvider")
        ctx.register_memory_provider(provider)

    return collect


def _resolve(
    module: object, bind: Callable[[_Activation, "Plugin"], None]
) -> Callable[["_Registrar"], object] | None:
    """A native entry point wins unless it is itself one of the exported declarations."""
    legacy = getattr(module, "register", None)
    declaration = _declaration(module)
    if declaration is None:
        return legacy if callable(legacy) else None

    def register(ctx: "_Registrar") -> None:
        bind(_Activation(ctx), declaration)

    return register


def registration(module: object) -> Callable[["_Registrar"], object] | None:
    return _resolve(module, _Activation.start)


def inspection(module: object) -> Callable[["_Registrar"], object] | None:
    bind = _resolve(module, _Activation.bind)
    declaration = _declaration(module)
    if bind is None or declaration is None or declaration.memory_factory is None:
        return bind
    collect = memory_registration(module)

    def inspect(ctx: "_Registrar") -> None:
        bind(ctx)
        if collect is not None:
            collect(ctx)

    return inspect
