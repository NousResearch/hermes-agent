"""Bind public declarations to the existing native plugin host."""

import json
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from types import ModuleType
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from hermes_cli.plugin_host_child import RemotePluginContext
    from hermes_cli.plugins_context import PluginContext
    from hermes_sdk import Plugin, SessionService
    from hermes_sdk.plugin import Subscription, Tool

    _Registrar = PluginContext | RemotePluginContext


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


class _Redaction:
    def __init__(self, ctx: "_Registrar"):
        self._ctx = ctx

    def redact(self, text: str) -> str:
        return self._ctx.redact_text(text, force=True)


class _Llm:
    def __init__(self, ctx: "_Registrar"):
        self._ctx = ctx

    def complete(
        self, messages: Sequence[Mapping[str, object]], *, max_tokens: int | None = None
    ) -> str:
        return self._ctx.llm.complete(
            [dict(m) for m in messages], max_tokens=max_tokens
        ).text


class _Activation:
    def __init__(self, ctx: "_Registrar") -> None:
        from hermes_sdk import Services

        self.ctx = ctx
        self.services = Services(
            _Settings(ctx),
            _Secrets(ctx),
            _Llm(ctx),
            _Redaction(ctx),
            lambda: Path(ctx.state.data_dir),
        )

    def session(self, session_id: str) -> "SessionService":
        from hermes_sdk import SessionService

        return SessionService(
            session_id,
            lambda: self.ctx.session_cwd(),
            lambda: self.ctx.session_surface(),
        )

    def tool_handler(self, tool: "Tool") -> Callable[..., str]:
        from hermes_sdk import ToolCall

        def handle(args: dict[str, object], session_id: str = "") -> str:
            call = ToolCall(
                session_id or "",
                _services=self.services,
                _session=self.session(session_id or ""),
            )
            result = tool.invoke(call, args)
            return (
                result
                if isinstance(result, str)
                else json.dumps(result, allow_nan=False)
            )

        return handle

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

    def bind(self, declaration: "Plugin") -> None:
        for tool in declaration.tools:
            self.ctx.register_tool(
                name=tool.name,
                toolset=self.ctx.plugin_id,
                schema=tool.schema,
                handler=self.tool_handler(tool),
                check_fn=tool.available,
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


def _resolve(
    module: object, bind: Callable[[_Activation, "Plugin"], None]
) -> Callable[["_Registrar"], object] | None:
    """A native entry point wins unless it is itself one of the exported declarations."""
    legacy = getattr(module, "register", None)
    declaration = vars(module).get("plugin") if isinstance(module, ModuleType) else None
    if declaration is None:
        return legacy if callable(legacy) else None

    from hermes_sdk import Plugin

    if not isinstance(declaration, Plugin):
        return legacy if callable(legacy) else None
    if callable(legacy) and not declaration.owns(legacy):
        return legacy

    def register(ctx: "_Registrar") -> None:
        bind(_Activation(ctx), declaration)

    return register


def registration(module: object) -> Callable[["_Registrar"], object] | None:
    return _resolve(module, _Activation.start)


def inspection(module: object) -> Callable[["_Registrar"], object] | None:
    return _resolve(module, _Activation.bind)
