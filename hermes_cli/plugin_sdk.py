"""Bind public declarations to the existing native plugin host."""

import json
from collections.abc import Callable
from types import ModuleType
from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from hermes_sdk.plugin import OutputHandler, Tool


class _Registrar(Protocol):
    @property
    def plugin_id(self) -> str: ...

    def register_tool(
        self,
        *,
        name: str,
        toolset: str,
        schema: dict[str, object],
        handler: Callable[..., str],
        check_fn: Callable[[], bool] | None = None,
        strict_args: bool = False,
    ) -> object: ...

    def register_hook(
        self, hook_name: str, callback: Callable[..., str | None]
    ) -> object: ...


def _tool_handler(tool: "Tool") -> Callable[..., str]:
    from hermes_sdk import ToolCall

    def handle(args: dict[str, object], session_id: str = "") -> str:
        result = tool.invoke(ToolCall(session_id or ""), args)
        return (
            result if isinstance(result, str) else json.dumps(result, allow_nan=False)
        )

    return handle


def _output_handler(plugin_id: str, fn: "OutputHandler") -> Callable[..., str | None]:
    from hermes_sdk import HookContext, ModelOutput

    def apply(
        response_text: str,
        session_id: str,
        model: str,
        platform: str,
        turn_id: str | None = None,
    ) -> str | None:
        event = ModelOutput(response_text, session_id, model, platform, turn_id)
        result = fn(HookContext(plugin_id), event)
        if result is not None and not isinstance(result, str):
            raise TypeError(f"{plugin_id}: model.output must return str or None")
        return result

    return apply


def registration(module: object) -> Callable[[_Registrar], object] | None:
    """Existing register functions take precedence, including on mixed packages."""
    legacy = getattr(module, "register", None)
    declaration = vars(module).get("plugin") if isinstance(module, ModuleType) else None
    if declaration is None:
        return legacy if callable(legacy) else None

    from hermes_sdk import Plugin, model

    if not isinstance(declaration, Plugin):
        return legacy if callable(legacy) else None
    if (
        callable(legacy)
        and not any(t.function is legacy for t in declaration.tools)
        and not any(fn is legacy for fn in declaration.outputs)
    ):
        return legacy

    def register(ctx: _Registrar) -> None:
        for tool in declaration.tools:
            ctx.register_tool(
                name=tool.name,
                toolset=ctx.plugin_id,
                schema=tool.schema,
                handler=_tool_handler(tool),
                check_fn=tool.available,
                strict_args=True,
            )
        for fn in declaration.outputs:
            ctx.register_hook(model.output.value, _output_handler(ctx.plugin_id, fn))

    return register
