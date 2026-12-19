"""Project host-owned prompts and approval requests before invoking plugin callbacks."""

from collections.abc import Awaitable, Callable, Mapping
from dataclasses import fields
from inspect import isawaitable
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from hermes_cli.approval_transport import ApprovalDecision, ApprovalPresentFn, ApprovalRequest
    from hermes_cli.plugin_sdk.activation import Registrar
    from hermes_sdk import Plugin
    from hermes_sdk.surface import ApprovalDecision as SdkDecision
    from hermes_sdk.surface import Presenter, PromptSession, Resolver


def _approval_handler(
    present: "Presenter",
) -> Callable[[dict[str, Any]], Awaitable[list[str]]]:
    from hermes_sdk.surface import ApprovalDecision, ApprovalRequest

    async def encode(answer: "SdkDecision | Awaitable[SdkDecision]") -> list[str]:
        result = await answer if isawaitable(answer) else answer
        if type(result) is not ApprovalDecision:
            raise TypeError(
                "Return request.respond(choice) from the approval presenter"
            )
        values = [result.request_id, result.request_digest, result.choice]
        if not all(type(value) is str for value in values):
            raise TypeError("Invalid approval decision fields")
        return values

    def deliver(data: dict[str, Any]) -> Awaitable[list[str]]:
        data["allowed_choices"] = tuple(data["allowed_choices"])
        data["pattern_keys"] = tuple(data["pattern_keys"])
        return encode(present(ApprovalRequest(**data)))

    return deliver


def approval_presenter(
    callback: Callable[[dict[str, Any]], object],
) -> "ApprovalPresentFn":
    """Keep the native request in the parent and validate the guest's own correlation, not ours."""
    from hermes_cli.approval_transport import ApprovalDecision

    async def decode(reply: object) -> "ApprovalDecision":
        if isawaitable(reply):
            reply = await reply
        match reply:
            case [str() as request_id, str() as digest, str() as choice]:
                return ApprovalDecision(request_id, digest, choice)
            case _:
                raise TypeError("Malformed approval reply")

    def present(request: "ApprovalRequest") -> "Awaitable[ApprovalDecision]":
        display = {
            "schema_version": request.schema_version,
            "request_id": request.request_id,
            "digest": request.digest,
            "command": request.command,
            "description": request.description,
            "pattern_key": request.pattern_key,
            "pattern_keys": request.pattern_keys,
            "surface": request.surface,
            "timeout_seconds": request.timeout_seconds,
            "allowed_choices": request.allowed_choices,
        }
        return decode(callback(display))

    return present


def prompt_projection(
    callback: Callable[[Mapping[str, Any]], str],
) -> Callable[[Mapping[str, object]], str]:
    """Discard private fields before the session facts cross the wire."""
    from hermes_sdk.surface import PromptSession

    def render(info: Mapping[str, object]) -> str:
        return callback(
            {
                field.name: info[field.name]
                for field in fields(PromptSession)
                if type(info.get(field.name)) is str
            }
        )

    return render


def _renderer(
    render: Callable[["PromptSession"], str],
) -> Callable[[Mapping[str, str]], str]:
    from hermes_sdk.surface import PromptSession

    return lambda data: render(PromptSession(**data))


def _env_resolver(resolve: "Resolver") -> "Resolver":
    def values(session_id: str) -> dict[str, str | None]:
        return {
            k: v
            for k, v in (resolve(session_id) or {}).items()
            if type(k) is str and (v is None or type(v) is str)
        }

    return values


def bind_surfaces(ctx: "Registrar", declaration: "Plugin") -> None:
    from hermes_sdk.surface import (
        ApprovalTransport,
        RedactionPatterns,
        SessionEnv,
        SystemPromptSection,
    )

    for item in declaration.surfaces:
        if isinstance(item, ApprovalTransport):
            ctx.register_approval_presenter(item.name, _approval_handler(item.present))
        elif isinstance(item, SystemPromptSection):
            content = (
                item.content
                if isinstance(item.content, str)
                else _renderer(item.content)
            )
            ctx.register_prompt_renderer(
                item.id, content, max_chars=item.max_chars
            )
        elif isinstance(item, RedactionPatterns):
            ctx.register_redaction_patterns(item.patterns)
        elif isinstance(item, SessionEnv):
            ctx.register_session_env(item.names, _env_resolver(item.resolver))
