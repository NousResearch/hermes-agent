"""Bind SDK transports, buttons and API routes to the gateway's registrars."""

from collections.abc import Awaitable, Callable, Mapping
from inspect import Parameter, isawaitable, iscoroutinefunction
from typing import TYPE_CHECKING, Any

from hermes_cli.plugin_host_wire import restore
from hermes_sdk.commands import CliContext, CliUI
from hermes_sdk.platform import (
    Button,
    ButtonPress,
    HttpRoute,
    Outbound,
    Platform,
    PlatformAdapter,
    PlatformSettings,
    Receipt,
    RouteRequest,
    RouteResponse,
)
from hermes_sdk.tools import availability_check, declaration

from .adapters import _rebuilt

if TYPE_CHECKING:
    from hermes_cli.plugin_sdk.activation import Registrar
    from hermes_sdk import Plugin, Services


def bind_platforms(
    ctx: "Registrar", declaration: "Plugin", services: "Services"
) -> None:
    for platform in declaration.platforms:
        bind_platform(ctx, platform, services)


def _with_settings(callback: Callable[..., Any], leading: int) -> Callable[..., Any]:
    """*callback* as ``call(*leading arguments, settings)``. The settings reach only a callback that asks for
    them: one more required parameter, or any parameter annotated ``PlatformSettings``."""
    try:
        params = list(declaration(callback).parameters.values())
    except (TypeError, ValueError):  # no readable signature
        params = []
    positional = [p for p in params if p.kind in (Parameter.POSITIONAL_ONLY, Parameter.POSITIONAL_OR_KEYWORD)]
    beyond = [*positional[leading:], *(p for p in params if p.kind is Parameter.KEYWORD_ONLY)]
    wanted = next((p for p in beyond if p.default is Parameter.empty or _is_settings(p.annotation)), None)
    if wanted is None:
        return lambda *args: callback(*args[:leading])
    if wanted.kind is Parameter.POSITIONAL_ONLY:
        return lambda *args: callback(*args)
    return lambda *args: callback(*args[:leading], **{wanted.name: args[leading]})


def _is_settings(annotation: object) -> bool:
    if annotation is PlatformSettings:
        return True
    text = annotation if isinstance(annotation, str) else getattr(annotation, "__forward_arg__", None) or str(annotation)
    return "PlatformSettings" in text


def _predicate(check: Callable[..., bool], services: "Services") -> Callable[[Callable[[], object]], bool]:
    """A yes/no callback taking nothing, the services, or both; the settings are read only when it wants them."""
    if iscoroutinefunction(check):
        raise TypeError("Expected a synchronous predicate")
    required = [p for p in declaration(check).parameters.values()
                if p.default is Parameter.empty and p.kind not in (Parameter.VAR_POSITIONAL, Parameter.VAR_KEYWORD)]
    if len(required) < 2 and not any(_is_settings(p.annotation) for p in declaration(check).parameters.values()):
        plain = availability_check(check)
        return lambda _settings: plain(services) is True
    asks = _with_settings(check, 1)
    return lambda settings: asks(services, _as_settings(settings())) is True


def _as_settings(value: object) -> PlatformSettings:
    """Settings that crossed the plugin host arrive as a field mapping."""
    return restore(value, PlatformSettings)


def _setup(ctx: "Registrar", platform: Platform, services: "Services") -> Callable[..., None]:
    setup = platform.setup
    assert setup is not None

    def run(_values: Mapping[str, object], *, cli_echo: Any, cli_wait: Any, cli_choose: Any, cli_checklist: Any,
            cli_ask: Any, cli_confirm: Any, cli_model: Any) -> None:
        setup(CliContext(
            ctx.plugin_id, services, _echo=cli_echo, _wait=cli_wait,
            ui=CliUI(cli_choose, cli_checklist, cli_ask, cli_confirm, cli_model),
        ))

    return run


def _callbacks(ctx: "Registrar", platform: Platform, services: "Services") -> dict[str, Callable[..., Any]]:
    """The optional callbacks the plugin declared, each bound to its services."""
    found: dict[str, Callable[..., Any]] = {}
    if platform.configured is not None:
        configured = _predicate(platform.configured, services)
        found["configured"] = lambda settings: configured(lambda: settings)
    if (seed := platform.seed) is not None:
        found["seed"] = lambda: dict(seed(services))
    if platform.credential is not None:
        credential = _with_settings(platform.credential, 1)
        found["credential"] = lambda settings: credential(services, _as_settings(settings))
    if platform.standalone_send is not None:
        send = _with_settings(platform.standalone_send, 2)

        async def deliver(message: object, settings: object) -> Receipt:
            reply = send(services, restore(message, Outbound), _as_settings(settings))
            return await reply if isawaitable(reply) else reply

        found["standalone_send"] = deliver
    if (parse := platform.parse_target) is not None:
        found["parse_target"] = lambda ref: parse(ref)
    if platform.setup is not None:
        found["setup"] = _setup(ctx, platform, services)
    return found


def bind_platform(ctx: "Registrar", platform: Platform, services: "Services") -> None:
    """Each gateway adapter gets its own transport, built beside the plugin, including in a separate host."""
    build = _with_settings(platform.create, 1)

    def create(settings: object) -> PlatformAdapter:
        return build(services, _as_settings(settings))

    available = _predicate(platform.available, services)
    ctx.register_sdk_platform(
        platform.name,
        platform.label,
        available=lambda: available(lambda: services.settings.platform(platform.name)),
        create=create,
        cards=platform.cards,
        access_policy=platform.access_policy,
        streaming_voice=platform.streaming_voice,
        callbacks=_callbacks(ctx, platform, services),
        env={
            field: getattr(platform, field)
            for field in (
                "home_channel_env", "allowed_users_env", "allow_all_env", "allow_bots_env",
                "group_allowed_chats_env", "dm_policy_env", "group_policy_env",
            )
        },
        allowlist_suppresses_pairing=platform.allowlist_suppresses_pairing,
        send_policy=platform.send_policy,
        traits=platform.traits,
    )


def bind_endpoints(
    ctx: "Registrar", declaration: "Plugin", services: "Services"
) -> None:
    """Hermes checks each tap or request before the callback runs beside the plugin."""
    for endpoint in declaration.endpoints:
        if isinstance(endpoint, Button):
            bind_button(ctx, endpoint, services)
        else:
            bind_route(ctx, endpoint, services)


def _as_button_press(tap: object) -> ButtonPress:
    """A tap that crossed the plugin host arrives as a field mapping."""
    return _rebuilt(ButtonPress, tap)


def _as_route_request(request: object) -> RouteRequest:
    """A request that crossed the plugin host arrives as a field mapping."""
    return _rebuilt(RouteRequest, request)


def bind_button(ctx: "Registrar", button: Button, services: "Services") -> None:
    def press(tap: ButtonPress) -> str | None | Awaitable[str | None]:
        return button.callback(services, _as_button_press(tap))

    ctx.register_sdk_button(button.prefix, press)


def bind_route(ctx: "Registrar", route: HttpRoute, services: "Services") -> None:
    def handle(request: RouteRequest) -> RouteResponse | Awaitable[RouteResponse]:
        return route.callback(services, _as_route_request(request))

    ctx.register_sdk_http_route(route.method, route.path, handle)
