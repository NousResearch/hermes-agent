"""Bind SDK transports, buttons and API routes to the gateway's registrars."""

from collections.abc import Awaitable
from typing import TYPE_CHECKING

from hermes_sdk.platform import (
    Button,
    ButtonPress,
    HttpRoute,
    Platform,
    PlatformAdapter,
    RouteRequest,
    RouteResponse,
)
from hermes_sdk.tools import availability_check

from .adapters import _rebuilt

if TYPE_CHECKING:
    from hermes_cli.plugin_sdk.activation import Registrar
    from hermes_sdk import Plugin, Services


def bind_platforms(
    ctx: "Registrar", declaration: "Plugin", services: "Services"
) -> None:
    for platform in declaration.platforms:
        bind_platform(ctx, platform, services)


def bind_platform(ctx: "Registrar", platform: Platform, services: "Services") -> None:
    """Each gateway adapter gets its own transport, built beside the plugin, including in a separate host."""

    def create() -> PlatformAdapter:
        return platform.create(services)

    available = availability_check(platform.available)
    ctx.register_sdk_platform(
        platform.name,
        platform.label,
        available=lambda: available(services) is True,
        create=create,
        cards=platform.cards,
        access_policy=platform.access_policy,
        streaming_voice=platform.streaming_voice,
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
