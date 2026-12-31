"""Bind SDK transports, buttons, API routes and webhook consumers to the gateway's registrars."""

import re
import weakref
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from inspect import Parameter, Signature, isawaitable, iscoroutinefunction
from types import NoneType, UnionType
from typing import TYPE_CHECKING, Any, ForwardRef, Union, get_args, get_origin

from gateway.platform_adapter import transport_held
from hermes_cli.plugin_host_wire import restore
from hermes_sdk.commands import CliContext, CliUI
from hermes_sdk.platform import (
    Button,
    ButtonPress,
    HttpRoute,
    IngressConsumer,
    IngressNotification,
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

    TransportServices = Callable[[Callable[[], bool]], Services]


def bind_platforms(
    ctx: "Registrar", declaration: "Plugin", services: "Services", transport_services: "TransportServices",
) -> None:
    for platform in declaration.platforms:
        bind_platform(ctx, platform, services, transport_services)


_SETTINGS_NAME = re.compile(r"(?:\w+\.)*PlatformSettings")
_OPTIONAL = re.compile(r"(?:\w+\.)*Optional\[(.+)\]")


def _is_settings(annotation: object) -> bool:
    """Whether a parameter is declared as `PlatformSettings` or that or `None`, evaluated or as source text."""
    if isinstance(annotation, ForwardRef):
        annotation = annotation.__forward_arg__
    if isinstance(annotation, str):
        text = annotation.strip().strip("'\"")
        if (optional := _OPTIONAL.fullmatch(text)) is not None:
            text = optional[1]
        arms = [arm for part in text.split("|") if (arm := part.strip().strip("'\"")) != "None"]
        return len(arms) == 1 and _SETTINGS_NAME.fullmatch(arms[0]) is not None
    if get_origin(annotation) in (Union, UnionType):
        members = [arm for arm in get_args(annotation) if arm is not NoneType]
        return len(members) == 1 and _is_settings(members[0])
    return annotation is PlatformSettings


@dataclass(frozen=True, slots=True)
class _CallPlan:
    """How Hermes calls one plugin callback, read from its signature once."""

    signature: Signature | None  # None when Python cannot read it
    settings: Parameter | None  # what receives the platform's settings, if anything does


def _call_plan(callback: Callable[..., Any], leading: int) -> _CallPlan:
    """The settings go to the parameter annotated `PlatformSettings`, else to the one required parameter after
    the *leading* arguments. A callback Hermes could not call that way is refused here, when the plugin loads."""
    try:
        signature = declaration(callback)
    except (TypeError, ValueError):
        return _CallPlan(None, None)
    params = list(signature.parameters.values())
    positional = [p for p in params if p.kind in (Parameter.POSITIONAL_ONLY, Parameter.POSITIONAL_OR_KEYWORD)]
    beyond = [*positional[leading:], *(p for p in params if p.kind is Parameter.KEYWORD_ONLY)]
    required = [p for p in beyond if p.default is Parameter.empty]
    annotated = [p for p in params if _is_settings(p.annotation)]
    wanted = next(iter(annotated or required), None)
    if wanted is None:
        return _CallPlan(signature, None)
    label = getattr(callback, "__name__", "callback")
    if wanted not in beyond or len(annotated) > 1:
        raise TypeError(f"{label}: declare one PlatformSettings parameter, after the {leading} other argument(s)")
    if unknown := [p.name for p in required if p is not wanted]:
        raise TypeError(f"{label}: Hermes has no value for {', '.join(unknown)}")
    if len(positional) < leading and not any(p.kind is Parameter.VAR_POSITIONAL for p in params):
        raise TypeError(f"{label}: {wanted.name} must come after the {leading} other argument(s)")
    if wanted.kind is Parameter.POSITIONAL_ONLY and wanted is not beyond[0]:
        raise TypeError(f"{label}: {wanted.name} cannot be positional-only")
    return _CallPlan(signature, wanted)


def _with_settings(callback: Callable[..., Any], leading: int, plan: _CallPlan | None = None) -> Callable[..., Any]:
    """*callback* as ``call(*leading arguments, settings)``. The settings reach only a callback that asks."""
    wanted = (plan or _call_plan(callback, leading)).settings
    if wanted is None:
        return lambda *args: callback(*args[:leading])
    if wanted.kind is Parameter.POSITIONAL_ONLY:
        return lambda *args: callback(*args)
    return lambda *args: callback(*args[:leading], **{wanted.name: args[leading]})


def _predicate(check: Callable[..., bool], services: "Services") -> Callable[[Callable[[], object]], bool]:
    """A yes/no callback taking nothing, the services, or both; the settings are read only when it wants them."""
    if iscoroutinefunction(check):
        raise TypeError("Expected a synchronous predicate")
    plan = _call_plan(check, 1)
    if plan.settings is None:
        plain = availability_check(check, plan.signature)
        return lambda _settings: plain(services) is True
    asks = _with_settings(check, 1, plan)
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
    if (syntax := platform.target_ref_syntax) is not None:
        found["target_ref_syntax"] = lambda ref: syntax(ref)
    if (binds := platform.binds_port) is not None:
        found["binds_port"] = lambda settings: binds(_as_settings(settings)) is True
    if platform.config_connected is not None:
        connected = _predicate(platform.config_connected, services)
        found["config_connected"] = lambda settings: connected(lambda: settings)
    if platform.setup is not None:
        found["setup"] = _setup(ctx, platform, services)
    return found


def bind_platform(ctx: "Registrar", platform: Platform, services: "Services",
                  transport_services: "TransportServices") -> None:
    """Each gateway adapter gets its own transport, built beside the plugin, including in a separate host."""
    build = _with_settings(platform.create, 1)

    def create(settings: object) -> PlatformAdapter:
        built: Callable[[], PlatformAdapter | None] = lambda: None
        transport = build(transport_services(lambda: (mine := built()) is not None and transport_held(mine)),
                          _as_settings(settings))
        try:
            built = weakref.ref(transport)  # not in a cycle with its own services: it goes when Hermes drops it
        except TypeError:  # a class with ``__slots__``
            built = lambda: transport
        return transport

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
        trusted_inbound=platform.trusted_inbound,
        send_policy=platform.send_policy,
        traits=platform.traits,
        required_env=platform.required_env,
        install_hint=platform.install_hint,
        dashboard=platform.dashboard,
        env_value_rules=dict(platform.env_value_rules),
        env_enable_credentials=platform.env_enable_credentials,
        shared_env_prefixes=platform.shared_env_prefixes,
        policy_matching={"case_insensitive": platform.access_policy_case_insensitive,
                         "wildcard": platform.access_policy_wildcard},
    )


def bind_endpoints(
    ctx: "Registrar", declaration: "Plugin", services: "Services"
) -> None:
    """Hermes checks each tap or request before the callback runs beside the plugin."""
    for endpoint in declaration.endpoints:
        if isinstance(endpoint, Button):
            bind_button(ctx, endpoint, services)
        elif isinstance(endpoint, IngressConsumer):
            bind_ingress_consumer(ctx, endpoint, services)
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


def bind_ingress_consumer(ctx: "Registrar", consumer: IngressConsumer, services: "Services") -> None:
    def take(notification: object) -> None | Awaitable[None]:
        # One that crossed the plugin host arrives as a field mapping.
        return consumer.callback(services, _rebuilt(IngressNotification, notification))

    ctx.register_sdk_ingress_consumer(consumer.source, take)


def bind_route(ctx: "Registrar", route: HttpRoute, services: "Services") -> None:
    def handle(request: RouteRequest) -> RouteResponse | Awaitable[RouteResponse]:
        return route.callback(services, _as_route_request(request))

    ctx.register_sdk_http_route(route.method, route.path, handle)
