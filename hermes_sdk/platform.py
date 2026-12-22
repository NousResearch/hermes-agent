"""Gateway transports, buttons and API routes. Plugin clients stay beside the callbacks."""

import re
from collections.abc import Awaitable, Callable
from dataclasses import dataclass as record
from typing import TYPE_CHECKING, Literal

from pydantic import ConfigDict
from pydantic.dataclasses import dataclass, rebuild_dataclass

from .services import Services

if TYPE_CHECKING:
    from gateway.platform_adapter import (
        ApprovalCard,
        Attachment,
        ButtonPress,
        ChatInfo,
        ClarifyCard,
        Dispatch,
        Inbound,
        Media,
        Outbound,
        PlatformAdapter,
        Receipt,
        ReportFailure,
        RouteRequest,
        RouteResponse,
        VoiceTransport,
    )
    from gateway.platforms.plugin import CardAdapter, PluginAdapter

_GATEWAY_ADAPTER_EXPORTS = frozenset({
    "ApprovalCard",
    "Attachment",
    "ButtonPress",
    "ChatInfo",
    "ClarifyCard",
    "Dispatch",
    "Inbound",
    "Media",
    "Outbound",
    "PlatformAdapter",
    "Receipt",
    "ReportFailure",
    "RouteRequest",
    "RouteResponse",
    "VoiceTransport",
})
_PLUGIN_ADAPTER_EXPORTS = frozenset({"PluginAdapter", "CardAdapter"})


def __getattr__(name: str) -> object:
    if name in _GATEWAY_ADAPTER_EXPORTS:
        from gateway import platform_adapter

        value = getattr(platform_adapter, name)
        globals()[name] = value
        return value
    if name in _PLUGIN_ADAPTER_EXPORTS:
        from gateway.platforms import plugin

        value = getattr(plugin, name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted({*globals(), *__all__})


__all__ = [
    "ApprovalCard",
    "Attachment",
    "ButtonHandler",
    "ButtonPress",
    "CardAdapter",
    "ChatInfo",
    "ClarifyCard",
    "Dispatch",
    "HttpMethod",
    "Inbound",
    "Media",
    "Outbound",
    "Platform",
    "PlatformAdapter",
    "PluginAdapter",
    "Receipt",
    "ReportFailure",
    "RouteHandler",
    "RouteRequest",
    "RouteResponse",
    "VoiceTransport",
    "button_data",
]


@dataclass(
    frozen=True,
    slots=True,
    kw_only=True,
    config=ConfigDict(strict=True, extra="forbid"),
)
class Platform:
    """Declare a gateway transport for one profile.

    `available` checks dependencies with zero arguments or the plugin's services.
    `create` builds a new `PlatformAdapter` for each gateway adapter. Hermes passes it
    `dispatch` and `report_failure` on every connect; both stop working once that
    connection ends. Set `cards` when `send` renders approval and clarification buttons.

    `access_policy` drops inbound messages that the platform's `dm_policy`, `group_policy`,
    `allow_from` and `group_allow_from` settings refuse, before the gateway's own
    allowlists run. A missing policy means `pairing`. An `open` policy needs
    `GATEWAY_ALLOW_ALL_USERS` or `<NAME>_ALLOW_ALL_USERS`, or the gateway refuses to start.
    `streaming_voice` plays spoken replies while they are generated; `create` must then
    return a `VoiceTransport`.
    """

    name: str
    label: str
    available: Callable[[], bool] | Callable[[Services], bool]
    create: Callable[[Services], "PlatformAdapter"]
    cards: bool = False
    access_policy: bool = False
    streaming_voice: bool = False

    def __post_init__(self) -> None:
        if (
            not self.name
            or self.name != self.name.strip().lower()
            or not self.label.strip()
        ):
            raise ValueError("Expected a lowercase platform name and a display label")

    def _owns(self, callback: Callable[..., object]) -> bool:
        return callback is self.available or callback is self.create


rebuild_dataclass(Platform, _types_namespace={"PlatformAdapter": object})

ButtonHandler = Callable[[Services, "ButtonPress"], str | None | Awaitable[str | None]]
"""Handles an authorized button tap. Returned text answers the tap."""
RouteHandler = Callable[[Services, "RouteRequest"], "RouteResponse | Awaitable[RouteResponse]"]
"""Handles an authorized API route request, synchronously or not."""
HttpMethod = Literal["GET", "POST", "PUT", "PATCH", "DELETE"]
"""HTTP methods a plugin route can serve."""

_PREFIX = re.compile(r"[a-z][a-z0-9-]{3,15}")
_PATH = re.compile(r"(?:/[A-Za-z0-9._~-]+|/\{[a-z_][a-z0-9_]*\})+")
_TELEGRAM_DATA_BYTES = 64


def _checked_prefix(prefix: str) -> str:
    if not _PREFIX.fullmatch(prefix):
        raise ValueError(
            "A button prefix is 4-16 lowercase letters, digits or hyphens, starting with a letter"
        )
    return prefix


def button_data(prefix: str, payload: str) -> str:
    """The callback data of a Telegram inline button that `plugin.button(prefix)` receives.

    Raises `ValueError` when the data exceeds Telegram's 64-byte limit.
    """
    data = f"{_checked_prefix(prefix)}:{payload}"
    if len(data.encode()) > _TELEGRAM_DATA_BYTES:
        raise ValueError(f"Button data exceeds {_TELEGRAM_DATA_BYTES} bytes")
    return data


@record(frozen=True, slots=True)
class Button:
    prefix: str
    callback: ButtonHandler

    def __post_init__(self) -> None:
        _checked_prefix(self.prefix)


@record(frozen=True, slots=True)
class HttpRoute:
    method: HttpMethod
    path: str
    callback: RouteHandler

    def __post_init__(self) -> None:
        if self.method not in ("GET", "POST", "PUT", "PATCH", "DELETE"):
            raise ValueError(f"Unsupported HTTP method: {self.method}")
        if not _PATH.fullmatch(self.path) or {".", ".."} & set(self.path.split("/")):
            raise ValueError(
                "A route path starts with / and uses plain segments or {name} parameters"
            )
