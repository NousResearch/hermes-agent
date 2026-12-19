"""Gateway transports. Plugin clients stay beside the callbacks."""

from collections.abc import Callable
from typing import TYPE_CHECKING

from gateway.platform_adapter import (
    ApprovalCard,
    Attachment,
    ChatInfo,
    ClarifyCard,
    Dispatch,
    Inbound,
    Media,
    Outbound,
    PlatformAdapter,
    Receipt,
    ReportFailure,
)
from pydantic import ConfigDict
from pydantic.dataclasses import dataclass

from .services import Services

if TYPE_CHECKING:
    from gateway.platforms.plugin import CardAdapter, PluginAdapter


def __getattr__(name: str) -> object:
    if name not in ("PluginAdapter", "CardAdapter"):
        raise AttributeError(name)
    from gateway.platforms import plugin

    return getattr(plugin, name)


__all__ = [
    "ApprovalCard",
    "Attachment",
    "CardAdapter",
    "ChatInfo",
    "ClarifyCard",
    "Dispatch",
    "Inbound",
    "Media",
    "Outbound",
    "Platform",
    "PlatformAdapter",
    "PluginAdapter",
    "Receipt",
    "ReportFailure",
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
    """

    name: str
    label: str
    available: Callable[[], bool] | Callable[[Services], bool]
    create: Callable[[Services], PlatformAdapter]
    cards: bool = False

    def __post_init__(self) -> None:
        if (
            not self.name
            or self.name != self.name.strip().lower()
            or not self.label.strip()
        ):
            raise ValueError("Expected a lowercase platform name and a display label")

    def _owns(self, callback: Callable[..., object]) -> bool:
        return callback is self.available or callback is self.create
