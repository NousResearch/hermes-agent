"""Gateway transports and platform listeners. Plugin clients stay beside the callbacks."""

from collections.abc import Awaitable, Callable
from typing import TYPE_CHECKING, Literal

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
from pydantic import BaseModel, ConfigDict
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
    "DirectMessage",
    "Dispatch",
    "GraphNotification",
    "Inbound",
    "Media",
    "Outbound",
    "Platform",
    "PlatformAdapter",
    "PlatformHandler",
    "PluginAdapter",
    "Receipt",
    "ReportFailure",
]


class _Payload(BaseModel):
    model_config = ConfigDict(
        frozen=True,
        strict=True,
        extra="forbid",
        revalidate_instances="always",
        hide_input_in_errors=True,
    )


class DirectMessage(_Payload):
    """Authorized human Discord DM text, without client, attachments or raw event."""

    chat_id: str
    sender_id: str
    message_id: str
    content: str


class GraphNotification(_Payload):
    """Verified Graph change, without client state, routing config or the raw webhook body."""

    resource: str
    notification_id: str | None = None
    subscription_id: str | None = None
    change_type: str | None = None
    tenant_id: str | None = None
    meeting_id: str | None = None
    organizer_user_id: str | None = None
    call_record_id: str | None = None
    resource_id: str | None = None
    odata_id: str | None = None
    odata_type: str | None = None
    join_web_url: str | None = None
    transcript_content_url: str | None = None


DirectHandler = Callable[[DirectMessage], Awaitable[None]]
GraphHandler = Callable[[GraphNotification], Awaitable[None]]


@dataclass(frozen=True, slots=True)
class PlatformHandler:
    """One typed listener bound by the gateway when the adapter connects."""

    action: Literal["discord.dm", "msgraph_webhook"]
    callback: Callable[..., Awaitable[None]]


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
