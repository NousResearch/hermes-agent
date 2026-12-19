"""Outbound-text delivery for a gateway platform. Plugin clients stay beside the callbacks."""

from collections.abc import Awaitable, Callable
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field
from pydantic.dataclasses import dataclass

from .services import Services

__all__ = [
    "ChatInfo",
    "DirectMessage",
    "GraphNotification",
    "Outbound",
    "Platform",
    "PlatformHandler",
    "SendResult",
]

_EXPERIMENTAL_EXPORTS: frozenset[str] = frozenset(
    {"DirectMessage", "GraphNotification", "PlatformHandler"}
)


class _Payload(BaseModel):
    model_config = ConfigDict(
        frozen=True,
        strict=True,
        extra="forbid",
        revalidate_instances="always",
        hide_input_in_errors=True,
    )


class DirectMessage(_Payload):
    """Authorized human Discord DM text, without client, attachments or raw event.

    Experimental: subject to replacement by generic ingress in a follow-up and
    not covered by the SDK no-removal ratchet.
    """

    chat_id: str
    sender_id: str
    message_id: str
    content: str


class GraphNotification(_Payload):
    """Verified Graph change, without client state, routing config or the raw webhook body.

    Experimental: subject to replacement by generic ingress in a follow-up and
    not covered by the SDK no-removal ratchet.
    """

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
    """One typed listener bound by the gateway when the adapter connects.

    Experimental: subject to replacement by generic ingress in a follow-up and
    not covered by the SDK no-removal ratchet.
    """

    action: Literal["discord.dm", "msgraph_webhook"]
    callback: Callable[..., Awaitable[None]]


class Outbound(_Payload):
    """One text message and its optional reply and thread addresses."""

    chat_id: str
    content: str
    reply_to: str | None = None
    thread_id: str | None = None


class SendResult(_Payload):
    """A successful send may lack an ID. Set error only on failure."""

    message_id: str | None = None
    error: str | None = Field(default=None, min_length=1)


class ChatInfo(_Payload):
    """Display name and conversation kind for a chat ID."""

    name: str
    type: Literal["dm", "group", "channel"]


@dataclass(
    frozen=True,
    slots=True,
    kw_only=True,
    config=ConfigDict(strict=True, extra="forbid"),
)
class Platform:
    """Declare an outbound-text-only transport for one profile. Supply functions or bound methods.

    `Platform` currently supports outbound text delivery only (no generic
    inbound message or media attachment contract). `available` checks
    dependencies with zero arguments or the plugin's services. `connect`
    receives a reconnect flag and returns whether the connection succeeded. The
    gateway calls `disconnect` when it stops the adapter. Use plugin setup for
    activation-wide resources.
    """

    name: str
    label: str
    available: Callable[[], bool] | Callable[[Services], bool]
    connect: Callable[[bool], Awaitable[bool]]
    disconnect: Callable[[], Awaitable[None]]
    send: Callable[[Outbound], Awaitable[SendResult]]
    get_chat_info: Callable[[str], Awaitable[ChatInfo]]

    def __post_init__(self) -> None:
        if (
            not self.name
            or self.name != self.name.strip().lower()
            or not self.label.strip()
        ):
            raise ValueError("Expected a lowercase platform name and a display label")

    def _owns(self, callback: Callable[..., object]) -> bool:
        methods = (
            self.available,
            self.connect,
            self.disconnect,
            self.send,
            self.get_chat_info,
        )
        return any(callback is fn for fn in methods)
