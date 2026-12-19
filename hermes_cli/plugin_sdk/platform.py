"""Bind SDK transports by callback reference, never by native client or config."""

import weakref
from collections.abc import Awaitable, Callable
from typing import TYPE_CHECKING, Any

from hermes_sdk.tools import availability_check
from hermes_sdk.platform import (
    DirectMessage,
    GraphNotification,
    Platform,
    PlatformAdapter,
    PlatformHandler,
)

if TYPE_CHECKING:
    from gateway.platforms.base import BasePlatformAdapter
    from hermes_cli.plugin_sdk.activation import Registrar
    from hermes_sdk import Plugin, Services


Payload = dict[str, str | None]


def bind_platforms(
    ctx: "Registrar", declaration: "Plugin", services: "Services"
) -> None:
    for platform in declaration.platforms:
        bind_platform(ctx, platform, services)
    for handler in declaration.platform_handlers:
        ctx.register_sdk_platform_handler(handler.action, _message_callback(handler))


def _message_callback(handler: PlatformHandler) -> Callable[[Payload], Awaitable[None]]:
    async def observe(payload: Payload) -> None:
        event = (
            GraphNotification if handler.action == "msgraph_webhook" else DirectMessage
        )
        await handler.callback(event.model_validate(payload))

    return observe


class GraphFactory:
    """Install one scheduler after the adapter's own resource and client-state checks."""

    def __init__(self, callback: Callable[[Payload], Awaitable[None]]) -> None:
        self.callback: Callable[[Payload], Awaitable[None]] | None = callback
        self.adapters: weakref.WeakSet[Any] = weakref.WeakSet()

    def close(self) -> None:
        self.callback = None
        for adapter in self.adapters:
            adapter.clear_notification_scheduler(self.schedule)

    def __call__(self, native: Any, adapter: Any) -> None:
        self.adapters.add(adapter)
        adapter.set_notification_scheduler(self.schedule)

    async def schedule(self, notification: dict[str, Any], event: object) -> None:
        callback = self.callback
        if callback is None:
            return
        data = notification.get("resourceData")
        fields = data if isinstance(data, dict) else {}
        change = GraphNotification(
            resource=notification.get("resource") or "",
            notification_id=notification.get("id"),
            subscription_id=notification.get("subscriptionId"),
            change_type=notification.get("changeType"),
            tenant_id=fields.get("tenantId") or notification.get("tenantId"),
            meeting_id=fields.get("meetingId") or notification.get("meetingId"),
            organizer_user_id=fields.get("organizerUserId")
            or notification.get("organizerUserId"),
            call_record_id=fields.get("callRecordId")
            or notification.get("callRecordId"),
            resource_id=fields.get("id"),
            odata_id=fields.get("@odata.id") or fields.get("odata.id"),
            odata_type=fields.get("@odata.type") or fields.get("odata.type"),
            join_web_url=fields.get("joinWebUrl"),
            transcript_content_url=fields.get("transcriptContentUrl"),
        )
        await callback(change.model_dump())


class DirectMessageFactory:
    """One native listener per declaration. Rewiring keys callable instances by identity."""

    def __init__(self, callback: Callable[[Payload], Awaitable[None]]) -> None:
        self.callback: Callable[[Payload], Awaitable[None]] | None = callback

    def close(self) -> None:
        # The native listener can outlive its registration until the next gateway rewire.
        self.callback = None

    def __call__(self, native: Any, adapter: "BasePlatformAdapter") -> None:
        async def received(message: Any) -> None:
            callback = self.callback
            if (
                callback is None
                or message.channel.type.name != "private"
                or message.author.bot is not False
            ):
                return
            sender, chat = str(message.author.id), str(message.channel.id)
            if adapter._is_sender_authorized(sender, "dm", chat) is not True:
                return
            event = DirectMessage(
                chat_id=chat,
                sender_id=sender,
                message_id=str(message.id),
                content=message.content,
            )
            await callback(event.model_dump())

        native.add_listener(received, "on_message")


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
    )
