"""Bind SDK text transports by callback reference, never by native client or config."""

import weakref
from collections.abc import Awaitable, Callable
from typing import TYPE_CHECKING, Any

from hermes_sdk.tools import availability_check
from hermes_sdk.platform import (
    ChatInfo,
    DirectMessage,
    GraphNotification,
    Outbound,
    Platform,
    PlatformHandler,
    SendResult,
)

if TYPE_CHECKING:
    from gateway.config import PlatformConfig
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


def _detach_discord_listener(native: Any, listener: Callable[[Any], Awaitable[None]]) -> None:
    remover = getattr(native, "remove_listener", None)
    if callable(remover):
        try:
            remover(listener, "on_message")
            return
        except (KeyError, ValueError, TypeError):
            pass
    table = getattr(native, "extra_events", None)
    if isinstance(table, dict) and isinstance(handlers := table.get("on_message"), list):
        handlers[:] = [entry for entry in handlers if entry is not listener]
        if not handlers:
            table.pop("on_message", None)


class DirectMessageFactory:
    """One native listener per declaration. Rewiring keys callable instances by identity."""

    def __init__(self, callback: Callable[[Payload], Awaitable[None]]) -> None:
        self.callback: Callable[[Payload], Awaitable[None]] | None = callback
        self._listeners: list[tuple[Callable[[], Any], Callable[[Any], Awaitable[None]]]] = []

    def close(self) -> None:
        self.callback = None
        listeners, self._listeners = self._listeners, []
        for native_ref, listener in listeners:
            native = native_ref()
            if native is not None:
                _detach_discord_listener(native, listener)

    def __call__(self, native: Any, adapter: "BasePlatformAdapter") -> None:
        if self.callback is None:
            return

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
        try:
            native_ref: Callable[[], Any] = weakref.ref(native)
        except TypeError:
            def native_ref(obj: Any = native) -> Any:
                return obj
        self._listeners = [(ref, fn) for ref, fn in self._listeners if ref() is not None]
        self._listeners.append((native_ref, received))


def bind_platform(ctx: "Registrar", platform: Platform, services: "Services") -> None:
    """Run these callbacks beside the plugin, including in a separate host."""

    async def send(payload: Payload) -> Payload:
        result = await platform.send(Outbound.model_validate(payload))
        return SendResult.model_validate(result).model_dump()

    async def chat_info(chat_id: str) -> Payload:
        info = await platform.get_chat_info(chat_id)
        return ChatInfo.model_validate(info).model_dump()

    async def connect(reconnect: bool) -> bool:
        return await platform.connect(reconnect) is True

    async def disconnect() -> None:
        await platform.disconnect()

    available = availability_check(platform.available)
    ctx.register_sdk_platform(
        platform.name,
        platform.label,
        available=lambda: available(services) is True,
        connect=connect,
        disconnect=disconnect,
        send=send,
        chat_info=chat_info,
    )


def adapter_factory(
    name: str,
    connect: Callable[[bool], Awaitable[bool]],
    disconnect: Callable[[], Awaitable[None]],
    send: Callable[[Payload], Awaitable[Payload]],
    chat_info: Callable[[str], Awaitable[Payload]],
) -> Callable[["PlatformConfig"], "BasePlatformAdapter"]:
    """Only the gateway process needs the native adapter and its dependencies."""
    from gateway.config import Platform as GatewayPlatform, PlatformConfig
    from gateway.platforms.base import BasePlatformAdapter, SendResult as GatewayResult

    class Adapter(BasePlatformAdapter):
        def __init__(self, config: PlatformConfig) -> None:
            super().__init__(config, GatewayPlatform(name))

        async def connect(self, *, is_reconnect: bool = False) -> bool:
            if not await connect(is_reconnect is True):
                return False
            self._mark_connected()
            return True

        async def disconnect(self) -> None:
            try:
                await disconnect()
            finally:
                self._mark_disconnected()

        async def send(
            self,
            chat_id: str,
            content: str,
            reply_to: str | None = None,
            metadata: dict[str, object] | None = None,
        ) -> GatewayResult:
            thread_id = metadata.get("thread_id") if metadata else None
            if thread_id is not None and not isinstance(thread_id, str):
                raise TypeError("Expected a thread ID string")
            message = Outbound(
                chat_id=chat_id, content=content, reply_to=reply_to, thread_id=thread_id
            )
            result = SendResult.model_validate(await send(message.model_dump()))
            return GatewayResult(
                success=result.error is None,
                message_id=result.message_id,
                error=result.error,
            )

        async def get_chat_info(self, chat_id: str) -> dict[str, str]:
            if not isinstance(chat_id, str):
                raise TypeError("Expected a chat ID string")
            return ChatInfo.model_validate(await chat_info(chat_id)).model_dump()

    return Adapter
