"""Bind a plugin transport to the gateway's routing, delivery and prompt policies."""

from collections.abc import Mapping

from approval.clarify_gateway import get_pending
from gateway.config import Platform, PlatformConfig
from gateway.platform_adapter import (
    ApprovalCard, ClarifyCard, Dispatch, Inbound, Media, Outbound, PlatformAdapter, ReportFailure,
)
from gateway.platforms.base import BasePlatformAdapter, ExecApprovalPrompt, SendResult
from gateway.platforms.event import MessageEvent, MessageType


class PluginAdapter(BasePlatformAdapter):
    def __init__(self, config: PlatformConfig, platform: Platform, transport: PlatformAdapter) -> None:
        super().__init__(config, platform)
        self.transport = transport
        self._connection: object | None = None
        self._callbacks: tuple[Dispatch, ReportFailure] | None = None

    async def connect(self, *, is_reconnect: bool = False) -> bool:
        connection = self._connection = object()

        async def dispatch(message: Inbound) -> None:
            if self._connection is not connection:
                raise RuntimeError("This platform connection has closed")
            await self.receive(message)

        async def report_failure(reason: str, *, retryable: bool) -> None:
            if self._connection is not connection:
                return
            self._connection = None
            self._set_fatal_error("listener_failed", reason, retryable=retryable)
            await self._notify_fatal_error()

        # A hosted transport reaches these through weak references; they live until the next connect.
        self._callbacks = (dispatch, report_failure)
        connected = False
        try:
            connected = await self.transport.connect(dispatch, report_failure=report_failure, is_reconnect=is_reconnect)
            if not connected or self._connection is not connection:
                return False
            self._mark_connected()
            return True
        finally:
            if not connected and self._connection is connection:
                self._connection = None
                self._mark_disconnected()

    async def disconnect(self) -> None:
        self._connection = None
        try:
            await self.transport.disconnect()
        finally:
            self._mark_disconnected()

    async def receive(self, message: Inbound) -> None:
        source = self.build_source(
            chat_id=message.chat_id, chat_name=message.chat_name, chat_type=message.chat_type,
            user_id=message.user_id, user_name=message.user_name, is_bot=message.is_bot,
            thread_id=message.thread_id, message_id=message.message_id,
        )
        await self.handle_message(MessageEvent(
            text=message.text, source=source, message_type=MessageType(message.kind),
            message_id=message.message_id, reply_to_message_id=message.reply_to,
            user_id=message.user_id, user_name=message.user_name,
            media_urls=[item.path for item in message.media], media_types=[item.mime_type for item in message.media],
            media_text_inlined=[item.text_inlined for item in message.media],
        ))

    async def get_chat_info(self, chat_id: str) -> dict[str, str]:
        info = await self.transport.get_chat_info(chat_id)
        return {"name": info.name, "type": info.kind}

    async def _deliver(self, chat_id: str, text: str | None, reply_to: str | None,
                       metadata: Mapping[str, object] | None,
                       payload: Media | ApprovalCard | ClarifyCard | None = None) -> SendResult:
        thread = metadata.get("thread_id") if metadata else None
        receipt = await self.transport.send(Outbound(
            chat_id, text or "", reply_to, str(thread) if thread is not None else None, payload,
        ))
        return SendResult(success=receipt.success, message_id=receipt.message_id, error=receipt.error,
                          retryable=receipt.retry_after is not None, retry_after=receipt.retry_after)

    async def send(self, chat_id: str, content: str, reply_to: str | None = None,
                   metadata: Mapping[str, object] | None = None) -> SendResult:
        return await self._deliver(chat_id, content, reply_to, metadata)

    async def send_image(self, chat_id: str, image_url: str, caption: str | None = None,
                         reply_to: str | None = None, metadata: Mapping[str, object] | None = None) -> SendResult:
        return await self._deliver(chat_id, caption, reply_to, metadata, Media("image_url", image_url))

    async def send_animation(self, chat_id: str, animation_url: str, caption: str | None = None,
                             reply_to: str | None = None, metadata: Mapping[str, object] | None = None) -> SendResult:
        return await self._deliver(chat_id, caption, reply_to, metadata, Media("animation_url", animation_url))

    async def send_document(self, chat_id: str, file_path: str, caption: str | None = None,
                            file_name: str | None = None, reply_to: str | None = None,
                            metadata: Mapping[str, object] | None = None, **kwargs: object) -> SendResult:
        return await self._deliver(chat_id, caption, reply_to, metadata, Media("document", file_path, file_name))

    async def send_image_file(self, chat_id: str, image_path: str, caption: str | None = None,
                              reply_to: str | None = None, metadata: Mapping[str, object] | None = None,
                              **kwargs: object) -> SendResult:
        return await self._deliver(chat_id, caption, reply_to, metadata, Media("image", image_path))

    async def send_video(self, chat_id: str, video_path: str, caption: str | None = None,
                         reply_to: str | None = None, metadata: Mapping[str, object] | None = None,
                         **kwargs: object) -> SendResult:
        return await self._deliver(chat_id, caption, reply_to, metadata, Media("video", video_path))

    async def send_voice(self, chat_id: str, audio_path: str, caption: str | None = None,
                         reply_to: str | None = None, metadata: Mapping[str, object] | None = None,
                         **kwargs: object) -> SendResult:
        return await self._deliver(chat_id, caption, reply_to, metadata, Media("voice", audio_path))


class CardAdapter(PluginAdapter):
    async def _send_exec_approval_prompt(self, prompt: ExecApprovalPrompt) -> SendResult:
        card = ApprovalCard(prompt.session_key, prompt.request_id, tuple(prompt.actions))
        return await self._deliver(prompt.chat_id, prompt.text, None, prompt.metadata, card)

    async def send_clarify(self, chat_id: str, question: str, choices: list[str] | None, clarify_id: str,
                           session_key: str, metadata: dict[str, object] | None = None) -> SendResult:
        if not choices:
            return await super().send_clarify(chat_id, question, choices, clarify_id, session_key, metadata)
        pending = get_pending(clarify_id)
        if pending is None or pending.session_key != session_key:
            return SendResult(success=False, error="Clarification is no longer pending")
        card = ClarifyCard(session_key, clarify_id, tuple(choices), pending.multi_select)
        return await self._deliver(chat_id, question, None, metadata, card)
