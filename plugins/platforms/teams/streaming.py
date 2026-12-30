"""Live reply streaming for the Teams adapter, on the SDK's native message streams.

Teams streams answer one inbound message, so the streams come from that message's SDK context. The SDK
closes a context's own stream when the message handler returns, long before a turn ends; streams made with
``create()`` belong to the caller and stay open (Teams itself ends them after ten minutes). What a stream
cannot carry goes out through the same context, whose ``send()`` lands where its ``match_level`` stream does.
"""

from __future__ import annotations

import asyncio
import logging
from collections import OrderedDict
from typing import Any, Callable, Optional

from gateway.platforms.base import BasePlatformAdapter
from gateway.platforms.helpers import fence_opener_after, fence_run

logger = logging.getLogger(__name__)

_CONTEXTS_KEPT = 256
IN_PLACE = "teams_context"  # send() metadata: the SDK context to send through
_UPDATE_INTERVAL = 1.1  # Teams takes one update per second and stream; the SDK alone sends two and backs off
_FENCE_RESERVE = 100  # room to close a code block the bubble's limit cuts
_LINE_WINDOW = 2000  # this close to the limit the bubble only grows by whole lines


class _ReplyStream:
    """One reply's bubble: the inbound message's SDK context (None: no message to answer), the stream made
    from it, its text and message id. ``remember`` gets each sent activity."""

    def __init__(self, context: Any, remember: Callable[[Any], None]):
        self.context, self.shown, self.message_id = context, "", None
        # match_level: at the inbound message's own level, instead of a new thread under a top-level chat message.
        self.stream = context and context.stream.create(placement="match_level")
        self._remember = remember
        self._wanted, self._next_at = "", 0.0
        self._timer: Optional[asyncio.TimerHandle] = None
        if self.stream is not None:
            self.stream.on_chunk(self._on_chunk)

    async def _on_chunk(self, sent: Any) -> None:
        self.message_id = sent.id
        self._remember(sent)

    def grow(self, text: str) -> None:
        """Show ``text``, which starts with what is shown, at the next allowed update."""
        self._wanted = text
        if self.stream is not None and self._timer is None:
            self._timer = asyncio.get_running_loop().call_at(self._next_at, self._push)

    def _push(self) -> None:
        self._timer = None
        if len(self._wanted) > len(self.shown):
            self.stream.emit(self._wanted[len(self.shown):])
            self.shown = self._wanted
            self._next_at = asyncio.get_running_loop().time() + _UPDATE_INTERVAL

    async def close(self, text: str) -> Any:
        """Finalize the bubble with ``text``; the sent activity, or None when the SDK gave up waiting."""
        loop = asyncio.get_running_loop()
        if self._timer is not None:
            self._timer.cancel()
        self._wanted = text
        await asyncio.sleep(self._next_at - loop.time())
        self._push()
        await asyncio.sleep(self._next_at - loop.time())
        return await self.stream.close()

    def fitting(self, text: str, limit: int) -> str:
        """The part of ``text`` this bubble may hold, never less than it shows."""
        limit -= _FENCE_RESERVE
        if len(text) <= limit - _LINE_WINDOW:
            return text
        return text[:max(text.rfind("\n", 0, limit) + 1, len(self.shown))]


class TeamsStreamingMixin(BasePlatformAdapter):
    """Frames of the gateway's native-stream transport as Teams message streams."""

    SUPPORTS_NATIVE_STREAMING = True
    NATIVE_STREAM_PREFIX_STABLE = True  # Teams refuses an update that lacks the text already streamed
    SUPPORTS_MESSAGE_EDITING = False

    # Provided by TeamsAdapter.
    MAX_MESSAGE_LENGTH: int
    _app: Any
    _remember_sent: Any
    _send_via_conv_ref: Any

    def _init_streaming(self) -> None:
        self._contexts: OrderedDict[tuple[str, str], Any] = OrderedDict()  # (chat id, message id) → SDK context
        self._reply_streams: dict[Optional[str], _ReplyStream] = {}  # turn id → open bubble

    def _remember_context(self, chat_id: str, message_id: str, context: Any) -> None:
        self._contexts[chat_id, message_id] = context
        if len(self._contexts) > _CONTEXTS_KEPT:
            self._contexts.popitem(last=False)

    def supports_native_streaming(self, chat_type: Optional[str] = None, metadata: Any = None) -> bool:
        return self._app is not None

    async def send_stream_frame(self, text: str, *, finalize: bool = False, chat_id: str = "",
                                reply_to: Optional[str] = None, turn_id: Optional[str] = None) -> Optional[bool]:
        """An empty frame prepares a bubble (Teams shows nothing yet), a text grows it: the SDK sends it later.
        The final frame delivers ``text`` whatever became of the stream, or returns None: not all of it is
        in the chat, so earlier frames do not count as shown either."""
        if not text and not finalize:
            context = self._contexts.get((chat_id, reply_to or ""))
            self._reply_streams[turn_id] = _ReplyStream(context, self._remember_sent)
            return True
        reply = self._reply_streams.get(turn_id)
        if reply is None:
            return False
        if not finalize:
            reply.grow(reply.fitting(text, self.MAX_MESSAGE_LENGTH))
            return True
        del self._reply_streams[turn_id]
        if not text:
            return True
        # The gateway cancels a consumer that outlasts its flush window. A throttled close can take longer, and
        # cutting it off would lose the end of the reply: wait it out, so the result is the true one.
        task = asyncio.ensure_future(self._finish_reply(reply, text, chat_id, reply_to))
        try:
            return await asyncio.shield(task)
        except asyncio.CancelledError:
            return await task

    async def _finish_reply(self, reply: _ReplyStream, text: str, chat_id: str,
                            reply_to: Optional[str]) -> Optional[bool]:
        limit = self.MAX_MESSAGE_LENGTH
        head = text if len(text) <= limit else reply.fitting(text, limit)
        rest = text[len(head):]
        opener = fence_opener_after(head) if rest else None
        if opener is not None:  # the cut is inside a code block: close it here, reopen it in the next message
            line_end = "" if head.endswith("\n") else "\n"
            head, rest = f"{head}{line_end}{fence_run(opener)}", f"{opener}\n{rest}"
        if reply.shown and await self._close_bubble(reply, head, chat_id):
            if not rest:
                return True
            text = rest
        metadata = {IN_PLACE: reply.context} if reply.context else None
        return (await self._send_with_retry(chat_id, text, reply_to=reply_to, metadata=metadata)).success or None

    async def _close_bubble(self, reply: _ReplyStream, text: str, chat_id: str) -> bool:
        """Close the stream with ``text``. When Teams refuses that, complete the same message with an
        ordinary update (as the SDK does past the ten-minute limit) instead of posting the reply twice."""
        try:
            if await reply.close(text) is not None:
                return True
            logger.warning("[teams] Stream did not close in time")
        except Exception as exc:  # health: allow BLE001 -- whatever the SDK raised, the reply still goes out
            logger.warning("[teams] Stream refused: %s", exc)
        if reply.message_id is None:
            return False
        from microsoft_teams.api import MessageActivityInput
        try:
            await self._send_via_conv_ref(chat_id, MessageActivityInput(text=text).with_id(reply.message_id))
            return True
        except Exception as exc:  # health: allow BLE001 -- same: the caller then sends a new message
            logger.warning("[teams] Could not complete the streamed message in place: %s", exc)
            return False
