"""Telegram's native Stop button on a streamed draft (Bot API 10.3; opt-in ``extra.rich_draft_stop``).

A draft sent with ``can_stop`` shows the button; a tap comes back as a ``stopped_message_generation``
update carrying only chat, topic and ``draft_id`` (https://core.telegram.org/bots/api#messagegenerationstopped).
The tap runs as a typed ``/stop`` in the chat and topic that draft was streamed to, and only while the
stream that drew it is live: a late tap must not end the turn that follows.
"""

import logging
from typing import Any, Optional

from gateway.platforms.event import MessageEvent, MessageType

logger = logging.getLogger("plugins.platforms.telegram.adapter")

_UPDATE_TYPE = "stopped_message_generation"


class DraftStopMixin:
    """The Stop button half of ``TelegramAdapter``."""

    # Provided by the adapter.
    name: Any
    build_source: Any
    handle_message: Any
    _accept_update: Any
    _coerce_bool_extra: Any
    _metadata_thread_id: Any

    _rich_draft_stop = False

    def _init_draft_stop(self) -> None:
        self._rich_draft_stop = self._coerce_bool_extra("rich_draft_stop", False)
        self._stoppable_drafts: dict[int, tuple[str, Optional[str]]] = {}  # draft_id -> (chat_id, thread_id)

    def _requested_updates(self, known: list[str]) -> list[str]:
        """``allowed_updates``: Telegram never creates an update type the bot did not name, and the
        library's ``Update.ALL_TYPES`` (22.8) predates this one."""
        return [*known, _UPDATE_TYPE] if self._rich_draft_stop else known

    def _draft_stop_fields(self, chat_id: str, draft_id: int, metadata: Optional[dict[str, Any]]) -> dict[str, bool]:
        """The extra draft parameters, ``{}`` when off. Remembers where the draft is being streamed."""
        if not self._rich_draft_stop:
            return {}
        self._stoppable_drafts[int(draft_id)] = (str(chat_id), self._metadata_thread_id(metadata))
        return {"can_stop": True, "keep_on_stop": True}

    def end_drafts(self, draft_ids: list[int]) -> None:
        if self._rich_draft_stop:
            for draft_id in draft_ids:
                self._stoppable_drafts.pop(draft_id, None)

    def _draft_stop_rejected(self) -> None:
        logger.warning("[%s] The Bot API server refuses can_stop on drafts; rich_draft_stop is off until restart",
                       self.name)
        self._rich_draft_stop = False

    async def _handle_draft_stop(self, update: Any) -> bool:
        """True when ``update`` was a Stop tap (handled or ignored)."""
        stopped = update.to_dict().get(_UPDATE_TYPE) if self._rich_draft_stop else None
        if stopped is None:
            return False
        self._accept_update()
        draft_id = int(stopped["draft_id"])  # a JSON string from servers built before 2026-11-21
        target = self._stoppable_drafts.get(draft_id)
        if target is None or target[0] != str(stopped["chat"]["id"]):
            logger.info("[%s] Ignoring a Stop tap on draft %s: its reply is no longer streaming", self.name, draft_id)
            return True
        del self._stoppable_drafts[draft_id]  # a double tap is one /stop
        chat_id, thread_id = target
        # Drafts exist only in private chats, where the chat id is the user's id.
        source = self.build_source(chat_id=chat_id, chat_type="dm", user_id=chat_id, thread_id=thread_id)
        await self.handle_message(MessageEvent(text="/stop", message_type=MessageType.COMMAND, source=source))
        return True
