"""A Bot API stand-in whose basic group becomes a supergroup, with a separate message numbering.

``upgrade()`` makes every call naming the old id fail with Telegram's own ``migrate_to_chat_id`` body.
The new chat already holds another member's post under each number the old chat used, so a call that
carries an old message id to the new chat visibly hits the wrong message.
"""

from __future__ import annotations

import itertools
from typing import Any

from tests.fakes.platforms._standin import Visible
from tests.fakes.platforms.telegram_standin import TelegramStandin
from tests.waiting import async_wait_until

OLD, NEW, STRANGER = -4012345678, -1002012345678, -1002099999999
GROUP = {"id": OLD, "type": "group", "title": "Team"}
SUPERGROUP = {"id": NEW, "type": "supergroup", "title": "Team"}
MOVED = {"ok": False, "error_code": 400, "parameters": {"migrate_to_chat_id": NEW},
         "description": "Bad Request: group chat was upgraded to a supergroup chat"}
METHODS = ("sendMessage", "sendRichMessage", "sendPhoto", "sendDocument", "sendChatAction", "editMessageText",
           "editMessageReplyMarkup", "setMessageReaction", "deleteMessage", "copyMessage", "forwardMessage",
           "pinChatMessage")


class MovingGroupStandin(TelegramStandin):
    """``upgrade_after``: the group moves right after the bot's n-th message in it."""

    def __init__(self, upgrade_after: int = 0) -> None:
        super().__init__()
        self._numbers = {str(OLD): itertools.count(1), str(NEW): itertools.count(1)}
        self.upgrade_after, self.posts, self.hold_files = upgrade_after, {}, False
        self.chats[str(OLD)] = GROUP

    def _bot_message(self, params: dict[str, Any], **fields: Any) -> dict[str, Any]:
        shared, chat = self._message_ids, str(params["chat_id"])
        self._message_ids = self._numbers.get(chat, shared)
        try:
            sent = super()._bot_message(params, **fields)
        finally:
            self._message_ids = shared
        if chat == str(OLD) and sent["message_id"] == self.upgrade_after:
            self.upgrade()
        return sent

    async def _file(self, request):
        await async_wait_until(lambda: not self.hold_files, timeout=60, what="the file to be released")
        return await super()._file(request)

    _m_copyMessage = _m_forwardMessage = _m_pinChatMessage = TelegramStandin._ok_true

    def upgrade(self) -> None:
        self.chats[str(NEW)] = SUPERGROUP
        taken = [mid for chat, mid in self._visible if chat == str(OLD)]
        for mid in taken:
            self._visible[(str(NEW), mid)] = self.posts[mid] = Visible(mid, f"member post {next(self._numbers[str(NEW)])}")
        for method in METHODS:
            self.fail(method, MOVED, status=400, times=10_000, match=lambda p: str(p.get("chat_id")) == str(OLD))

    def touched_posts(self) -> list[str]:
        """What happened to other members' posts, and any call that named one of them."""
        named = [f"{c.method} {c.params.get('message_id') or c.params.get('reply_parameters')}" for c in self.calls
                 if str(c.params.get("chat_id")) == str(NEW) and not c.faulted
                 and str(c.params.get("message_id") or (c.params.get("reply_parameters") or {}).get("message_id")) in self.posts]
        return named + [f"{mid} changed" for mid, post in self.posts.items() if post.deleted or post.edits]
