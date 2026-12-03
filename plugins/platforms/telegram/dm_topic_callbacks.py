"""Button taps that arrive without their message (private-chat Topics), kept out of the adapter facade.

In a private chat with Topics enabled Telegram can deliver a ``CallbackQuery`` with ``message`` unset
(and no ``inline_message_id``), so every handler that reads the card's chat, binds the tap to the sent
message, or edits the card fails: clarify rejects the tap, pickers never answer, resolved prompts keep
their buttons (#162919, #163068). Every control prompt sent into a private chat is indexed by
``(chat id, callback_data)``; a message-less tap is handed that indexed message back, so the existing
authorization, prompt binding and edit paths run unchanged.

Why the lookup is safe: only private chats are indexed (a positive chat id, which IS the user's id),
and the lookup key is the TAPPER's id. A tap from another user, or from a group or supergroup (negative
ids are never indexed), finds nothing and stays message-less, which the adapter refuses for every
state-bound prompt. A restored tap is bound to exactly the message that carried that callback_data.
"""

from __future__ import annotations

from collections import OrderedDict
from typing import Any, Optional

_INDEX_CAP = 512  # buttons, across live cards; oldest evicted first


def _private_chat_key(chat_id: Any) -> Optional[str]:
    try:
        value = int(str(chat_id).strip())
    except (TypeError, ValueError):
        return None
    return str(value) if value > 0 else None


class DmPromptIndex:
    """``(private chat id, callback_data) → sent Message`` for the buttons of live prompt cards."""

    def __init__(self) -> None:
        self._messages: OrderedDict[tuple[str, str], Any] = OrderedDict()

    def remember(self, keyboard: Any, msg: Any) -> None:
        """Index *keyboard*'s buttons as living on the sent *msg* (keyed by the chat Telegram reports it
        landed in, not the caller's target string); replaces whatever that message carried before."""
        chat = _private_chat_key(getattr(msg, "chat_id", None))
        if chat is None:
            return
        self.forget(chat, msg)
        for row in getattr(keyboard, "inline_keyboard", None) or ():
            for button in row:
                if data := getattr(button, "callback_data", None):
                    self._messages[(chat, str(data))] = msg
        while len(self._messages) > _INDEX_CAP:
            self._messages.popitem(last=False)

    def forget(self, chat_id: Any, msg: Any) -> None:
        """Drop every button indexed on *msg* (its keyboard was replaced or removed)."""
        message_id = getattr(msg, "message_id", None)
        for key in [k for k, m in self._messages.items() if k[0] == str(chat_id) and m.message_id == message_id]:
            del self._messages[key]

    def restore(self, query: Any, bot: Any) -> Any:
        """Message-less *query* with its message restored when the tapper's own DM card carries this
        callback_data; otherwise *query* unchanged (inline-mode taps have no card of ours)."""
        if query.inline_message_id is not None or bot is None:
            return query
        caller = _private_chat_key(getattr(query.from_user, "id", None))
        msg = self._messages.get((caller, query.data or "")) if caller else None
        return query if msg is None else RestoredCallbackQuery(query, msg, self, bot)


class RestoredCallbackQuery:
    """A message-less tap with its card restored. Edits address the card by chat and message id (the
    tap itself cannot edit) and re-index the card's new keyboard, so multi-step pickers keep working."""

    def __init__(self, query: Any, message: Any, index: DmPromptIndex, bot: Any) -> None:
        self._query, self.message, self._index, self._bot = query, message, index, bot

    def __getattr__(self, name: str) -> Any:
        return getattr(self._query, name)

    async def edit_message_text(self, text: str, **kwargs: Any) -> Any:
        edited = await self._bot.edit_message_text(
            chat_id=self.message.chat_id, message_id=self.message.message_id, text=text, **kwargs)
        return self._reindex(edited, kwargs.get("reply_markup"))

    async def edit_message_reply_markup(self, reply_markup: Any = None, **kwargs: Any) -> Any:
        edited = await self._bot.edit_message_reply_markup(
            chat_id=self.message.chat_id, message_id=self.message.message_id, reply_markup=reply_markup, **kwargs)
        return self._reindex(edited, reply_markup)

    def _reindex(self, edited: Any, reply_markup: Any) -> Any:
        # An edit without a reply_markup drops the card's keyboard (Bot API), so its buttons go too.
        if getattr(edited, "message_id", None) is not None:
            self.message = edited
        if reply_markup is None:
            self._index.forget(self.message.chat_id, self.message)
        else:
            self._index.remember(reply_markup, self.message)
        return edited
