"""Button taps that arrive without their message (private-chat Topics), kept out of the adapter facade.

In a private chat with Topics enabled Telegram can deliver a ``CallbackQuery`` with ``message`` unset
(either with or without ``inline_message_id`` set), so every handler that reads the card's chat, binds
the tap to the sent message, or edits the card fails: clarify rejects the tap, pickers never answer,
resolved prompts keep their buttons (#162919, #163068, #173829). Every control prompt sent into a
private chat is indexed by ``(chat id, callback_data, message id)``; a message-less tap is handed that
indexed message back when exactly one live card carries its callback_data, so the existing
authorization, prompt binding and edit paths run unchanged. Every edit of an indexed card (native or
restored) re-indexes its keyboard.

Why the lookup is safe: only private chats are indexed (a positive chat id, which IS the user's id),
and the lookup key is the TAPPER's id. A tap from another user, or from a group or supergroup (negative
ids are never indexed), finds nothing and stays message-less, which the adapter refuses for every
state-bound prompt. Hermes never sends callback buttons in inline mode, so a callback query carrying
``inline_message_id`` and a matching DM card's ``callback_data`` can only be one of the tapper's own
DM cards. A restored tap is bound to the only live message that carries that callback_data.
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
    """``(private chat id, callback_data, message id) → sent Message`` for the buttons of live prompt cards.

    Pickers reuse callback_data across cards (``cp:0``, ``mm:0``), so one DM can hold several live cards
    with the same button, in different topics. A message-less tap names none of them, so it is restored
    only when exactly one live card carries its callback_data; otherwise it stays message-less and is
    refused like an expired prompt (never guessed: an older card's tap must not drive the newest one)."""

    def __init__(self) -> None:
        self._messages: OrderedDict[tuple[str, str, Any], Any] = OrderedDict()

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
                    self._messages[(chat, str(data), msg.message_id)] = msg
        while len(self._messages) > _INDEX_CAP:
            self._messages.popitem(last=False)

    def forget(self, chat_id: Any, msg: Any) -> None:
        """Drop every button indexed on *msg* (its keyboard was replaced or removed)."""
        chat, message_id = str(chat_id), getattr(msg, "message_id", None)
        for key in [k for k in self._messages if k[0] == chat and k[2] == message_id]:
            del self._messages[key]

    def _indexed(self, msg: Any) -> bool:
        chat = _private_chat_key(getattr(msg, "chat_id", None))
        message_id = getattr(msg, "message_id", None)
        return chat is not None and any(k[0] == chat and k[2] == message_id for k in self._messages)

    def track(self, query: Any, bot: Any) -> Any:
        """*query* wrapped so its edits keep the index in step with the card's keyboard.

        A tap carrying one of our DM cards edits it natively; a message-less tap (with or without
        ``inline_message_id``) gets its card restored when the tapper's own DM holds exactly one live
        card with this callback_data. Anything else (other chats, ambiguous or unknown cards) is
        returned unchanged."""
        if query.message is not None:
            return TrackedCallbackQuery(query, query.message, self, None) if self._indexed(query.message) else query
        if bot is None:
            return query
        # DM-Topic taps can arrive with message=None and inline_message_id set (#173829); Hermes
        # never attaches callback buttons to inline-mode results, so restore via the same DM lookup.
        caller = _private_chat_key(getattr(query.from_user, "id", None))
        data = query.data or ""
        cards = [m for (chat, d, _), m in self._messages.items() if chat == caller and d == data] if caller else []
        return TrackedCallbackQuery(query, cards[0], self, bot) if len(cards) == 1 else query


class TrackedCallbackQuery:
    """A tap whose card edits re-index the card's new keyboard (or drop it when the edit removes it), so
    multi-step pickers keep working whether the next tap carries its message or not. A restored tap
    (``bot`` set) addresses the card by chat and message id, since the message-less tap cannot edit."""

    def __init__(self, query: Any, message: Any, index: DmPromptIndex, bot: Any) -> None:
        self._query, self.message, self._index, self._bot = query, message, index, bot

    def __getattr__(self, name: str) -> Any:
        return getattr(self._query, name)

    async def edit_message_text(self, text: str, **kwargs: Any) -> Any:
        if self._bot is None:
            edited = await self._query.edit_message_text(text=text, **kwargs)
        else:
            edited = await self._bot.edit_message_text(
                chat_id=self.message.chat_id, message_id=self.message.message_id, text=text, **kwargs)
        return self._reindex(edited, kwargs.get("reply_markup"))

    async def edit_message_reply_markup(self, reply_markup: Any = None, **kwargs: Any) -> Any:
        if self._bot is None:
            edited = await self._query.edit_message_reply_markup(reply_markup=reply_markup, **kwargs)
        else:
            edited = await self._bot.edit_message_reply_markup(
                chat_id=self.message.chat_id, message_id=self.message.message_id, reply_markup=reply_markup, **kwargs)
        return self._reindex(edited, reply_markup)

    def _reindex(self, edited: Any, reply_markup: Any) -> Any:
        # An edit without a reply_markup drops the card's keyboard (Bot API), so its buttons go too.
        if self._bot is not None and getattr(edited, "message_id", None) is not None:
            self.message = edited
        if reply_markup is None:
            self._index.forget(self.message.chat_id, self.message)
        else:
            self._index.remember(reply_markup, self.message)
        return edited
