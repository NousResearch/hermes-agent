"""A basic group that became a supergroup keeps working under the chat id Hermes knows it by.

Telegram replaces the group's chat id when the owner turns on topics, visible history, a public link
or some admin rights. Every call with the old id is then refused with ``migrate_to_chat_id``, and
messages arrive under the new id. The home channel, cron targets and session keys hold the old id, so
the pair is remembered: sends to the old id go to the new chat, and a message from the new chat goes on
in the old conversation (``gateway.telegram_identity``), where settings may name either id too. The
message itself keeps the chat id Telegram gave it, because its message ids are only valid there.

The new chat gets exactly what the old id already had, so only Telegram's word about the OLD chat is
taken: its answer to our own call, or the service message posted there. ``migrate_from_chat_id``, a
claim made in the new chat, is ignored.
"""

from __future__ import annotations

import json
from typing import Any

from gateway.telegram_identity import MovedMessageId, migrated_chats, remember_migration


# The only calls that may move to the new chat: none names a message. A message id belongs to the chat it
# was issued in, and the new chat has another message under the same number, so an edit, delete, reaction,
# pin, copy or forward (and any call not listed) keeps its chat id and is refused by Telegram.
_MOVABLE = frozenset({
    "sendMessage", "sendRichMessage", "sendPhoto", "sendAudio", "sendDocument", "sendVideo", "sendAnimation",
    "sendVoice", "sendVideoNote", "sendMediaGroup", "sendLocation", "sendVenue", "sendContact", "sendPoll",
    "sendDice", "sendSticker", "sendChatAction", "getChat", "getChatMember", "getChatMemberCount",
    "getChatAdministrators", "setMyCommands", "deleteMyCommands", "getMyCommands"})
# A send may quote a message; that one stayed in the old chat, so the text goes without the quote.
_QUOTE = frozenset({"reply_parameters", "reply_to_message_id", "allow_sending_without_reply"})


def _retarget(request_data: Any, moved: dict) -> Any:
    """``request_data`` for the new chat when it names a replaced one (``chat_id``, also inside a command
    scope), else as is. ``message_thread_id`` stays: a basic group has no topics, so it is the new chat's."""
    from telegram.request import RequestData
    from telegram.request._requestparameter import RequestParameter

    params = {param.name: param for param in request_data._parameters}
    for name in ("chat_id", "scope"):
        if (param := params.get(name)) is None:
            continue
        value = param.value
        if name == "scope" and isinstance(value, dict) and str(value.get("chat_id")) in moved:
            value = {**value, "chat_id": moved[str(value["chat_id"])]}
        elif name == "chat_id" and str(value) in moved:
            value = moved[str(value)]
            params = {key: p for key, p in params.items() if key not in _QUOTE}
        params[name] = RequestParameter(name, value, param.input_files)
    return RequestData(list(params.values()))


def _new_chat_id(payload: bytes) -> Any:
    try:
        return json.loads(payload)["parameters"]["migrate_to_chat_id"]
    except (ValueError, KeyError, TypeError):
        return None


def migrating_request_cls(request_cls: Any) -> Any:
    """``request_cls`` whose sends (``_MOVABLE``) follow a group to its new id. Every Bot API call of the
    adapter and the standalone sender passes here. A plain factory is returned as is."""
    if not isinstance(request_cls, type):
        return request_cls

    class _MigratingRequest(request_cls):
        __slots__ = ()

        async def do_request(self, *args, request_data=None, **kwargs):  # PTB passes keywords
            if request_data is None:
                return await super().do_request(*args, **kwargs)
            chat_id = request_data.parameters.get("chat_id")
            movable = str(args[0] if args else kwargs.get("url")).rpartition("/")[2] in _MOVABLE
            if movable and (moved := migrated_chats()):
                request_data = _retarget(request_data, moved)
            code, payload = await super().do_request(*args, request_data=request_data, **kwargs)
            if code == 400 and chat_id is not None and (new := _new_chat_id(payload)):
                remember_migration(chat_id, new)
                if movable:  # refused, so nothing was posted: the same call once more, to the new id
                    code, payload = await super().do_request(
                        *args, request_data=_retarget(request_data, {str(chat_id): new}), **kwargs)
            return code, payload

    return _MigratingRequest


def learn_chat_migration(update: Any) -> None:
    """Remember the pair from the service message Telegram posts in the old chat."""
    message = getattr(update, "message", None)
    if message is not None and (new := getattr(message, "migrate_to_chat_id", None)):
        remember_migration(message.chat.id, new)


def sent_message_id(msg: Any) -> str:
    """The id of a message we sent (PTB ``Message`` or raw result), tied to its chat in a group that moved."""
    if isinstance(msg, dict):
        msg = msg.get("result") or msg
        message_id, chat_id = msg.get("message_id"), (msg.get("chat") or {}).get("id")
    else:
        message_id, chat_id = msg.message_id, getattr(msg, "chat_id", None)
    return MovedMessageId(message_id, chat_id) if chat_id in migrated_chats().values() else str(message_id)


def edit_refusal(exc: Exception) -> dict:
    """``SendResult`` fields for a failed edit: when the group moved, the message stayed behind, so what it
    showed does not count as shown (the stream consumer then sends the whole answer to the new chat)."""
    return {"raw_response": {"chat_moved": True}} if getattr(exc, "new_chat_id", None) else {}
