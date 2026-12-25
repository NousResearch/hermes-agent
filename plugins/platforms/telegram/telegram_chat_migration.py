"""A basic group that became a supergroup keeps working under the chat id Hermes knows it by.

Telegram replaces the group's chat id when the owner turns on topics, visible history, a public link
or some admin rights. Every call with the old id is then refused with ``migrate_to_chat_id``, and
messages arrive under the new id. The home channel, cron targets and session keys hold the old id, so
the pair is remembered once and translated at the two edges: outbound calls go to the new id, inbound
updates are read under the old one. Per-chat settings may name either id (``gateway.telegram_identity``).

The new chat gets exactly what the old id already had, so only Telegram's word about the OLD chat is
taken: its answer to our own call, or the service message posted there. ``migrate_from_chat_id``, a
claim made in the new chat, is ignored.
"""

from __future__ import annotations

import json
from typing import Any

from gateway.telegram_identity import migrated_chats, remember_migration


def _retarget(request_data: Any, moved: dict) -> Any:
    """``request_data`` with a replaced group's id swapped (``chat_id``, also inside a command scope)."""
    from telegram.request import RequestData
    from telegram.request._requestparameter import RequestParameter

    def swap(param):
        value = param.value
        if param.name == "scope" and isinstance(value, dict) and str(value.get("chat_id")) in moved:
            value = {**value, "chat_id": moved[str(value["chat_id"])]}
        elif param.name == "chat_id" and str(value) in moved:
            value = moved[str(value)]
        else:
            return param
        return RequestParameter(param.name, value, param.input_files)

    return RequestData([swap(param) for param in request_data._parameters])


def _new_chat_id(payload: bytes) -> Any:
    try:
        return json.loads(payload)["parameters"]["migrate_to_chat_id"]
    except (ValueError, KeyError, TypeError):
        return None


def migrating_request_cls(request_cls: Any) -> Any:
    """``request_cls`` whose Bot API calls follow a group to its new id. Every send, edit, upload and
    lookup of the adapter and the standalone sender passes here. A plain factory is returned as is."""
    if not isinstance(request_cls, type):
        return request_cls

    class _MigratingRequest(request_cls):
        __slots__ = ()

        async def do_request(self, *args, request_data=None, **kwargs):  # PTB passes keywords
            if request_data is None:
                return await super().do_request(*args, **kwargs)
            chat_id = request_data.parameters.get("chat_id")
            if moved := migrated_chats():
                request_data = _retarget(request_data, moved)
            code, payload = await super().do_request(*args, request_data=request_data, **kwargs)
            if code == 400 and chat_id is not None and (new := _new_chat_id(payload)):
                # Refused, so nothing was posted: the same call once more, to the new id.
                remember_migration(chat_id, new)
                code, payload = await super().do_request(
                    *args, request_data=_retarget(request_data, {str(chat_id): new}), **kwargs)
            return code, payload

    return _MigratingRequest


def _has_conversation(adapter: Any, chat_id: int) -> bool:
    """Whether a conversation already runs under the new id (it started before the pair was known):
    then that one goes on, instead of falling back to the old chat's."""
    store = getattr(adapter, "_session_store", None)
    return store is not None and any(
        e.origin is not None and e.origin.platform == adapter.platform and str(e.origin.chat_id) == str(chat_id)
        for e in store.list_sessions())


def apply_chat_migration(adapter: Any, update: Any) -> None:
    """Learn from the old chat's service message; read an update from the new chat under the old id."""
    chat = update.effective_chat
    if chat is None:
        return
    if new := getattr(update.message, "migrate_to_chat_id", None):
        remember_migration(chat.id, new)
        return
    old = next((old for old, new in migrated_chats().items() if new == chat.id), None)
    if old is not None and not _has_conversation(adapter, chat.id):
        with chat._unfrozen():
            chat.id = int(old)
