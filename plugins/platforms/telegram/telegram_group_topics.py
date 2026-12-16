"""Online forum-topic learning and Telegram's channel-directory seam.

Telegram cannot enumerate old forum names. Service events rename; optional creation
replies only seed unknowns so stale reply metadata cannot undo a learned rename.
"""

from __future__ import annotations

import hashlib
import json
import logging
from typing import TYPE_CHECKING, Any

from plugins.platforms.telegram.telegram_group_topic_cache import TelegramGroupTopicCacheMixin, optional_cache_action


def _session_entry_id(origin: dict[str, Any]) -> str | None:
    chat_id = origin.get("chat_id")
    if not chat_id:
        return None
    return f"{chat_id}:{thread_id}" if (thread_id := origin.get("thread_id")) else str(chat_id)


def _session_entry_name(origin: dict[str, Any]) -> str:
    base_name = origin.get("chat_name") or origin.get("user_name") or str(origin.get("chat_id"))
    if not (thread_id := origin.get("thread_id")):
        return base_name
    return f"{base_name} / {origin.get('chat_topic') or f'topic {thread_id}'}"


def configured_group_topics(value):
    """Yield (chat_id, chat_name, topic) from both supported config shapes."""
    if isinstance(value, dict):
        entries = ({"chat_id": key, "topics": topics} for key, topics in value.items())
    elif isinstance(value, list):
        entries = (entry for entry in value if isinstance(entry, dict))
    else:
        return
    for entry in entries:
        chat_id, topics = entry.get("chat_id"), entry.get("topics")
        if not isinstance(chat_id, (str, int)) or not str(chat_id).strip() or not isinstance(topics, list):
            continue
        raw_chat_name = entry.get("chat_name") or entry.get("name")
        chat_name = str(raw_chat_name).strip() if isinstance(raw_chat_name, str) and raw_chat_name.strip() else None
        for topic in topics:
            if not isinstance(topic, dict) or not isinstance(topic.get("thread_id"), (str, int)):
                continue
            clean = {key: value for key, value in topic.items() if key in {"name", "skill"} and isinstance(value, str)}
            clean["thread_id"] = str(topic["thread_id"])
            if clean["thread_id"].strip():
                yield str(chat_id), chat_name, clean


def _session_origins(store, home, profile_name):
    """Current peer rows, with the same legacy JSON fallback as session discovery."""
    entries = store.sessions.list_gateway_sessions(platform="telegram", active_only=False)
    if entries:
        for entry in entries:
            session = entry.session
            if (session.transport_profile or session.profile_name or "default") != profile_name:
                continue
            if session.origin is not None:
                origin: dict[str, Any] = dict(session.origin)
            elif session.origin_json:
                try:
                    parsed = json.loads(session.origin_json)
                except (TypeError, ValueError):
                    continue
                if not isinstance(parsed, dict):
                    continue
                origin = parsed
            else:
                origin = {"chat_id": session.chat_id, "thread_id": session.thread_id, "chat_name": session.display_name}
            yield origin, session.chat_type or origin.get("chat_type") or "dm"
        return
    try:
        data = json.loads((home / "sessions" / "sessions.json").read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return
    if not isinstance(data, dict):
        return
    for row in data.values():
        if not isinstance(row, dict) or not isinstance(row.get("origin"), dict):
            continue
        origin = dict(row["origin"])
        if origin.get("platform") != "telegram":
            continue
        if (row.get("transport_profile") or row.get("profile_name") or "default") == profile_name:
            yield origin, row.get("chat_type") or origin.get("chat_type") or "dm"


class TelegramGroupTopicsMixin(TelegramGroupTopicCacheMixin):
    """Persistent cache owned by the receiving adapter, never the routed runtime profile."""

    config: Any
    if TYPE_CHECKING:
        _effective_update_message: Any
        _telegram_allowed_chats: Any
        _chat_id_str: Any
        _log_blocked_user: Any
        _accept_update: Any
        _is_user_authorized_from_message: Any
        _effective_message_thread_id: Any
        _build_message_event: Any

    def _group_topic_namespace(self) -> dict[str, str]:
        token = getattr(getattr(self, "config", None), "token", None) or ""
        public_id, separator, _ = token.partition(":")
        # Prefer the stable public bot id (survives token rotation); malformed/test credentials
        # still get an isolated non-reversible identity, never a raw credential in SQLite/logs.
        bot_id = public_id if separator and public_id.isdecimal() else hashlib.sha256(token.encode()).hexdigest()
        profile = getattr(self, "_owner_profile", None) or getattr(self, "_hermes_profile_name", None) or "default"
        return {"profile_name": profile, "bot_id": bot_id}

    @staticmethod
    def _is_group_forum(message) -> bool:
        chat = getattr(message, "chat", None)
        return (
            chat is not None
            and str(getattr(chat, "type", "")) in {"group", "supergroup"}
            and getattr(chat, "is_forum", False) is True
        )

    async def _handle_forum_topic_status_update(self, update, context) -> None:
        """Textless service events learn labels and return, without entering the agent path."""
        message = self._effective_update_message(update)
        if message is None or not self._is_group_forum(message):
            return
        thread_id = getattr(message, "message_thread_id", None)
        if thread_id is None:
            return
        # A group message's intake: sender authorization, then the allowed_chats hard gate. A service
        # event carries no mention, so guest mode never admits one, and a group the bot is not
        # authorized for never names a topic in the channel directory.
        allowed = self._telegram_allowed_chats()
        if not self._sender_may_name_topics(message) or (allowed and self._chat_id_str(message) not in allowed):
            self._log_blocked_user(message, level=logging.DEBUG, what="forum topic name from")
            return

        def learn(store):
            key = dict(**self._group_topic_namespace(), chat_id=str(message.chat.id), thread_id=str(thread_id))
            store.routing.record_telegram_group_topic_observation(**key)
            for source in ("forum_topic_created", "forum_topic_edited"):
                name = getattr(getattr(message, source, None), "name", None)
                if isinstance(name, str) and name.strip():
                    store.routing.set_telegram_group_topic_name(**key, name=name, source=source)

        self._optional_group_topic_cache(learn)
        self._accept_update()

    def _sender_may_name_topics(self, message) -> bool:
        """The runner's decision for this sender. Without an allowlist the intake lets unknown senders
        through so a DM can reach pairing, and the runner then denies their group messages. Naming a
        topic happens before that runner check, so it asks the runner itself."""
        return self._is_user_authorized_from_message(message, pairing_shortcut=False)

    def _build_observed_message_event(self, message, msg_type, update_id=None):
        """Ingress-only builder: a display lookup is not proof this bot received traffic."""
        if getattr(self, "_update_receipt_dir", None) is not None and self._is_group_forum(message):
            thread_id = self._effective_message_thread_id(message)
            if thread_id and self._sender_may_name_topics(message):
                self._optional_group_topic_cache(lambda store: self._observe_group_topic_message(store, message, thread_id))
        return self._build_message_event(message, msg_type, update_id=update_id)

    def _observe_group_topic_message(self, store, message, thread_id):
        key = dict(**self._group_topic_namespace(), chat_id=str(message.chat.id), thread_id=thread_id)
        store.routing.record_telegram_group_topic_observation(**key)
        reply = getattr(message, "reply_to_message", None)
        created_name = getattr(getattr(reply, "forum_topic_created", None), "name", None)
        if isinstance(created_name, str) and created_name.strip():
            store.routing.set_telegram_group_topic_name(**key, name=created_name, source="creation_reply", only_if_unknown=True)

    def _resolve_group_topic_binding(self, message, thread_id: str) -> tuple:
        name = skill = None
        group_topics = (getattr(getattr(self, "config", None), "extra", None) or {}).get("group_topics")
        for chat_id, _, topic in configured_group_topics(group_topics):
            if chat_id == str(message.chat.id) and str(topic["thread_id"]) == thread_id:
                name, skill = topic.get("name"), topic.get("skill")
                break
        if not self._is_group_forum(message):
            return name, skill

        def resolve(store):
            return name or store.routing.get_telegram_group_topic_name(
                **self._group_topic_namespace(), chat_id=str(message.chat.id), thread_id=thread_id)

        return self._optional_group_topic_cache(resolve, fallback=name), skill

    async def list_channels(self) -> list[dict]:
        """Merge this transport's persisted sessions, learned labels and configured topics."""
        import asyncio
        return await asyncio.to_thread(self._list_group_topic_channels)

    def _list_group_topic_channels(self) -> list[dict]:
        fallback = self._merge_group_topic_channels([], [])

        def discover(store):
            return self._merge_group_topic_channels(
                _session_origins(store, self._update_receipt_dir, self._group_topic_namespace()["profile_name"]),
                optional_cache_action(lambda: store.routing.list_telegram_group_topic_names(**self._group_topic_namespace()), []))

        return self._optional_group_topic_cache(discover, fallback=fallback)

    def _merge_group_topic_channels(self, sessions, topics) -> list[dict]:
        group_topics = (getattr(getattr(self, "config", None), "extra", None) or {}).get("group_topics")
        configured = list(configured_group_topics(group_topics))
        owned = {(topic["chat_id"], topic["thread_id"]) for topic in topics}
        explicit = {(chat_id, str(topic["thread_id"])) for chat_id, _, topic in configured}
        origins: dict[str, tuple[dict[str, Any], str]] = {}
        for origin, kind in sessions:
            entry_id = _session_entry_id(origin)
            if not entry_id:
                continue
            # Persisted group labels may belong to a prior bot. Only this bot's scoped cache or
            # explicit config can name them; DM topic behavior stays untouched.
            if kind == "group" and origin.get("thread_id"):
                key = (str(origin.get("chat_id")), str(origin["thread_id"]))
                if key not in owned and key not in explicit:
                    continue
                origin["chat_topic"] = None
            origins.setdefault(entry_id, (origin, kind))
        chat_names = {str(origin["chat_id"]): origin["chat_name"] for origin, _ in origins.values() if origin.get("chat_name")}
        for topic in topics:
            entry_id = f"{topic['chat_id']}:{topic['thread_id']}"
            origin, kind = origins.get(entry_id, ({"chat_id": topic["chat_id"], "thread_id": topic["thread_id"]}, "group"))
            origin.update(chat_topic=topic["name"], chat_name=chat_names.get(topic["chat_id"]) or origin.get("chat_name"))
            origins[entry_id] = (origin, kind)
        # Override labels on discovered/observed entries only; unseen configured topics are merged
        # by build_channel_directory via configured_channels() so bare names and clash qualification hold.
        for chat_id, chat_name, topic in configured:
            entry_id = f"{chat_id}:{topic['thread_id']}"
            if entry_id not in origins:
                continue
            origin, kind = origins[entry_id]
            if chat_name:
                origin["chat_name"] = chat_name
            elif not origin.get("chat_name") and chat_names.get(chat_id):
                origin["chat_name"] = chat_names[chat_id]
            if topic.get("name"):
                origin["chat_topic"] = topic["name"]
            origins[entry_id] = (origin, kind)
        return [{"id": entry_id, "name": _session_entry_name(origin), "type": kind,
                 "thread_id": origin.get("thread_id")} for entry_id, (origin, kind) in origins.items()]
