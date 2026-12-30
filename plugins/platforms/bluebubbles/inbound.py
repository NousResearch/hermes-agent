"""BlueBubbles webhook hydration, routing, and admission ownership."""

import asyncio
import json
import logging
import os
import re
import time
from collections import OrderedDict
from copy import deepcopy
from contextlib import suppress
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Optional
from urllib.parse import quote
from weakref import WeakValueDictionary

import httpx

from gateway.platforms.base import BasePlatformAdapter
from gateway.platforms.event import MessageEvent, MessageType
from gateway.platforms.helpers import (
    MessageDeduplicator, admitted_attachments, authorization_ready, spoken_mention_clips, voice_mention_gate_enabled,
)

logger = logging.getLogger(__name__)

_HYDRATE_RETRY_DELAYS = (0.0, 0.05, 0.15)
_ATTACHMENT_WAIT_SECONDS = 300.0
_ATTACHMENT_RETRY_SECONDS = 5.0
_INBOUND_CACHE_SIZE = 2000
_INBOUND_CACHE_TTL = 300
_PHONE_RE = re.compile(r"\+?\d{7,15}")
_EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+")


@dataclass
class _InboundMessage:
    record: dict[str, Any] = field(default_factory=dict)
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    users: int = 0
    touched: float = field(default_factory=time.monotonic)
    origin: Optional[tuple[str, str]] = None
    accepted: bool = False
    attachment_deadline: float = 0.0
    retry_task: Any = None
    retry_payload: Any = None
    delivered: set[str] = field(default_factory=set)
    downloaded: dict[str, tuple[str, str]] = field(default_factory=dict)


def _ok():
    from aiohttp import web
    return web.Response(text="ok")


def _is_voice_attachment(att: dict[str, Any]) -> bool:
    """An audio attachment or a CAF memo that may lack an audio MIME."""
    return (att.get("mimeType") or "").lower().startswith("audio/") or (att.get("uti") or "").endswith("caf")


class BlueBubblesInboundMixin(BasePlatformAdapter):
    if TYPE_CHECKING:
        client: Optional[httpx.AsyncClient]
        require_mention: bool
        send_read_receipts: bool
        _mention_patterns: list[re.Pattern]
        _inbound_messages: OrderedDict[str, _InboundMessage]
        _inbound_route_locks: WeakValueDictionary[str, asyncio.Lock]
        _inbound_chat_tails: dict[str, asyncio.Future]
        _dedup: MessageDeduplicator

        async def _api_get(self, path: str) -> dict[str, Any]: ...
        async def _download_attachment(self, att_guid: str, att_meta: dict[str, Any]) -> Optional[str]: ...
        def _remember_chat_guid(self, address: str, guid: str) -> None: ...
        def _message_matches_mention_patterns(self, text: str) -> bool: ...
        def _clean_mention_text(self, text: str) -> str: ...
        async def mark_read(self, chat_id: str) -> bool: ...

    @staticmethod
    async def _wait_for_attachment_retry(delay):
        await asyncio.sleep(delay)

    def holds_unadmitted_input(self):
        """An idle restart must wait for messages already acknowledged to the server."""
        return any(state.users or state.retry_task is not None for state in self._inbound_messages.values())

    def _schedule_inbound_retry(self, payload, state, message_id):
        state.retry_payload = payload
        if not state.attachment_deadline:
            state.attachment_deadline = time.monotonic() + _ATTACHMENT_WAIT_SECONDS
        if state.retry_task is not None and not state.retry_task.done():
            return
        task = asyncio.create_task(self._retry_pending_inbound(state, message_id))
        state.retry_task = task
        self._background_tasks.add(task)
        task.add_done_callback(self._background_tasks.discard)

    async def _retry_pending_inbound(self, state, message_id):
        # Hold only this message between attempts; other messages may continue in this chat.
        state.users += 1
        try:
            while True:
                remaining = state.attachment_deadline - time.monotonic()
                await self._wait_for_attachment_retry(min(_ATTACHMENT_RETRY_SECONDS, max(0, remaining)))
                if state.retry_payload is None:
                    return
                payload = state.retry_payload
                response = await self._process_inbound(payload, {}, message_id, held=state)
                if state.retry_payload is None:
                    return
                if response.status != 503 and state.accepted and all(
                        not isinstance(a, dict) or not a.get("guid") or a["guid"] in state.delivered
                        for a in state.record.get("attachments") or []):
                    state.retry_payload = None
                    return
                if time.monotonic() >= state.attachment_deadline:
                    return
        finally:
            state.users -= 1
            state.retry_task = None

    @staticmethod
    def _value(*candidates: Any) -> Optional[str]:
        return next((c.strip() for c in candidates if isinstance(c, str) and c.strip()), None)

    async def _collect_attachments(self, record: dict[str, Any], *,
                                   state: Optional[_InboundMessage] = None):
        """Download inbound attachments and report the GUIDs included in this delivery."""
        media_urls: list[str] = []
        media_types: list[str] = []
        collected: set[str] = set()
        voice_paths: list[str] = []
        msg_type = MessageType.TEXT
        for att in record.get("attachments") or []:
            if not isinstance(att, dict):
                continue
            att_guid = att.get("guid", "")
            if not att_guid or (state is not None and att_guid in state.delivered):
                continue
            if att.get("transferState") not in (None, 5, "5"):
                continue
            mime = (att.get("mimeType") or "").lower()
            prior = state.downloaded.get(att_guid) if state is not None else None
            cached = prior[0] if prior and prior[1] == mime else None
            if not cached:
                for delay in _HYDRATE_RETRY_DELAYS:
                    if delay:
                        await asyncio.sleep(delay)
                    remaining = (state.attachment_deadline - time.monotonic()
                                 if state is not None and state.attachment_deadline else _ATTACHMENT_WAIT_SECONDS)
                    if remaining <= 0:
                        break
                    try:
                        async with asyncio.timeout(remaining):
                            cached = await self._download_attachment(att_guid, att)
                    except TimeoutError:
                        break
                    if cached:
                        break
            if not cached:
                continue
            mime = (att.get("mimeType") or "").lower()
            if state is not None:
                state.downloaded[att_guid] = cached, mime
            is_voice = _is_voice_attachment(att)
            if is_voice:
                voice_paths.append(cached)
                if not mime.startswith("audio/"):
                    mime = "audio/x-caf"
            media_urls.append(cached)
            media_types.append(mime)
            collected.add(att_guid)
            msg_type = (MessageType.PHOTO if mime.startswith("image/") else MessageType.VOICE if is_voice
                        else MessageType.VIDEO if mime.startswith("video/") else MessageType.DOCUMENT)
        if len(media_urls) > 1 and any(m.split("/")[0] == "image" for m in media_types):  # any image → PHOTO
            msg_type = MessageType.PHOTO
        return media_urls, media_types, msg_type, collected, voice_paths

    def _resolve_chat_and_sender(self, payload: dict[str, Any], record: dict[str, Any]):
        """Only a complete, unambiguous chat GUID may select a reply destination."""
        chats = [c for c in record.get("chats") or [] if isinstance(c, dict)]
        # A partial first chat often survives alongside the complete REST relationship.
        # Do not let it (or a short top-level identifier) mask the resolved GUID.
        candidates = [record.get("chatGuid"), payload.get("chatGuid"), record.get("chat_guid"),
                      payload.get("chat_guid")]
        candidates.extend(c.get(key) for c in chats for key in ("guid", "chatGuid", "[auth-key]"))
        guids = [v.strip() for v in candidates if isinstance(v, str) and self._has_real_chat_guid(v.strip())]
        # A DM can have both any and iMessage aliases. Never combine two group destinations.
        routes = {g[g.index(";"):] if ";-;" in g else g for g in guids}
        guid = guids[0] if len(routes) == 1 else None
        group = self._is_group_record(record, guid)
        if group and guid and ";+;" not in guid:
            guid = None
        chat = next((c for c in chats if guid and guid in (c.get("guid"), c.get("chatGuid"),
                                                            c.get("[auth-key]"))), {})
        identifier = self._value(chat.get("chatIdentifier"), chat.get("identifier"),
                                 record.get("chatIdentifier"), payload.get("chatIdentifier"),
                                 record.get("identifier"), payload.get("identifier"))
        handle = record.get("handle")
        sender = self._value(handle.get("address") if isinstance(handle, dict) else None, record.get("sender"),
                             record.get("from"), record.get("address"))
        if group:
            # A group identifier is never the person who spoke. Keep the sender for authorization.
            group_id = guid.split(";+;", 1)[1] if guid else identifier
            return guid, group_id, sender
        return guid, identifier, sender or (guid.split(";-;", 1)[1] if guid else None)

    @staticmethod
    def _is_group_record(record: dict[str, Any], chat_guid: Optional[str]) -> bool:
        if record.get("isGroup") or ";+;" in (chat_guid or ""):
            return True
        for chat in record.get("chats") or []:
            if not isinstance(chat, dict):
                continue
            with suppress(TypeError, ValueError):
                # BlueBubbles v1.9.9: group chats are style 43; one-to-one DMs are style 45.
                if int(chat.get("style") or 0) == 43:
                    return True
        return False

    @staticmethod
    def _canonical_session_chat_id(chat_guid: Optional[str], chat_identifier: Optional[str],
                                   sender: Optional[str], is_group: bool) -> Optional[str]:
        """Collapse BlueBubbles DM GUID aliases onto the address while preserving group GUIDs."""
        if is_group:
            return chat_guid
        address = chat_guid.split(";-;", 1)[-1] if chat_guid and ";-;" in chat_guid else None
        if chat_identifier and (chat_identifier in (sender, address)
                                or _PHONE_RE.fullmatch(chat_identifier) or _EMAIL_RE.fullmatch(chat_identifier)):
            return chat_identifier
        if sender and ";" not in sender:
            return sender
        if address:
            return address
        return chat_guid

    @staticmethod
    def _has_real_chat_guid(chat_guid: Optional[str]) -> bool:
        return bool(chat_guid and re.fullmatch(r"[^;]+;[+-];[^;]+", chat_guid))

    @staticmethod
    def _is_receipt_only_update(event_type: str, record: dict[str, Any]) -> bool:
        # Receipt snapshots can also carry previously unseen content and completed attachments.
        return (event_type == "updated-message"
                and not any(record.get(key) for key in ("text", "message", "body", "attachments")))

    def _has_pending_inbound_content(self, message_id: Optional[str]) -> bool:
        state = self._inbound_messages.get(message_id)
        if state is None:
            return False
        if not state.accepted:
            return any(state.record.get(key) for key in ("text", "message", "body", "attachments"))
        return any(isinstance(att, dict) and att.get("guid") and att["guid"] not in state.delivered
                   for att in state.record.get("attachments") or [])

    async def _hydrate_inbound_record(self, message_id: Optional[str], *, need_sender=False) -> dict[str, Any]:
        """Fetch routing and attachment relationships with bounded in-request retries.

        Handle transient API/relationship lag here without relying on webhook redelivery.
        """
        if not message_id or message_id in {".", ".."} or not self.client:
            return {}
        fields = "chats,attachments,handle" if need_sender else "chats,attachments"
        last_error: Optional[Exception] = None
        last_record: dict[str, Any] = {}
        for delay in _HYDRATE_RETRY_DELAYS:
            if delay:
                await asyncio.sleep(delay)
            try:
                data = (await self._api_get(
                    f"/api/v1/message/{quote(message_id, safe='')}?with={fields}")).get("data")
                last_error = None
            except (httpx.HTTPError, OSError, ValueError) as exc:
                last_error = exc
                continue
            if isinstance(data, dict):
                last_record = data
                chats = [chat for chat in (data.get("chats") or []) if isinstance(chat, dict)]
                if chats and all(att.get("transferState") in (None, 5, "5")
                                 for att in (data.get("attachments") or []) if isinstance(att, dict)):
                    return data
        if last_error is not None:
            raise last_error
        return last_record

    @staticmethod
    def _merge_inbound_record(target: dict[str, Any], incoming: dict[str, Any]) -> None:
        """Refresh metadata by identity without erasing fields omitted by sparse echoes."""
        for key, value in incoming.items():
            if value in (None, "", []):
                continue
            if key in {"attachments", "chats"} and isinstance(value, list):
                current = target.setdefault(key, [])
                seen = {item.get("guid") or item.get("[auth-key]") or repr(item): item
                        for item in current if isinstance(item, dict)}
                for item in value:
                    identity = (item.get("guid") or item.get("[auth-key]") or repr(item)
                                if isinstance(item, dict) else repr(item))
                    if identity in seen and isinstance(item, dict):
                        BlueBubblesInboundMixin._merge_inbound_record(seen[identity], item)
                    else:
                        copied = deepcopy(item)
                        current.append(copied)
                        if isinstance(copied, dict):
                            seen[identity] = copied
            elif isinstance(value, dict) and isinstance(target.get(key), dict):
                BlueBubblesInboundMixin._merge_inbound_record(target[key], value)
            else:
                target[key] = deepcopy(value)

    def adopt_held_inbound(self, predecessor):
        """Use the runner's handoff seam to preserve partial media and sparse records."""
        for message_id, held in getattr(predecessor, "_inbound_messages", {}).items():
            current = self._inbound_messages.get(message_id)
            if current is None:
                self._inbound_messages[message_id] = held
            elif current is not held:
                merged = deepcopy(held.record)
                self._merge_inbound_record(merged, current.record)
                current.record.clear()
                current.record.update(merged)
                current.accepted = current.accepted or held.accepted
                current.origin = current.origin or held.origin
                current.delivered.update(held.delivered)
                for guid, cached in held.downloaded.items():
                    current.downloaded.setdefault(guid, cached)
                current.touched = max(current.touched, held.touched)
                if held.retry_payload is not None:
                    current.retry_payload = held.retry_payload
                    current.attachment_deadline = held.attachment_deadline
        for message_id, state in list(self._inbound_messages.items()):
            if state.retry_payload is not None:
                self._schedule_inbound_retry(state.retry_payload, state, message_id)
        for message_id, state in list(self._inbound_messages.items()):
            if len(self._inbound_messages) <= _INBOUND_CACHE_SIZE:
                break
            if not state.users and (state.retry_task is None or state.retry_task.done()):
                self._inbound_messages.pop(message_id)

    def _restore_admitted_content(self, state, message_id):
        """Restore only accepted content from the runner's reconnect-carried cache."""
        if not message_id:
            return
        state.accepted = state.accepted or self._dedup.contains(json.dumps(["message", message_id]))
        for attachment in state.record.get("attachments") or []:
            if isinstance(attachment, dict) and (guid := attachment.get("guid")):
                if self._dedup.contains(json.dumps(["attachment", message_id, guid])):
                    state.delivered.add(guid)

    def _remember_admitted_content(self, message_id, attachments):
        if not message_id:
            return
        self._dedup.is_duplicate(json.dumps(["message", message_id]))
        for guid in attachments:
            self._dedup.is_duplicate(json.dumps(["attachment", message_id, guid]))

    def _get_inbound_message(self, message_id: Optional[str], record: dict[str, Any]) -> _InboundMessage:
        now = time.monotonic()
        for key, state in list(self._inbound_messages.items()):
            if (not state.users and (state.retry_task is None or state.retry_task.done())
                    and now - state.touched >= _INBOUND_CACHE_TTL):
                self._inbound_messages.pop(key)
        state = self._inbound_messages.get(message_id) if message_id else None
        if state is None:
            state = _InboundMessage()
            if message_id:
                for key, old in list(self._inbound_messages.items()):
                    if len(self._inbound_messages) < _INBOUND_CACHE_SIZE:
                        break
                    if not old.users and (old.retry_task is None or old.retry_task.done()):
                        self._inbound_messages.pop(key)
                self._inbound_messages[message_id] = state
        if message_id:
            self._inbound_messages.move_to_end(message_id)
        state.touched = now
        state.users += 1
        # Merge before waiting: an update can enrich the owner across hydration/download awaits.
        self._merge_inbound_record(state.record, record)
        self._restore_admitted_content(state, message_id)
        return state

    def _reserve_inbound_turn(self, chat_id: str):
        previous = self._inbound_chat_tails.get(chat_id)
        current = asyncio.get_running_loop().create_future()
        self._inbound_chat_tails[chat_id] = current
        return previous, current

    def _finish_inbound_turn(self, chat_id: str, previous, current) -> None:
        def release(_=None):
            if not current.done():
                current.set_result(None)
            if self._inbound_chat_tails.get(chat_id) is current:
                self._inbound_chat_tails.pop(chat_id, None)
        # A cancelled waiter must not let its successor overtake a still-running predecessor.
        if previous is not None and not previous.done():
            previous.add_done_callback(release)
        else:
            release()

    def _inbound_route_lock(self, payload, record):
        """Match a sparse chat identifier to its full GUID for ordering only."""
        guid, identifier, sender = self._resolve_chat_and_sender(payload, record)
        hint = guid or identifier or sender
        if not hint:
            return asyncio.Lock()
        if self._has_real_chat_guid(hint):
            hint = hint.split(";", 2)[-1]
        return self._inbound_route_locks.setdefault(hint, asyncio.Lock())

    async def _route_inbound_message(self, payload, state, message_id):
        record = state.record
        chat_guid, chat_identifier, sender = self._resolve_chat_and_sender(payload, record)
        if not chat_guid or not sender:
            try:
                hydrated = (await self._hydrate_inbound_record(message_id) if sender else
                            await self._hydrate_inbound_record(message_id, need_sender=True))
                self._merge_inbound_record(record, hydrated)
                if (not hydrated.get("chats") and self.client and message_id
                        and self._has_pending_inbound_content(message_id)):
                    self._schedule_inbound_retry(payload, state, message_id)
            except (httpx.HTTPError, OSError, ValueError) as exc:
                logger.warning("[bluebubbles] inbound hydration failed: %s", type(exc).__name__)
                if message_id and self._has_pending_inbound_content(message_id):
                    self._schedule_inbound_retry(payload, state, message_id)
            chat_guid, chat_identifier, sender = self._resolve_chat_and_sender(payload, record)
        if not self._has_real_chat_guid(chat_guid):
            logger.debug("[bluebubbles] waiting for a complete chat GUID")
            return None
        is_group = self._is_group_record(record, chat_guid)
        chat_id = self._canonical_session_chat_id(chat_guid, chat_identifier, sender, is_group)
        if not sender or not chat_id:
            return None
        if state.origin is not None and state.origin != (chat_id, sender):
            state.retry_payload = None
            return None
        state.origin = (chat_id, sender)
        if not is_group:
            self._remember_chat_guid(chat_id, chat_guid)
        return chat_guid, chat_id, chat_identifier, sender, is_group

    async def _refresh_pending_attachments(self, state, message_id):
        if not state.attachment_deadline:
            state.attachment_deadline = time.monotonic() + _ATTACHMENT_WAIT_SECONDS
        remaining = state.attachment_deadline - time.monotonic()
        if self.client and remaining > 0:
            try:
                async with asyncio.timeout(remaining):
                    self._merge_inbound_record(state.record, await self._hydrate_inbound_record(message_id))
            except (httpx.HTTPError, OSError, ValueError, TimeoutError) as exc:
                logger.warning("[bluebubbles] attachment hydration failed: %s", type(exc).__name__)

    async def _spoken_mention_matches(self, state, source, media_urls, voice_paths):
        if voice_paths and await spoken_mention_clips(
                voice_paths, self._mention_patterns, adapter=self, source=source):
            return True
        # The speech helper discards the audio on a miss. Release the rest of the envelope too.
        for path in set(media_urls) - set(voice_paths):
            with suppress(OSError):
                os.remove(path)
        state.downloaded.clear()
        state.retry_payload = None
        return False

    def _inbound_source(self, route, record):
        guid, chat_id, identifier, sender, is_group = route
        chat = next((c for c in record.get("chats") or [] if isinstance(c, dict)
                     and guid in (c.get("guid"), c.get("chatGuid"), c.get("[auth-key]"))), {})
        source = self.build_source(chat_id=chat_id, chat_name=self._value(chat.get("displayName"), identifier, chat_id),
                                   chat_type="group" if is_group else "dm",
                                   user_id=sender, user_name=sender, chat_id_alt=identifier if is_group else chat_id)
        # The adapter guard reads platform overrides, while the session store also
        # sees the global default. Carry the group choice with the authenticated sender.
        if is_group and self.config.extra.get("group_sessions_per_user") is False:
            source.shared_session = True
        return source

    def _caption(self, record):
        return self._value(record.get("text"), record.get("message"), record.get("body")) or ""

    def _allows_media(self, record, gated):
        if not gated:
            return True
        if text := self._caption(record):
            return self._message_matches_mention_patterns(text)
        return voice_mention_gate_enabled(self.config.extra) and any(
            _is_voice_attachment(a) for a in record.get("attachments") or [] if isinstance(a, dict))

    def _same_origin(self, state, payload):
        guid, identifier, sender = self._resolve_chat_and_sender(payload, state.record)
        if not guid or not sender:
            return False
        group = self._is_group_record(state.record, guid)
        return state.origin == (self._canonical_session_chat_id(guid, identifier, sender, group), sender)

    async def _media_still_allowed(self, state, payload, source, gated):
        # Hydration or a concurrent update may change the sender, chat or caption.
        await authorization_ready(self)
        if (self._same_origin(state, payload) and self._allows_media(state.record, gated)
                and self._is_sender_authorized(source.user_id, source.chat_type, source.chat_id) is True):
            return True
        state.retry_payload = None
        return False

    async def _deliver_inbound_message(self, payload, state, message_id, route):
        from aiohttp import web

        record = state.record
        source = self._inbound_source(route, record)
        gated = source.chat_type == "group" and self.require_mention
        if gated and self._caption(record) and not self._allows_media(record, gated):
            state.retry_payload = None
            return _ok()
        await authorization_ready(self)
        authorized = self._is_sender_authorized(source.user_id, source.chat_type, source.chat_id) is True
        has_attachments = bool(record.get("attachments"))
        urls, types, kind, collected, voice_paths = [], [], MessageType.TEXT, set(), []
        pending = set()
        if has_attachments and authorized:
            await self._refresh_pending_attachments(state, message_id)
            if not await self._media_still_allowed(state, payload, source, gated):
                return _ok()
            self._restore_admitted_content(state, message_id)
            prior = await admitted_attachments(self, source, message_id)
            if prior is not None:
                state.accepted = True
                state.delivered.update(prior)
            urls, types, kind, collected, voice_paths = await self._collect_attachments(record, state=state)
            if not await self._media_still_allowed(state, payload, source, gated):
                return _ok()
            pending = {att["guid"] for att in record.get("attachments") or []
                       if isinstance(att, dict) and att.get("guid")} - state.delivered - collected
            if pending and time.monotonic() < state.attachment_deadline:
                if not message_id:
                    return web.json_response({"error": "pending media requires a message id"}, status=400)
                self._schedule_inbound_retry(payload, state, message_id)
                return _ok()
        elif not authorized:
            state.retry_payload = None

        # A second webhook can enrich this same record during any await above.
        # Recheck policy and caption after download, before claiming this GUID.
        if not self._same_origin(state, payload) or not self._allows_media(record, gated):
            state.retry_payload = None
            return _ok()
        text = self._caption(record)
        if gated and not text and not state.accepted:
            if not await self._spoken_mention_matches(state, source, urls, voice_paths):
                return _ok()
            if not await self._media_still_allowed(state, payload, source, gated):
                return _ok()
            kind = MessageType.VOICE
        elif gated:
            text = self._clean_mention_text(text)
        if state.accepted and not urls:
            return _ok()
        if state.accepted or (not text and has_attachments and not pending):
            text = "(attachment)"
        if pending:
            text = (text + "\n\n[An attachment was included, but could not be retrieved within five minutes.]").strip()
        if not text:
            return web.json_response({"error": "missing message fields"}, status=400)
        event = MessageEvent(
            text=text, message_type=kind, source=source,
            raw_message={**payload, "data": deepcopy(record)}, message_id=message_id,
            reply_to_message_id=self._value(record.get("threadOriginatorGuid"), record.get("associatedMessageGuid")),
            media_urls=urls, media_types=types)
        return await self._admit_inbound_event(event, state, collected, authorized)

    def _start_session_processing(self, event, session_key, *, interrupt_event=None):
        """An idle /mute runs in a background task. Its store write is synchronous through
        handler return. Other commands can have side effects before an await, so cancellation
        alone is insufficient evidence that they can safely run again."""
        started = super()._start_session_processing(event, session_key, interrupt_event=interrupt_event)
        if not started or not event.message_id or event.get_command() != "mute":
            return started
        message_id = event.message_id
        state = self._inbound_messages.get(message_id)
        if state is None:
            return started
        state.users += 1

        def release_if_cancelled(task):
            state.users -= 1
            if task.cancelled() and not event._handler_returned:
                state.accepted = False
                self._dedup.discard(json.dumps(["message", message_id]))

        self._session_tasks[session_key].add_done_callback(release_if_cancelled)
        return started

    async def _dispatch_until_admitted(self, event):
        waiter = event._admission_waiter
        if waiter is None or not event.get_command() or not self._active_sessions:
            return await self.handle_message(event)
        # An inline command can be rewritten into an ordinary queued turn. Its reply
        # still belongs to the handler, but the webhook only needs the commit.
        dispatch = asyncio.create_task(self.handle_message(event))
        self._background_tasks.add(dispatch)
        dispatch.add_done_callback(self._background_tasks.discard)
        try:
            await asyncio.wait((dispatch, waiter), return_when=asyncio.FIRST_COMPLETED)
            if dispatch.done() or event._interrupt_accepted:
                await dispatch
        except asyncio.CancelledError:
            if not waiter.done():
                dispatch.cancel()
            raise

    async def _admit_inbound_event(self, event, state, attachments, authorized):
        from aiohttp import web

        if state.accepted:
            # Native admission keys by message GUID plus revision. New media is a new input,
            # while the original GUID must remain intact for provider replies and reactions.
            event.edit_revision = f"attachments:{len(state.delivered)}"
        event._provider_attachment_ids = tuple(sorted(attachments))
        if getattr(self.gateway_runner, "session_authority", None) is not None:
            event._admission_waiter = asyncio.get_running_loop().create_future()
        try:
            await self._dispatch_until_admitted(event)
        finally:
            if event._admission_waiter is not None and event._admission_waiter.done():
                event._gateway_accepted = event._admission_waiter.result()
            # Admission, not model/output completion, is the point of no replay.
            if event._gateway_accepted or event._interrupt_accepted:
                state.accepted = True
                self._remember_admitted_content(event.message_id, attachments)
                state.delivered.update(attachments)
                for guid in attachments:
                    state.downloaded.pop(guid, None)
        if not event._gateway_accepted:
            # The runner still sees a denied or unpaired sender, without media or retry work.
            return web.json_response({"error": "gateway did not accept message"}, status=503) if authorized else _ok()
        source = event.source
        if (self.send_read_receipts
                and self._is_sender_authorized(source.user_id, source.chat_type, source.chat_id) is True):
            task = asyncio.create_task(self.mark_read(source.chat_id))
            self._background_tasks.add(task)
            task.add_done_callback(self._background_tasks.discard)
        return _ok()

    async def _process_inbound(self, payload, record, message_id, *, held=None):
        state = held or self._get_inbound_message(message_id, record)
        if held is None and (state.retry_task is None or state.retry_task.done()):
            state.attachment_deadline = 0.0
        if held is not None:
            state.users += 1
        try:
            async with state.lock:
                attachments = {att.get("guid") for att in state.record.get("attachments") or []
                               if isinstance(att, dict) and att.get("guid")}
                if state.accepted and attachments <= state.delivered:
                    return _ok()
                async with self._inbound_route_lock(payload, state.record):
                    route = await self._route_inbound_message(payload, state, message_id)
                    if route is None:
                        return _ok()
                    previous, current = self._reserve_inbound_turn(route[1])
                try:
                    if previous is not None:
                        await asyncio.shield(previous)
                    return await self._deliver_inbound_message(payload, state, message_id, route)
                finally:
                    self._finish_inbound_turn(route[1], previous, current)
        finally:
            state.users -= 1
            state.touched = time.monotonic()
            task = state.retry_task
            if (state.accepted and task is not None and task is not asyncio.current_task()
                    and all(not isinstance(a, dict) or not a.get("guid") or a["guid"] in state.delivered
                            for a in state.record.get("attachments") or [])):
                state.retry_payload = None
                task.cancel()
