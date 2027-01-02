"""Short-lived memory of unaddressed Telegram album items.

Telegram delivers an album (``media_group_id``) as one message per item and puts the caption on a
single item. With ``require_mention`` the gate judges each item alone, so an @mention in one caption,
or a later "@bot" reply to one item, used to reach the agent with only that item. The Bot API cannot
fetch an old message by id, so the adapter keeps the skipped items here (``Message`` objects only;
nothing is downloaded or added to any transcript) and pulls them back in once the album is addressed.
"""

import logging
import time
from collections import OrderedDict
from typing import Any, Optional

from plugins.platforms.telegram.telegram_text_photo_pairing import release_text_claim
from plugins.platforms.telegram.telegram_voice_mention import admit_media

logger = logging.getLogger("plugins.platforms.telegram.adapter")

# Long enough for "send the files, then reply @bot a few minutes later"; short enough to stay small.
ALBUM_ITEM_TTL_SECONDS = 1800.0
ALBUM_ITEM_MAX_ENTRIES = 300
# Window in which later items of an addressed album bypass the mention gate.
TRIGGERED_ALBUM_TTL_SECONDS = 60.0


class RecentAlbumItems:
    def __init__(self, ttl: float = ALBUM_ITEM_TTL_SECONDS, max_entries: int = ALBUM_ITEM_MAX_ENTRIES,
                 triggered_ttl: float = TRIGGERED_ALBUM_TTL_SECONDS, clock=time.monotonic):
        self._ttl = ttl
        self._max = max_entries
        self._triggered_ttl = triggered_ttl
        self._clock = clock
        # (chat_id, message_id) -> (stored_at, media_group_id, message, update_id)
        self._items: OrderedDict[tuple[str, int], tuple[float, str, Any, Optional[int]]] = OrderedDict()
        self._triggered: dict[tuple[str, str], float] = {}

    def _prune(self) -> None:
        now = self._clock()
        while self._items:
            key, (stored_at, *_rest) = next(iter(self._items.items()))
            if now - stored_at <= self._ttl and len(self._items) <= self._max:
                break
            self._items.popitem(last=False)
        for key in [k for k, expires in self._triggered.items() if expires < now]:
            del self._triggered[key]

    def remember(self, chat_id: str, message: Any, update_id: Optional[int] = None) -> None:
        media_group_id = getattr(message, "media_group_id", None)
        message_id = getattr(message, "message_id", None)
        if not media_group_id or message_id is None:
            return
        self._items[(str(chat_id), int(message_id))] = (self._clock(), str(media_group_id), message, update_id)
        self._prune()

    def media_group_of(self, chat_id: str, message: Any) -> Optional[str]:
        """``media_group_id`` from the message itself, else from a remembered copy of it."""
        media_group_id = getattr(message, "media_group_id", None)
        if media_group_id:
            return str(media_group_id)
        message_id = getattr(message, "message_id", None)
        if message_id is None:
            return None
        entry = self._items.get((str(chat_id), int(message_id)))
        return entry[1] if entry else None

    def siblings(self, chat_id: str, media_group_id: str, exclude_message_id: Any = None, *,
                 pop: bool = False) -> list[tuple[Any, Optional[int]]]:
        """Remembered items of the album, oldest first, as ``(message, update_id)``."""
        self._prune()
        chat_id = str(chat_id)
        exclude = int(exclude_message_id) if exclude_message_id is not None else None
        keys = sorted(
            key for key, (_ts, group, _msg, _uid) in self._items.items()
            if key[0] == chat_id and group == str(media_group_id) and key[1] != exclude)
        found = [(self._items[key][2], self._items[key][3]) for key in keys]
        if pop:
            for key in keys:
                del self._items[key]
        return found

    def mark_triggered(self, chat_id: str, media_group_id: str) -> bool:
        """Mark the album addressed; True only the first time (within the window)."""
        self._prune()
        key = (str(chat_id), str(media_group_id))
        first = key not in self._triggered
        self._triggered[key] = self._clock() + self._triggered_ttl
        return first

    def is_triggered(self, chat_id: str, media_group_id: Optional[str]) -> bool:
        if not media_group_id:
            return False
        expires = self._triggered.get((str(chat_id), str(media_group_id)))
        return expires is not None and expires >= self._clock()


def _memory(adapter: Any) -> RecentAlbumItems:
    """The adapter's album memory, created on first use (test adapters built via ``object.__new__``
    skip ``__init__``)."""
    items = adapter.__dict__.get("_recent_album_items")
    if items is None:
        items = adapter._recent_album_items = RecentAlbumItems()
    return items


def _group_album(adapter: Any, msg: Any) -> Optional[str]:
    """The message's ``media_group_id`` in a group chat, else None (DMs never hit the mention gate)."""
    media_group_id = getattr(msg, "media_group_id", None)
    return str(media_group_id) if media_group_id and adapter._is_group_chat(msg) else None


def album_rides_along(adapter: Any, msg: Any) -> bool:
    """True for a later item of an album another item already addressed: it skips the mention gate."""
    media_group_id = _group_album(adapter, msg)
    return bool(media_group_id) and _memory(adapter).is_triggered(adapter._chat_id_str(msg), media_group_id)


async def admit_album_item(adapter: Any, msg: Any, update_id: Optional[int]) -> Optional[list[str]]:
    """``admit_media``, except that an album is judged as a whole: a later item of an addressed album is
    admitted, and an item the gate drops is remembered in case another item of its album is addressed
    (unless it is observed, which already stores it). Callers authorize the sender first."""
    if album_rides_along(adapter, msg):
        return []
    clips = await admit_media(adapter, msg)
    if (clips is None and _group_album(adapter, msg) and not adapter._is_own_message(msg)
            and not adapter._should_observe_unmentioned_group_message(msg)):
        _memory(adapter).remember(adapter._chat_id_str(msg), msg, update_id)
    return clips


def take_earlier_album_items(adapter: Any, msg: Any) -> list[tuple[Any, Optional[int]]]:
    """Mark ``msg``'s album addressed and hand back the items the gate dropped before it, oldest first
    (only the first addressed item of an album collects them)."""
    media_group_id = _group_album(adapter, msg)
    if not media_group_id:
        return []
    chat_id = adapter._chat_id_str(msg)
    if not _memory(adapter).mark_triggered(chat_id, media_group_id):
        return []
    items = _memory(adapter).siblings(chat_id, media_group_id, getattr(msg, "message_id", None), pop=True)
    for item, _update_id in items:
        logger.info("[Telegram] Including earlier album item %s with addressed album %s",
                    getattr(item, "message_id", None), media_group_id)
    return items


async def dispatch_earlier_album_items(adapter: Any, msg: Any) -> None:
    """Route the items the gate dropped before ``msg`` addressed their album into the album's turn.

    They run without ``msg``'s update claim: queueing one would accept that update before ``msg`` itself is
    downloaded, and a restart in between would drop its redelivery. A broken item never costs ``msg`` its turn."""
    admission = getattr(adapter, "_update_admission", None)
    for item, update_id in take_earlier_album_items(adapter, msg):
        claim = admission.set(None) if admission is not None else None
        try:
            await adapter._dispatch_media_message(item, update_id, [])
        except Exception:  # health: allow BLE001 -- an optional sibling; the addressed item still runs
            logger.warning("[Telegram] Could not include earlier album item %s", getattr(item, "message_id", None), exc_info=True)
        finally:
            if admission is not None and claim is not None:
                admission.reset(claim)
            release_text_claim(adapter, item)  # the handler's decorator only releases ``msg``'s own claim


async def cache_replied_album_siblings(adapter: Any, msg: Any, event: Any) -> None:
    """A reply can quote only one album item: attach the album's other remembered items and their caption."""
    reply_msg = getattr(msg, "reply_to_message", None)
    if reply_msg is None or not adapter._is_group_chat(msg):
        return
    chat_id = adapter._chat_id_str(msg)
    media_group_id = _memory(adapter).media_group_of(chat_id, reply_msg)
    if not media_group_id:
        return
    for sibling, _update_id in _memory(adapter).siblings(chat_id, media_group_id, getattr(reply_msg, "message_id", None)):
        caption = getattr(sibling, "caption", None)
        status, cached = await adapter._download_observed_media(sibling, "replied-to album item")
        if status == "ok":
            adapter._attach_cached(
                event, cached,
                f"[Same album as the replied-to message: {cached.kind} '{cached.display_name}' saved at: {cached.path}]",
                "[Telegram] Cached replied-to album %s at %s")
            if caption:
                event.text = adapter._append_observed_note(event.text, f"[Album caption on '{cached.display_name}']: {caption}")
        else:  # like the replied-to item: never let the agent answer as if the album were complete
            note = "[Another attachment of the replied-to album could not be cached.]"
            event.text = adapter._append_observed_note(event.text, f"{note} [Its caption]: {caption}" if caption else note)
