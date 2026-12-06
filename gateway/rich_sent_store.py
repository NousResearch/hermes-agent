"""Local index of what we've sent (and, for WhatsApp, received) keyed by ``(chat_id, message_id)``.

Telegram does NOT echo a rich message's content back in ``reply_to_message`` (``.text``/``.caption``
empty, ``.api_kwargs`` None), and WhatsApp quotes carry only the quoted message's id (Cloud API) or a
thumbnail stub (Baileys) — never the original bytes. So a reply to something we sent arrives with no
quotable text and no way to re-fetch a quoted attachment. We remember ``message_id -> text`` and
``message_id -> [(local_path, mime)]`` at send/receive time and look them up by ``reply_to_id`` on
inbound. Best-effort and dependency-free: every operation swallows errors and degrades to a no-op /
``None`` / ``[]`` so it can never break a send or an inbound message.
"""

from __future__ import annotations

import asyncio
import os
import threading
import time
from pathlib import Path
from typing import Optional
from utils import atomic_json_write, read_json_or_empty

_MAX_ENTRIES = 1000
_MAX_TEXT_CHARS = 2000
_MAX_SPLIT_PART_CHARS = 32768
# Serialize worker threads as well as standalone sends racing the gateway.
_LOCK = threading.Lock()


def _store_path() -> str:
    from hermes_constants import get_hermes_home  # honors the active profile override
    return os.path.join(str(get_hermes_home()), "state", "rich_sent_index.json")


def _update(chat_id, message_id, fields: dict) -> bool:
    """Merge ``fields`` into the ``(chat_id, message_id)`` entry; False (nothing raised) on any failure."""
    return _update_entries({f"{chat_id}:{message_id}": fields})


def _update_entries(updates: dict[str, dict]) -> bool:
    from hermes_cli.active_sessions import _FileLock

    path = _store_path()
    try:
        with _LOCK, _FileLock(Path(f"{path}.lock"), timeout=1):
            data = read_json_or_empty(path)
            now = time.time()
            for key, fields in updates.items():
                entry = _get_entry(data, key)
                data[key] = {**entry, **fields, "ts": now}
            if len(data) > _MAX_ENTRIES:  # trim oldest by timestamp
                for k in sorted(data, key=lambda key: _get_entry(data, key).get("ts", 0))[:len(data) - _MAX_ENTRIES]:
                    data.pop(k, None)
            atomic_json_write(path, data, indent=None)  # see _LOCK
    except (OSError, RuntimeError, ValueError, TypeError):
        return False
    return True


def record(chat_id, message_id, text: Optional[str]) -> bool:
    """Persist ``text`` for ``(chat_id, message_id)``. False when the write failed (never raises);
    True when it landed or there was nothing to record."""
    if not text or message_id is None or chat_id is None:
        return True
    return _update(chat_id, message_id, {"t": text[:_MAX_TEXT_CHARS]})


def record_media(chat_id, message_id, media: list[tuple[str, str]]) -> None:
    """Persist local attachment ``(path, mime)`` pairs for ``(chat_id, message_id)``."""
    if not media or message_id is None or chat_id is None:
        return
    _update(chat_id, message_id, {"m": [[str(p), str(mt or "")] for p, mt in media if p]})


async def record_async(chat_id, message_id, text: Optional[str]) -> bool:
    """``record`` for coroutine callers: the read-modify-write + ``os.replace``
    runs on a worker thread so the event loop is not stalled by the filesystem."""
    return await asyncio.to_thread(record, chat_id, message_id, text)


async def record_media_async(chat_id, message_id, media: list[tuple[str, str]]) -> None:
    """``record_media`` for coroutine callers; see ``record_async``."""
    await asyncio.to_thread(record_media, chat_id, message_id, media)


def _get_entry(data: dict, key: str) -> dict:
    entry = data.get(key)
    return entry if isinstance(entry, dict) else {}


def _entry(chat_id, message_id) -> dict:
    if message_id is None or chat_id is None:
        return {}
    return _get_entry(read_json_or_empty(_store_path()), f"{chat_id}:{message_id}")


def lookup(chat_id, message_id) -> Optional[str]:
    """Return stored text for ``(chat_id, message_id)`` or ``None``."""
    return _entry(chat_id, message_id).get("t") or None


async def record_split_part(
    scope: str, chat_id: str, message_id: str, text: str, prior_ids: list[str], total: int,
) -> bool:
    """Publish the acknowledged part and the ordered delivery in one index write."""
    ids = list(dict.fromkeys([*prior_ids, message_id]))
    root_id = ids[0]
    updates = {f"{scope}:{root_id}": {"split_ids": ids, "split_total": total}}
    updates.setdefault(f"{scope}:{message_id}", {}).update(
        split_root=root_id, split_text=text[:_MAX_SPLIT_PART_CHARS],
        split_truncated=len(text) > _MAX_SPLIT_PART_CHARS,
    )
    updates[f"{chat_id}:{message_id}"] = {"t": text[:_MAX_TEXT_CHARS]}
    return await asyncio.to_thread(_update_entries, updates)


def lookup_split(scope: str, message_id: str) -> Optional[str]:
    """Resolve an indexed split delivery using only confirmed, retained parts."""
    data = read_json_or_empty(_store_path())
    root_id = _get_entry(data, f"{scope}:{message_id}").get("split_root")
    if not isinstance(root_id, str):
        return None
    root = _get_entry(data, f"{scope}:{root_id}")
    ids = root.get("split_ids") or []
    if not isinstance(ids, list) or message_id not in ids:
        return None
    rows = [_get_entry(data, f"{scope}:{part_id}") for part_id in ids]
    retained = [row for row in rows if row.get("split_root") == root_id and isinstance(row.get("split_text"), str)]
    if not retained:
        return None
    text = "\n\n".join(row["split_text"] for row in retained)
    if len(retained) != root.get("split_total") or any(row.get("split_truncated") for row in retained):
        text += "\n\n[Incomplete split delivery. Some text is unavailable.]"
    return text


def record_marker(chat_id, message_ids, key: str, value: str) -> None:
    """Tag each of ``message_ids`` (one logical send split into several messages) with ``key=value``."""
    for message_id in dict.fromkeys(str(m) for m in message_ids if m is not None):
        _update(chat_id, message_id, {key: value})


def lookup_marker(chat_id, message_id, key: str) -> Optional[str]:
    """The ``key`` tag :func:`record_marker` stored for ``(chat_id, message_id)``, or ``None``."""
    value = _entry(chat_id, message_id).get(key)
    return value if isinstance(value, str) and value else None


def lookup_media(chat_id, message_id) -> list[tuple[str, str]]:
    """Return stored ``(path, mime)`` pairs whose file still exists (attachments may be temp files)."""
    pairs = _entry(chat_id, message_id).get("m") or []
    return [(p, mt) for p, mt in pairs if isinstance(p, str) and os.path.isfile(p)]
