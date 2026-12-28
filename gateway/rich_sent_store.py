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
import stat
import threading
import time
from contextlib import suppress
from pathlib import Path
from typing import Optional
from utils import atomic_json_write, read_json_or_empty

INDEX_FILENAME = "rich_sent_index.json"
_MAX_ENTRIES = 1000
_MAX_TEXT_CHARS = 2000
# ``atomic_json_write`` makes each WRITE atomic, not the load/merge/save triple.
# ``record_async`` runs ``_update`` on worker threads, so two concurrent callers
# (two inbound WhatsApp-Cloud messages, a Telegram send racing an edit) would
# otherwise each load the same pre-state and the later ``os.replace`` drops the
# other key.
_LOCK = threading.Lock()


def _store_path() -> str:
    from hermes_constants import get_hermes_home  # honors the active profile override
    return os.path.join(str(get_hermes_home()), "state", INDEX_FILENAME)


def index_mode(directory: str | Path) -> int:
    """Owner-only, because the index holds message text; ``0640`` in a setgid, group-writable *directory*,
    where several accounts merge into one index (the NixOS module's shared HERMES_HOME). There ``0600``
    would read as empty to every other account, whose next write would then drop all earlier entries."""
    shared = stat.S_ISGID | stat.S_IWGRP | stat.S_IXGRP
    return 0o640 if os.stat(directory).st_mode & shared == shared else 0o600


def hand_index_to_gateway_account(path: str) -> None:
    """When root writes (``docker exec``, a root crontab), give the index to the account that owns the state
    directory, or HERMES_HOME when root made that directory too (a group-shared one keeps its group, which
    can read the index): the gateway cannot read a root-owned ``0600`` file and would start over from an
    empty index. ``atomic_json_write`` keeps this owner."""
    if getattr(os, "geteuid", lambda: 1)() != 0:
        return
    state_dir = os.path.dirname(path)
    owner = os.stat(state_dir)
    if owner.st_uid == 0 and index_mode(state_dir) == 0o600:
        owner = os.stat(os.path.dirname(state_dir))
    with suppress(OSError):  # no CAP_CHOWN, or the index is a symlink: still record the message
        fd = os.open(path, os.O_RDONLY | os.O_CREAT | os.O_NOFOLLOW, 0o600)
        try:
            if os.fstat(fd).st_nlink == 1:  # never re-own a file that also lives elsewhere
                os.fchown(fd, owner.st_uid, owner.st_gid)
        finally:
            os.close(fd)


def _update(chat_id, message_id, fields: dict) -> bool:
    """Merge ``fields`` into the ``(chat_id, message_id)`` entry; False (nothing raised) on any failure."""
    path = _store_path()
    with _LOCK:
        try:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            data = read_json_or_empty(path)
            key = f"{chat_id}:{message_id}"
            entry = data.get(key)
            entry = entry if isinstance(entry, dict) else {}
            data[key] = {**entry, **fields, "ts": int(time.time())}
            if len(data) > _MAX_ENTRIES:  # trim oldest by timestamp
                for k, _ in sorted(data.items(), key=lambda kv: kv[1].get("ts", 0))[: len(data) - _MAX_ENTRIES]:
                    data.pop(k, None)
            hand_index_to_gateway_account(path)
            # An explicit mode also narrows a file an older release wrote at umask.
            atomic_json_write(path, data, indent=None, mode=index_mode(os.path.dirname(path)))  # see _LOCK
        except Exception:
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


def _entry(chat_id, message_id) -> dict:
    if message_id is None or chat_id is None:
        return {}
    entry = read_json_or_empty(_store_path()).get(f"{chat_id}:{message_id}")
    return entry if isinstance(entry, dict) else {}


def lookup(chat_id, message_id) -> Optional[str]:
    """Return stored text for ``(chat_id, message_id)`` or ``None``."""
    return _entry(chat_id, message_id).get("t") or None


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
