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
# Keep one noisy chat from consuming the entire cross-chat quote index.
_MAX_ENTRIES_PER_CHAT = 200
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


def _directory_index_mode(directory: os.stat_result) -> int:
    """Owner-only, because the index holds message text, but readable to every account that can write to
    *directory*: they all merge into one index (a shared HERMES_HOME, such as the NixOS module's), and an account
    that cannot read it starts from an empty one, so its next write would drop all earlier entries."""
    if directory.st_mode & (everyone := stat.S_IWOTH | stat.S_IXOTH) == everyone:
        return 0o644
    return 0o640 if directory.st_mode & (group := stat.S_IWGRP | stat.S_IXGRP) == group else 0o600


def _hand_over_index(path: str, directory: os.stat_result, mode: int) -> bool:
    """Root (``docker exec``, a root crontab) gives a new or root-owned index to the gateway's account: the owner of
    the state directory, or of HERMES_HOME when root made that directory too. False when the file stays or becomes
    root's (a link, no CAP_CHOWN) although the gateway may be another account."""
    state_dir = os.path.dirname(path)
    gateway = os.stat(state_dir)
    if gateway.st_uid == 0 and (gateway.st_gid == 0 or mode == 0o600):
        gateway = os.stat(os.path.dirname(state_dir))
    with suppress(OSError):
        # 0666: what is left at the process umask if the handover fails. The file is still empty here.
        fd = os.open(path, os.O_RDONLY | os.O_CREAT | os.O_NOFOLLOW, 0o666)
        try:
            index = os.fstat(fd)
            if index.st_uid == 0 and index.st_nlink == 1:  # never re-own a file that also lives elsewhere
                os.fchown(fd, gateway.st_uid, directory.st_gid if mode == 0o640 else gateway.st_gid)
        finally:
            os.close(fd)
    try:
        fd = os.open(path, os.O_RDONLY)
    except OSError:  # a link to a file that is not there yet
        return False
    try:
        index = os.fstat(fd)
        if index.st_uid == 0:
            return gateway.st_uid == 0 and not os.path.islink(path)
        os.fchown(fd, index.st_uid, index.st_gid)  # the write replaces the file and has to put this owner back
        return True
    except OSError:
        return False
    finally:
        os.close(fd)


def claim_index_mode(path: str) -> int:
    """The mode the index at *path* gets, after root handed it to the gateway's account. ``0644`` when that fails:
    the gateway would read a narrowed file of root's as empty and drop its entries."""
    directory = os.stat(os.path.dirname(os.path.realpath(path)))
    mode = _directory_index_mode(directory)
    if mode == 0o644:
        return mode
    root = getattr(os, "geteuid", lambda: 1)() == 0
    if root and not _hand_over_index(path, directory, mode):
        return 0o644
    if mode == 0o640:
        # Group read only helps the other accounts when the file has the directory's group. A write keeps the group
        # of an existing index; a new file gets the writer's own group, or the directory's under setgid.
        inherits = root or directory.st_mode & stat.S_ISGID or os.getegid() == directory.st_gid  # windows-footgun: ok -- folders are 0777 there
        if not inherits or (os.path.exists(path) and os.stat(path).st_gid != directory.st_gid):
            return 0o644
    return mode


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
            chat_prefix = f"{chat_id}:"
            chat_entries = [
                (k, value) for k, value in data.items() if k.startswith(chat_prefix)
            ]
            if len(chat_entries) > _MAX_ENTRIES_PER_CHAT:
                for k, _ in sorted(chat_entries, key=lambda kv: kv[1].get("ts", 0))[
                    : len(chat_entries) - _MAX_ENTRIES_PER_CHAT
                ]:
                    data.pop(k, None)
            if len(data) > _MAX_ENTRIES:  # trim oldest by timestamp
                for k, _ in sorted(data.items(), key=lambda kv: kv[1].get("ts", 0))[: len(data) - _MAX_ENTRIES]:
                    data.pop(k, None)
            # An explicit mode also narrows a file an older release wrote at umask.
            atomic_json_write(path, data, indent=None, mode=claim_index_mode(path))  # see _LOCK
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
