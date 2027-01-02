"""The Library's extracted items, one small file per chat in the owning profile's ``cache/library_items``.

A client reads a transcript once, extracts the images, files and links the agent made, and leaves that list
here, so the next client of the same profile lists them without reading the transcript. An entry holds item
metadata only, never message text, and answers only for the transcript revision it was read at. A lost or
unreadable entry costs one transcript read.
"""

from __future__ import annotations

import hashlib
import logging
import os
from pathlib import Path
from typing import Any, Iterable, Optional

from hermes_constants import mkdir_under_hermes_home
from utils import atomic_json_write, read_json_or_empty

_log = logging.getLogger(__name__)

#: Most chats one profile keeps; the ones written longest ago go first.
MAX_ENTRIES = 500


def _directory(home: Path) -> Path:
    return Path(home) / "cache" / "library_items"


def _entry_path(home: Path, session_id: str) -> Path:
    return _directory(home) / f"{hashlib.sha256(session_id.encode('utf-8', 'surrogatepass')).hexdigest()}.json"


def read_entry(home: Path, session_id: str, *, version: int, revision: str) -> Optional[dict[str, Any]]:
    """The chat's entry, or None unless *version*'s extractor read it at exactly *revision*."""
    entry = read_json_or_empty(_entry_path(home, session_id))
    current = entry.get("version") == version and entry.get("revision") == revision
    return entry if current and isinstance(entry.get("items"), list) else None


def write_entry(home: Path, session_id: str, entry: dict[str, Any]) -> None:
    """Replace the chat's entry (0600, atomically). Raises ``OSError``; the caller decides what a loss means."""
    path = _entry_path(home, session_id)
    mkdir_under_hermes_home(path.parent)
    atomic_json_write(path, entry, indent=None, mode=0o600)
    _drop_oldest(path.parent)


def _drop_oldest(directory: Path) -> None:
    with os.scandir(directory) as found:
        names = [item.path for item in found if item.name.endswith(".json")]
    if len(names) <= MAX_ENTRIES:
        return
    ages = []
    for name in names:
        try:
            ages.append((os.stat(name).st_mtime, name))
        except OSError:
            continue  # another writer dropped it
    for _age, name in sorted(ages)[:len(ages) - MAX_ENTRIES]:
        Path(name).unlink(missing_ok=True)


def remove_entries(home: Path, session_ids: Iterable[str]) -> None:
    """Forget deleted chats. Never raises: a file that will not go must not block the delete's other clean-up."""
    for session_id in session_ids:
        try:
            _entry_path(home, session_id).unlink(missing_ok=True)
        except OSError:
            _log.warning("could not remove the Library entry of a deleted chat", exc_info=True)
