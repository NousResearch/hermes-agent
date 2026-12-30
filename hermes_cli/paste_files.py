"""Collapsed pastes (``<home>/pastes/paste_<n>_<time>.txt``) are kept for seven days.

A large paste is saved there so the input line can show a placeholder; the classic CLI reads the file
back at Enter. Nothing removed the files afterwards, so a pasted log or key stayed on disk for good,
also after its session was deleted. Seven days and not hours: the placeholder of a message that has
not been sent yet still needs its file. A saved /loop or /goal keeps the placeholder and reads the file
at every run, so its file stays until the loop or goal is cleared. ``pending.json`` (``hermes debug share``) shares the folder
and has its own expiry in ``hermes_cli.debug``.
"""

from __future__ import annotations

import contextlib
import json
import logging
import os
import time
from pathlib import Path

logger = logging.getLogger(__name__)

PASTE_MAX_AGE_SECONDS = 7 * 24 * 3600
# ``state_meta`` rows that hold a prompt to send again: /loop, /goal and a heartbeat saved before /loop replaced it.
_SAVED_PROMPT_PREFIXES = ("loop:", "goal:", "heartbeat:")


def _is_cleared(row: str) -> bool:
    """A cleared loop or goal is kept for audit only; paused and done ones can be resumed."""
    try:
        return json.loads(row).get("status") == "cleared"
    except (AttributeError, ValueError):  # unreadable: treat it as in use
        return False


def _saved_prompts(home: Path) -> str | None:
    """The raw rows of ``home``'s saved loops and goals as one text; None when its store cannot be read."""
    from persistence.core.errors import STORE_FAILURES
    from persistence_assembly import open_persistence_reader, profile_scope, store_location

    try:
        location = store_location(profile_scope(home=home))
        if location is not None:
            try:
                location.lstat()  # not exists(): it also answers False for a store that is there but out of reach
            except FileNotFoundError:
                return ""
        # No wait for a busy store: ``paste.collapse`` runs this on the RPC reader, and the next pass retries.
        with open_persistence_reader(home, patience_s=0, record_init_error=False) as store:
            rows = [entry.value for prefix in _SAVED_PROMPT_PREFIXES for entry in store.state_meta.list_prefix(prefix)]
    except (*STORE_FAILURES, OSError, RuntimeError, ValueError):
        logger.debug("Session store under %s unreadable; keeping its old paste files", home, exc_info=True)
        return None
    return "\n".join(row for row in rows if row and not _is_cleared(row))


def remove_old_paste_files(home: Path) -> int:
    """Delete the regular ``paste_*.txt`` files older than seven days in ``home``'s paste folder,
    except those a saved loop or goal still names, and return how many went. Links are not followed: a linked folder is left alone, a linked file skipped."""
    folder = Path(home) / "pastes"
    cutoff = time.time() - PASTE_MAX_AGE_SECONDS
    old: list[os.DirEntry[str]] = []
    removed = 0
    try:
        if folder.is_symlink():
            return 0
        with os.scandir(folder) as entries:
            for entry in entries:
                if not (entry.name.startswith("paste_") and entry.name.endswith(".txt")):
                    continue
                with contextlib.suppress(OSError):  # gone meanwhile, or not ours to delete: the next pass retries
                    if entry.is_file(follow_symlinks=False) and entry.stat(follow_symlinks=False).st_mtime < cutoff:
                        old.append(entry)
    except OSError:  # no paste folder: nothing was ever collapsed in this home
        return 0
    saved = _saved_prompts(Path(home)) if old else None
    if saved is None:
        return 0
    for entry in old:
        if entry.name not in saved:
            with contextlib.suppress(OSError):
                os.unlink(entry.path)
                removed += 1
    if removed:
        logger.info("Removed %d collapsed paste file(s) older than 7 days from %s", removed, folder)
    return removed
