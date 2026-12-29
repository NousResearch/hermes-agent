"""Collapsed pastes (``<home>/pastes/paste_<n>_<time>.txt``) are kept for seven days.

A large paste is saved there so the input line can show a placeholder; the classic CLI reads the file
back at Enter. Nothing removed the files afterwards, so a pasted log or key stayed on disk for good,
also after its session was deleted. Seven days and not hours: the placeholder of a message that has
not been sent yet still needs its file. ``pending.json`` (``hermes debug share``) shares the folder
and has its own expiry in ``hermes_cli.debug``.
"""

from __future__ import annotations

import contextlib
import logging
import os
import time
from pathlib import Path

logger = logging.getLogger(__name__)

PASTE_MAX_AGE_SECONDS = 7 * 24 * 3600


def remove_old_paste_files(home: Path) -> int:
    """Delete the regular ``paste_*.txt`` files older than seven days in ``home``'s paste folder and
    return how many went. Links are not followed: a linked folder is left alone, a linked file skipped."""
    folder = Path(home) / "pastes"
    cutoff = time.time() - PASTE_MAX_AGE_SECONDS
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
                        os.unlink(entry.path)
                        removed += 1
    except OSError:  # no paste folder: nothing was ever collapsed in this home
        return 0
    if removed:
        logger.info("Removed %d collapsed paste file(s) older than 7 days from %s", removed, folder)
    return removed
