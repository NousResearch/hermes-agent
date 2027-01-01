"""Skip re-reading files that held no work the last time they were read and have not moved since."""
from __future__ import annotations

import os
import sys
import time
from collections.abc import Callable, Hashable, Iterable

from utils.files import file_signature, mtime_is_racy

# A move the file's stat cannot show (a coarse or lying filesystem clock) is still found this late.
RECHECK_SECONDS = 60.0
# Windows promises a file's write time only once every handle writing it has closed, and a live store stays open:
# nothing is remembered there, so every poll reads.
_STAT_SHOWS_OPEN_WRITES = sys.platform != "win32"


class UnchangedEmpty:
    """Remembers "nothing here" per key, for pollers that ask the same files every few seconds.

    Only a completed read that found nothing is remembered: work, a raising read, a missing first file and a file
    written within the racy window are all read again next time."""

    def __init__(self) -> None:
        self._seen: dict[Hashable, tuple[tuple, float]] = {}

    def has_work(self, key: Hashable, files: Iterable[str | os.PathLike[str]], read: Callable[[], bool]) -> bool:
        """``read()``, or False without calling it while ``files`` are as they were before its last False."""
        # Stat before the read: a write landing between the two differs from the remembered signature.
        signature, settled = _signature(files)
        known = self._seen.get(key)
        if known is not None and known[0] == signature and time.monotonic() - known[1] < RECHECK_SECONDS:
            return False
        self._seen.pop(key, None)
        if read():
            return True
        if settled and _STAT_SHOWS_OPEN_WRITES:
            self._seen[key] = (signature, time.monotonic())
        return False


def _signature(files: Iterable[str | os.PathLike[str]]) -> tuple[tuple, bool]:
    """Every file's change key (None: absent) and whether they can be trusted as unchanged later."""
    stats: list[os.stat_result | None] = []
    for path in files:
        try:
            stats.append(os.stat(path))
        except OSError:
            stats.append(None)
    settled = bool(stats) and stats[0] is not None and not any(st and mtime_is_racy(st.st_mtime_ns) for st in stats)
    return tuple(st and file_signature(st) for st in stats), settled
