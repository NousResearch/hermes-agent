"""Keeps a dashboard read from returning a save that is only partly written.

Some saves take more than one file write: two keys of one tool, a memory provider's settings and then
its activation, a skill edit that its security scan may undo. Reads do not take ``_SKILLS_PROFILE_LOCK``,
whose holders can be slow (a backend probe), so those saves and the reads that could show their middle
state meet here instead: reads run together, and a save runs with no read in progress.

A module of its own, not a name in ``_common`` or ``web_server_profiles``: a gateway updated in place may
still hold the older copy of those.
"""
from __future__ import annotations

import threading
from collections.abc import Iterator
from contextlib import contextmanager


class SaveGate:
    """Shared for reads, exclusive for saves. Waits block, so enter it on worker threads only. Not
    reentrant: never enter it from inside itself. Take it after ``_SKILLS_PROFILE_LOCK`` and before
    ``CONFIG_MUTATION_LOCK``, and hold a read only around the disk read, never a probe or a scope entry."""

    def __init__(self) -> None:
        self._changed = threading.Condition()
        self._saving = False
        self._reads = 0

    @contextmanager
    def save(self) -> Iterator[None]:
        with self._changed:
            self._changed.wait_for(lambda: not self._saving)
            self._saving = True  # before the reads drain, so new ones cannot starve this save
            self._changed.wait_for(lambda: not self._reads)
        try:
            yield
        finally:
            with self._changed:
                self._saving = False
                self._changed.notify_all()

    @contextmanager
    def read(self) -> Iterator[None]:
        with self._changed:
            self._changed.wait_for(lambda: not self._saving)
            self._reads += 1
        try:
            yield
        finally:
            with self._changed:
                self._reads -= 1
                self._changed.notify_all()


SAVE_GATE = SaveGate()
