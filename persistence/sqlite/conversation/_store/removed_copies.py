"""Which rows a removed row stands for by content, where no ``message_uid`` links the copies.

A rotation written before the uid was carried stored the parent's tail in the child under new uids. Taking such a
copy back must also hide the parent's row, and only the display digest (role, content, timestamp, tool columns)
links the two. Equal rows with different uids inside ONE segment are different messages, so the link pairs the nth
equal message of one segment with the nth of another, never two of the same segment.
"""

from __future__ import annotations

from itertools import count
from typing import Any


class DigestCopies:
    """The digest identities of a display read's rows, fed in ``id`` order. *removed* is the read's record of
    each identity's newest copy (True: removed)."""

    def __init__(self, removed: dict[Any, bool]) -> None:
        self.removed = removed
        self.numbers: dict[bytes, dict[str, int]] = {}  # digest -> uid -> which equal message it is
        self.taken: dict[tuple[Any, bytes], set[int]] = {}

    def __call__(self, digest: bytes, segment: Any, uid: Any, gone: bool) -> list[Any]:
        """The identities the row is matched by. A row without a uid cannot be told from any equal row, so it
        matches by the bare digest, and its removal hides equal rows until a newer visible one."""
        self.removed[digest] = gone
        unidentified = ("no-uid", digest)
        if not uid:
            return [digest, unidentified]
        numbers = self.numbers.setdefault(digest, {})
        taken = self.taken.setdefault((segment, digest), set())
        if uid not in numbers:
            numbers[uid] = next(n for n in count() if n not in taken)
        taken.add(numbers[uid])
        nth = ("nth", digest, numbers[uid])
        return [nth] if gone else [nth, unidentified]
