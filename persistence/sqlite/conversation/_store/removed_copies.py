"""Which rows a removed row stands for by content, where no ``message_uid`` links the copies.

A rotation written before the uid was carried stored the parent's tail in the child under new uids. Taking such a
copy back must also hide the parent's row, and only the display digest (role, content, timestamp, tool columns)
links the two. Equal rows with different uids inside ONE segment are different messages, so the link pairs the nth
equal message of one segment with the nth of another, never two of the same segment.
"""

from __future__ import annotations

from typing import Any


class DigestCopies:
    """The digest identities of a display read's rows, fed in ``id`` order. *removed* is the read's record of
    each identity's newest copy (True: removed)."""

    def __init__(self, removed: dict[Any, bool]) -> None:
        self.removed = removed
        self.segments: dict[str, set[Any]] = {}
        self.numbers: dict[bytes, dict[str, int]] = {}  # digest -> uid -> which equal message it is
        self.taken: dict[tuple[Any, bytes], set[int]] = {}
        # (digest, segments) -> no number below this is free in all of them. Numbers are never released, so the
        # search resumes here: restarting at zero made N equal messages cost N squared.
        self.next_free: dict[tuple[bytes, frozenset[Any]], int] = {}

    def reserve_carried(self, rows, key, timestamps) -> None:
        # A carried uid has priority over a same-second lookalike appearing earlier in the child.
        self.segments = {}
        for row in rows:
            if row["message_uid"] and row["timestamp"] in timestamps:
                self.segments.setdefault(row["message_uid"], set()).add(key(row)[0])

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
            destinations = frozenset(self.segments.get(uid, (segment,)))
            reserved = [self.taken.setdefault((s, digest), set()) for s in destinations]
            number = self.next_free.get((digest, destinations), 0)
            while any(number in numbers_taken for numbers_taken in reserved):
                number += 1
            for numbers_taken in reserved:
                numbers_taken.add(number)
            numbers[uid], self.next_free[digest, destinations] = number, number + 1
        taken.add(numbers[uid])
        nth = ("nth", digest, numbers[uid])
        return [nth] if gone else [nth, unidentified]
