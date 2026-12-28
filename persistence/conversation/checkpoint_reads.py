"""Read receipts for checkpoint retirement, local to a single message repository."""
from __future__ import annotations

from weakref import WeakValueDictionary

from session_rules.checkpoints import has_compaction_checkpoint


class _Items(list):
    # Only weak-reference support, no metadata on the history or its wire projection.
    __slots__ = ("__weakref__",)


class CheckpointReads:
    """Track the exact list instance, not its value: a later equal read cannot upgrade an old one.

    The repository retains no replay data. Copying/serializing the list loses the receipt,
    which is safe: the turn can still retry in memory but cannot retire anything on disk.
    """

    def __init__(self):
        self._reads = WeakValueDictionary()

    def remember(self, session_id, generation, messages):
        for row in messages:
            items = row.get("codex_reasoning_items")
            uid = row.get("message_uid")
            if uid and has_compaction_checkpoint(items):
                live = _Items(items)
                self._reads[session_id, uid, generation, id(live)] = live
                row["codex_reasoning_items"] = live

    def matches(self, session_id, uid, generation, items):
        return isinstance(items, _Items) and self._reads.get((session_id, uid, generation, id(items))) is items
