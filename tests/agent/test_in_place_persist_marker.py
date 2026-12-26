"""Regression test for #98450: in-place batch compaction commit must stamp
_DB_PERSISTED_MARKER on the committed dicts.

``compress()`` returns marker-swept COPIES (``_strip_persistence_markers``,
#57491 — the sweep protects the ROTATION flush to a child session). The
in-place branch commits those copies durably via
the store's ``messages.compact()`` and hands the SAME dict instances back
as the live message list. Without a post-commit stamp, the next
``_persist_session`` → ``_flush_messages_to_session_db_unlocked`` walk sees
every compacted row as unpersisted and re-INSERTs the whole post-compaction
transcript — the live set doubles on every compaction (production:
~58K → ~512K tokens in two hours).

The healthy sibling ``ContextCompressor._sync_micro_compact_to_db`` already
stamps after its ``archive_and_compact`` call; both now share
``stamp_db_persisted_markers``. The batch commit itself is covered by
``test_in_place_commit_rollback.py``; this file keeps the micro-compaction sibling.
"""

import tempfile
from pathlib import Path

import pytest

from persistence_assembly import open_persistence, profile_scope
from tests.fixtures.storage_holder import raw_holder
from tests.fixtures.storage_seed import seed_messages, seed_session


def _seed(db, sid, n=8):
    seed_session(db, sid, "cli", model="test/model")
    for i in range(n):
        seed_messages(db, sid, {
            "role": "user" if i % 2 == 0 else "assistant",
            "content": f"seed msg {i}",
        })


def _row_counts(db, sid):
    with raw_holder(db)._read_ctx() as conn:
        total = conn.execute(
            "SELECT COUNT(*) FROM messages WHERE session_id = ?", (sid,)
        ).fetchone()[0]
        active = conn.execute(
            "SELECT COUNT(*) FROM messages WHERE session_id = ? AND active = 1", (sid,)
        ).fetchone()[0]
    return total, active


class TestInPlaceCommitPersistMarker:

    def test_stamp_helper_shared_by_micro_compact_sync(self):
        """The micro-compaction sync fulfils the same post-commit contract
        via the shared helper (class-of-bug guard, not a change detector:
        asserts the behavioral outcome — dicts stamped after a successful
        archive_and_compact — for the sibling call path)."""
        from agent.context_compressor import (
            ContextCompressor,
            _DB_PERSISTED_MARKER,
        )

        with tempfile.TemporaryDirectory() as tmp, open_persistence(profile_scope(home=Path(tmp))) as db:
            sid = "20260830_120001_micro0"
            _seed(db, sid, n=4)
            compressor = ContextCompressor.__new__(ContextCompressor)
            compressor._session_db = compressor._persistence = db
            compressor._session_id = sid
            compacted = [
                {"role": "user", "content": "u"},
                {"role": "assistant", "content": "micro summary"},
            ]
            compressor._sync_micro_compact_to_db(compacted)
            # Precondition: the commit really happened.
            total, active = _row_counts(db, sid)
            assert active == 2 and total == 6
            for msg in compacted:
                assert msg.get(_DB_PERSISTED_MARKER) is True


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
