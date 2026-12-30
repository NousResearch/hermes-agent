"""The forward migration fills the rowid ``turns`` table in admission order.

``step_turns`` inserts the legacy admissions ``ORDER BY seq`` (legacy's store-wide admission order), so a migrated
store's rowid order, which an unordered read of ``turns`` follows, is admission order, as on a store written live.
"""

from __future__ import annotations

import sqlite3
from contextlib import closing


def test_turns_take_their_rowids_in_legacy_admission_order(migrated):
    backup, layout = migrated
    with closing(sqlite3.connect(layout.staged("state.db"))) as v2, closing(sqlite3.connect(backup)) as legacy:
        filled = [row[0] for row in v2.execute("SELECT id FROM turns ORDER BY rowid")]
        admitted = [row[0] for row in legacy.execute("SELECT admission_id FROM session_admissions ORDER BY seq")]
    carried = set(filled)
    assert len(filled) > 2 and filled == [a for a in admitted if a in carried]
    assert filled != sorted(filled)              # the fixture's ids are not in admission order, so the test can fail
