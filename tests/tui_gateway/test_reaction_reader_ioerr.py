"""Fault-inject the known mode=ro WAL transition error on the reaction SELECT only."""
import logging
import sqlite3
import tempfile
import unittest
from contextlib import nullcontext
from pathlib import Path

from unittest.mock import patch

from persistence.core.context import ProfileScope
from persistence.core.errors import TransientStoreError
from persistence.sqlite import SQLiteBackend, _holder
from persistence.sqlite.conversation._store.messages import append_message, set_message_reaction
from persistence.sqlite.conversation._store.sessions import create_session
from tui_gateway import methods_prompt


class ReactionReaderIOErr(unittest.TestCase):
    def setUp(self):
        tmp = self.enterContext(tempfile.TemporaryDirectory())
        scope = ProfileScope(Path(tmp), "synthetic")
        backend = SQLiteBackend({scope.hermes_home_key: scope.profile_dir / "state.db"})
        self.addCleanup(backend.close)
        self.store = backend.open(scope)
        self.db = self.store.holder()
        if not self.db._wal_active:
            self.skipTest("needs the real WAL read pool")
        self.sid = create_session(self.db, "reaction-reader-ioerr", "test")
        self.row_id = append_message(self.db, self.sid, "assistant", "an earlier answer")
        set_message_reaction(self.db, self.sid, self.row_id, "👍")

    def fault_on_reaction_select(self, failures):
        attempts = []
        real_connect = _holder._connect_tracked_db

        class FlakyReader(sqlite3.Connection):
            def execute(self, sql, *args, **kwargs):
                if sql.startswith("SELECT id, display_metadata FROM messages ") and "json_extract" in sql:
                    attempts.append(self)
                    if len(attempts) <= failures:
                        raise sqlite3.OperationalError("disk I/O error")
                return super().execute(sql, *args, **kwargs)

        def connect(path, *args, **kwargs):
            if str(path).startswith("file:") and "mode=ro" in str(path):
                kwargs["factory"] = FlakyReader
            return real_connect(path, *args, **kwargs)

        while self.db._evict_one_idle_read_conn():
            pass
        self.enterContext(patch.object(_holder, "_connect_tracked_db", side_effect=connect))
        return attempts

    def is_seen(self):
        return bool(self.db._read_one(
            "SELECT json_extract(display_metadata, '$.reactions[0].seen') FROM messages WHERE id = ?",
            (self.row_id,),
        )[0])

    def test_single_ioerr_still_announces_on_this_turn_once(self):
        attempts = self.fault_on_reaction_select(failures=1)
        with patch.multiple(
            methods_prompt,
            _load_cfg=lambda: {"display": {"message_reactions": True}},
            _session_db=lambda session: nullcontext(self.store),
            _persistence_for=nullcontext,
            logger=logging.getLogger("reaction-reader-ioerr-test"),
            create=True,
        ):
            note = methods_prompt._pending_reaction_notes({"session_key": self.sid})
            self.assertTrue(attempts, "did not reach the pooled reaction SELECT")
            self.assertEqual(
                (note, self.is_seen()),
                ('[The user reacted 👍 to your message: "an earlier answer"]', True),
            )
            self.assertEqual(len(attempts), 2)
            self.assertIs(attempts[0], attempts[1])
            writes = self.db._write_count
            self.assertEqual(methods_prompt._pending_reaction_notes({"session_key": self.sid}), "")
            self.assertEqual(self.db._write_count, writes)

    def test_persistent_ioerr_exhausts_budget_without_starting_claim(self):
        budget = _holder._READ_ONLY_IOERR_RETRY_ATTEMPTS + 1
        attempts = self.fault_on_reaction_select(failures=budget + 1)
        writes = self.db._write_count
        with self.assertRaisesRegex(TransientStoreError, "disk I/O error"):
            self.store.messages.take_unseen_reactions(self.sid)
        self.assertEqual(len(attempts), budget)
        self.assertTrue(all(conn is attempts[0] for conn in attempts))
        self.assertEqual(self.db._write_count, writes)
        self.assertFalse(self.is_seen())
        self.assertFalse(self.db._db_corrupt)


if __name__ == "__main__":
    unittest.main()
