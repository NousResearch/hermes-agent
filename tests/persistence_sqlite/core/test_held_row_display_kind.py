"""W1 cycle 1e: held-row display-kind exclusion from model-restore reads.

A desktop-intake-screen hold stops the turn AFTER its submit-time user row
was persisted. Unmarked, that row rides into every later turn's model
context through the transcript (caught live 19 Nov: two held rows were
ingested by the following turn). ``HELD_ROW_DISPLAY_KIND`` marks such rows:
every model-restore read skips them, display views and explicit
``include_held`` opt-ins keep them so the UI still shows the send with its
failed bubble.

Ported to the persistence store API (upstream moved the transcript layer
from the SessionDB mixins into ``persistence/sqlite``): the same behaviours,
exercised through ``store.messages``.
"""

import tempfile
import unittest
from pathlib import Path

import persistence_assembly
from persistence.conversation.messages import (
    ConversationRequest, NewMessage, TranscriptView)
from persistence.conversation.sessions import NewSession
from persistence.sqlite.conversation._store.messages import HELD_ROW_DISPLAY_KIND


class TestHeldRowExclusion(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.store = persistence_assembly.open_persistence(
            persistence_assembly.profile_scope(home=self.tmp))
        self.addCleanup(self._close)
        self.store.sessions.create(NewSession(session_id="s", source="cli"))

    def _close(self):
        try:
            self.store.close()
        except Exception:
            pass

    def _seed(self):
        first = self.store.messages.append("s", NewMessage(role="user", content="before"))
        held = self.store.messages.append("s", NewMessage(role="user", content="held attack"))
        after = self.store.messages.append("s", NewMessage(role="user", content="after hold"))
        reply = self.store.messages.append("s", NewMessage(role="assistant", content="ok"))
        return first, held, after, reply

    def _contents(self, messages):
        return [m.content for m in messages]

    def test_model_restore_skips_held_rows_display_keeps_them(self):
        _, held, _, _ = self._seed()
        self.assertEqual(
            self.store.messages.set_message_display_kind(
                "s", held, HELD_ROW_DISPLAY_KIND), 1)
        model_rows = self.store.messages.read_conversation("s")
        contents = self._contents(model_rows)
        self.assertIn("before", contents)
        self.assertIn("after hold", contents)
        self.assertIn("ok", contents)
        self.assertNotIn("held attack", contents)
        # Display views keep the held row for the UI.
        display_rows = self.store.messages.read_conversation(
            "s", ConversationRequest(view=TranscriptView.DISPLAY))
        display_contents = self._contents(display_rows)
        self.assertIn("held attack", display_contents)
        self.assertIn("after hold", display_contents)

    def test_repair_alternation_restore_also_skips_held_rows(self):
        _, held, _, _ = self._seed()
        self.store.messages.set_message_display_kind(
            "s", held, HELD_ROW_DISPLAY_KIND)
        rows = self.store.messages.read_conversation(
            "s", ConversationRequest(repair_alternation=True))
        contents = self._contents(rows)
        self.assertNotIn("held attack", contents)
        self.assertFalse(any("held attack" in str(c) for c in contents))
        # The two remaining user rows glue under repair_alternation when the
        # seed puts them adjacent (pre-existing behaviour); in real transcripts
        # every user row follows an assistant reply, so this is seed-only.
        self.assertTrue(any("after hold" in str(c) for c in contents))

    def test_other_display_kinds_unaffected(self):
        _, held, _, _ = self._seed()
        self.store.messages.set_message_display_kind("s", held, "steer")
        rows = self.store.messages.read_conversation("s")
        contents = self._contents(rows)
        self.assertIn("held attack", contents)  # only the HELD kind is skipped

    def test_read_resume_projections_model_excludes_display_keeps(self):
        # Round-1 F1: the cold-resume loader must not hydrate held text into
        # model_history (it feeds conversation_history on restart).
        _, held, _, _ = self._seed()
        self.store.messages.set_message_display_kind(
            "s", held, HELD_ROW_DISPLAY_KIND)
        resume = self.store.messages.read_resume_conversations("s")
        model_contents = [str(m.content) for m in resume.model]
        display_contents = [str(m.content) for m in resume.display]
        self.assertFalse(any("held attack" in c for c in model_contents))
        self.assertTrue(any("held attack" in c for c in display_contents))

    def test_include_held_optin_restores_row(self):
        # Round-1 F3: display-side surfaces (session.history RPC, rewind
        # picker, trace export) opt in and still see the held send.
        _, held, _, _ = self._seed()
        self.store.messages.set_message_display_kind(
            "s", held, HELD_ROW_DISPLAY_KIND)
        rows = self.store.messages.read_conversation(
            "s", ConversationRequest(include_held=True))
        self.assertIn("held attack", self._contents(rows))
        rows = self.store.messages.read_conversation("s")
        self.assertNotIn("held attack", self._contents(rows))

    def test_setter_guards(self):
        _, held, _, _ = self._seed()
        self.assertEqual(self.store.messages.set_message_display_kind("", held, "x"), 0)
        self.assertEqual(self.store.messages.set_message_display_kind("s", 0, "x"), 0)
        self.assertEqual(
            self.store.messages.set_message_display_kind("s", True, "x"), 0)
        self.assertEqual(
            self.store.messages.set_message_display_kind("s", held, "   "), 0)
        self.assertEqual(
            self.store.messages.set_message_display_kind("other", held, "x"), 0)
        # idempotent restamp
        self.assertEqual(
            self.store.messages.set_message_display_kind(
                "s", held, HELD_ROW_DISPLAY_KIND), 1)


if __name__ == "__main__":
    unittest.main()
