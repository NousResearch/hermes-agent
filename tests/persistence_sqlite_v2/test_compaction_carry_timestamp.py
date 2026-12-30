"""One message, one uid: compaction never restamps a carried message, and the display shows each message once.

Ported from the protocol-level blocks of legacy's ``test_compaction_writes_each_message_once_by_uid`` in
``tests/persistence_sqlite/conversation_store/test_compaction_carry_timestamp.py`` (main 98451e19046, c428737fbc8,
89fb4849ebd). Its other blocks and ``test_every_read_shows_each_uid_once_at_its_first_slot`` forge legacy row states
(``active``/``compacted`` flags, display slots, a dropped uid index) with SQL on legacy's ``messages`` table, which
v2's append-only log cannot hold.
"""

from __future__ import annotations

from typing import Any

from persistence.conversation.messages import ConversationRequest, NewMessage, TranscriptRead, TranscriptView
from persistence.conversation.sessions import NewSession
from tests.persistence_sqlite_v2.test_stmt_budgets import store  # noqa: F401 -- the sqlite-v2 store fixture

TS = 1727000000.0


def _live_without_timestamps(store: Any, sid: str) -> list[NewMessage]:
    """The live rows as the agent hands them to compaction: no ``timestamp``."""
    out = []
    for message in store.messages.read_conversation(sid, ConversationRequest()):
        live = message.as_openai_message()
        live.pop("timestamp", None)
        out.append(NewMessage.from_live(live))
    return out


def test_carried_copies_keep_their_uids_first_timestamp_through_repeated_compactions(store: Any):
    """Eight identical replies with distinct uids, two in-place compactions carrying timestamp-less copies."""
    store.sessions.create(NewSession("repeat", "desktop"))
    for n in range(8):
        store.messages.append("repeat", NewMessage("user", f"ask {n}", timestamp=TS + 10 * n))
        store.messages.append("repeat", NewMessage("assistant", "AlwaysSame", timestamp=TS + 10 * n + 1))
        if n in (3, 7):
            live = _live_without_timestamps(store, "repeat")
            store.messages.compact("repeat", [NewMessage("user", f"[summary {n}]"), *live[-6:]],
                                   carried_tail_count=6)
    stamps: dict[str, set[float]] = {}
    originals: dict[str, float] = {}
    for row in sorted(store.messages.read_transcript("repeat", TranscriptRead(view=TranscriptView.ALL)),
                      key=lambda r: int(r.id)):
        if row.message_uid:
            originals.setdefault(row.message_uid, row.timestamp)
            stamps.setdefault(row.message_uid, set()).add(row.timestamp)
    assert all(values == {originals[uid]} for uid, values in stamps.items()), stamps
    replies = [r for r in store.messages.read_transcript("repeat", TranscriptRead(view=TranscriptView.DISPLAY))
               if r.content == "AlwaysSame"]
    assert sorted(r.timestamp for r in replies) == [TS + 10 * n + 1 for n in range(8)], replies


def test_equal_time_equal_content_replies_stay_separate_through_compaction(store: Any):
    store.sessions.create(NewSession("compact", "desktop"))
    for n in range(3):
        store.messages.append("compact", NewMessage("user", str(n), timestamp=TS))
        store.messages.append("compact", NewMessage("assistant", "Hello", timestamp=TS))
    held = [NewMessage.from_live(m.as_openai_message()) for m in store.messages.read_conversation("compact")]
    store.messages.compact("compact", held, carried_tail_count=6)
    assert [r.content for r in store.messages.read_transcript(
        "compact", TranscriptRead(view=TranscriptView.DISPLAY))] == ["0", "Hello", "1", "Hello", "2", "Hello"]
