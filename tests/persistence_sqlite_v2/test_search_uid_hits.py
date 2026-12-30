"""A display search answers one hit per message uid, at its earliest time (main c428737fbc8, 89fb4849ebd, ab5ae6d899c,
c643c534b46).

Ported from the search assertions of legacy's ``test_every_read_shows_each_uid_once_at_its_first_slot`` and its
``_assert_lineage_and_search`` in ``tests/persistence_sqlite/conversation_store/test_compaction_carry_timestamp.py``.
Legacy forges its row states with SQL on its ``messages`` table; here each is built with v2's own verbs: an archived
row is one a compaction covered, a live row of its uid is a compaction's carried copy or a row appended with that uid.
Legacy's ``no_uid``, ``split_slot`` and ``shared`` cases (a NULL uid, borrowed display slots) are states v2's log cannot
hold. A carried copy answers as legacy's live copy row: its own id, its text, its uid's first time. Each case runs on
the word index and on the substring route (a two-character CJK term), as legacy ran its FTS and LIKE routes.
"""

from __future__ import annotations

from typing import Any

import pytest

from persistence import RowVisibility
from persistence.conversation.messages import NewMessage, TranscriptRead, TranscriptView
from persistence.conversation.search import SearchSort
from persistence.conversation.sessions import NewSession
from tests.persistence_sqlite_v2.test_stmt_budgets import store  # noqa: F401 -- the sqlite-v2 store fixture

TS = 1727000000.0
UID, OTHER = "a" * 32, "b" * 32
ROUTES = ["Needle", "你好"]                     # the word index; the substring route (CJK under three characters)


def _put(store: Any, sid: str, content: str, ts: float, uid: str = UID, role: str = "assistant") -> int:
    return int(store.messages.append(sid, NewMessage(role, f"{content} 你好", timestamp=ts, message_uid=uid)))


def _archive(store: Any, sid: str, *carried: NewMessage) -> None:
    """Every live row of ``sid`` archived by a compaction, ``carried`` written after its summary."""
    store.messages.compact(sid, [NewMessage("user", "summary"), *carried], carried_tail_count=0)


def _copy(store: Any, sid: str, uid: str = UID) -> int:
    """The live row of ``uid`` a compaction carried."""
    return max(int(r.id) for r in store.messages.read_transcript(sid, TranscriptRead(view=TranscriptView.ALL))
               if r.message_uid == uid and r.visibility is RowVisibility.ACTIVE)


def _hits(store: Any, query: str, sid: str, **kw: Any) -> list[tuple[int, float]]:
    store.search.feed_now()
    return [(int(h.message_id), h.timestamp)
            for h in store.search.search_messages(query, session_ids=[sid], limit=10, **kw)]


def _restamped(store: Any, sid: str) -> list[tuple[int, float]]:
    """A compaction carried the message: its live copy, at its first time."""
    _put(store, sid, "Needle", TS)
    _archive(store, sid, NewMessage("assistant", "Needle 你好", timestamp=TS + 10, message_uid=UID))
    return [(_copy(store, sid), TS)]


def _edited(store: Any, sid: str) -> list[tuple[int, float]]:
    """Carried with new text: the live copy answers, with that text."""
    _put(store, sid, "Needle", TS)
    _archive(store, sid, NewMessage("assistant", "Needle, edited 你好", timestamp=TS + 10, message_uid=UID))
    return [(_copy(store, sid), TS)]


def _carried_earlier(store: Any, sid: str) -> list[tuple[int, float]]:
    """A carried copy stamped before its original: the copy's time is the uid's first."""
    _put(store, sid, "Needle", TS)
    _archive(store, sid, NewMessage("assistant", "Needle 你好", timestamp=TS - 10, message_uid=UID))
    return [(_copy(store, sid), TS - 10)]


def _carried_then_archived(store: Any, sid: str) -> list[tuple[int, float]]:
    """The carried copy archived by a later compaction: the original, with its own text, is the uid's only hit."""
    first = _put(store, sid, "Needle first", TS)
    _archive(store, sid, NewMessage("assistant", "Needle second 你好", timestamp=TS + 10, message_uid=UID))
    _archive(store, sid)
    return [(first, TS)]


def _carried_and_live(store: Any, sid: str) -> list[tuple[int, float]]:
    """A carried copy and another live row of its uid: both show, each at its own time."""
    _put(store, sid, "Needle", TS)
    _archive(store, sid, NewMessage("assistant", "Needle second 你好", timestamp=TS + 10, message_uid=UID))
    copy = _copy(store, sid)
    return [(copy, TS + 10), (_put(store, sid, "Needle last", TS + 30), TS + 30)]


def _inverted(store: Any, sid: str) -> list[tuple[int, float]]:
    """A later live row of the uid, stamped before the archived one: the live row at the earliest time."""
    _put(store, sid, "Needle", TS)
    _archive(store, sid)
    return [(_put(store, sid, "Needle", TS - 50), TS - 50)]


def _archived_only(store: Any, sid: str) -> list[tuple[int, float]]:
    """No live row of the uid: its first archived row only."""
    first = _put(store, sid, "Needle", TS)
    _put(store, sid, "Needle retiredword", TS + 10)
    _archive(store, sid)
    return [(first, TS)]


def _two_live(store: Any, sid: str) -> list[tuple[int, float]]:
    """Several live rows of one uid all show, each at its own time."""
    return [(_put(store, sid, "Needle", TS + off), TS + off) for off in (0, 10)]


def _archived_two_live(store: Any, sid: str) -> list[tuple[int, float]]:
    _put(store, sid, "Needle", TS)
    _archive(store, sid)
    return [(_put(store, sid, "Needle", TS + off), TS + off) for off in (10, 20)]


def _other_uid(store: Any, sid: str) -> list[tuple[int, float]]:
    """Another uid with the same text is another message."""
    first = _put(store, sid, "Needle", TS)
    _archive(store, sid)
    return [(first, TS), (_put(store, sid, "Needle", TS + 10, OTHER), TS + 10)]


def _equal_live(store: Any, sid: str) -> list[tuple[int, float]]:
    return [(_put(store, sid, "Needle", TS), TS) for _ in range(2)]


def _cursor(store: Any, sid: str) -> list[tuple[int, float]]:
    """The archived wording leaves a display search once its uid is live again; the live row takes its time."""
    _put(store, sid, "Needle", TS, "c" * 32)
    _put(store, sid, "Needle obsolete", TS + 5)
    _archive(store, sid, NewMessage("assistant", "Needle 你好", timestamp=TS, message_uid="c" * 32))
    return [(_copy(store, sid, "c" * 32), TS), (_put(store, sid, "Needle current", TS + 10), TS + 5)]


CASES = [_restamped, _edited, _carried_earlier, _carried_then_archived, _carried_and_live, _inverted, _archived_only, _two_live, _archived_two_live, _other_uid, _equal_live,
         _cursor]


@pytest.mark.parametrize("query", ROUTES)
@pytest.mark.parametrize("build", CASES, ids=lambda f: f.__name__.strip("_"))
def test_every_uid_is_one_hit_at_its_earliest_time(store: Any, build: Any, query: str):
    sid = build.__name__.strip("_")
    store.sessions.create(NewSession(sid, "desktop"))
    want = sorted(build(store, sid))
    assert sorted(_hits(store, query, sid, sort=SearchSort.OLDEST)) == want
    assert sorted(_hits(store, query, sid, sort=SearchSort.NEWEST)) == want
    assert sorted(_hits(store, query, sid)) == want                  # relevance reports the same times


@pytest.mark.parametrize("build, word", [(_archived_only, "retiredword"), (_cursor, "obsolete"),
                                         (_carried_then_archived, "second")])
def test_an_audit_search_still_finds_the_archived_wording(store: Any, build: Any, word: str):
    sid = build.__name__.strip("_")
    store.sessions.create(NewSession(sid, "desktop"))
    build(store, sid)
    assert not _hits(store, word, sid)
    assert len(_hits(store, word, sid, include_inactive=True)) == 1


@pytest.mark.parametrize("query, sorts", [("sortword", (SearchSort.OLDEST, SearchSort.NEWEST)),
                                          ("你好", (SearchSort.NEWEST,))])   # the CJK substring route: newest first
def test_newest_and_oldest_order_by_the_displayed_time_before_the_limit(store: Any, query: str, sorts: tuple):
    """Legacy ``_assert_lineage_and_search``'s ``sort`` session: a carried uid sorts at its first time."""
    sid = "sort"
    store.sessions.create(NewSession(sid, "desktop"))
    _put(store, sid, "sortword old", TS, role="user")
    _archive(store, sid, NewMessage("assistant", "sortword B 你好", timestamp=TS + 50),
             NewMessage("user", "sortword A 你好", timestamp=TS + 100, message_uid=UID))
    a = _copy(store, sid)
    store.search.feed_now()
    b = next(int(h.message_id) for h in store.search.search_messages("B", session_ids=[sid]))
    for sort in sorts:
        expected = (a, TS) if sort is SearchSort.OLDEST else (b, TS + 50)
        hits = store.search.search_messages(query, sort=sort, session_ids=[sid], limit=1)
        assert [(int(h.message_id), h.timestamp) for h in hits] == [expected], sort
