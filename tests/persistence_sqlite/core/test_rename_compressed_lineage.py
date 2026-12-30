"""A user rename addressed to an ended compression segment lands on the conversation's live tip (#152624).

The SQLite backend is driven through the storage interface: the lineage is published with
``lineage.publish_compression_child`` and each rename is a ``runtime.mutate`` sidebar command.
"""
from __future__ import annotations

from typing import Any

import pytest

from persistence import AuthorityRefusal
from persistence.authority import runtime as rt
from persistence.conversation.lineage import CompressionChild
from persistence.conversation.messages import NewMessage
from persistence.conversation.sessions import CANONICAL_BOT_CHAT_TITLE, SessionQuery, SessionWindow, TitleSource
from persistence.sqlite.conversation._store.sessions import list_sessions_rich
from persistence_assembly import open_persistence, profile_scope
from tests.fixtures.storage_seed import seed_messages, seed_session


@pytest.fixture
def db(tmp_path):
    store = open_persistence(profile_scope(home=tmp_path))
    yield store
    store.close()


def _compressed(db: Any, root_title: str | None = None) -> int:
    seed_session(db, "chat", "desktop", title=root_title)
    seed_messages(db, "chat", {"role": "user", "content": "hi"})
    db.lineage.publish_compression_child(
        "chat", CompressionChild(session_id="chat-2", source="desktop"),
        [NewMessage.from_live({"role": "user", "content": "hi"})], require_compression_lease=False)
    db.sessions.set_auto_title("chat-2", "Plugin para sessoes", source=TitleSource.LLM)
    return db.runtime.begin_epoch(instance_id="owner")


def mutate(db: Any, epoch: int, sid: str, title: str, request_id: str, expected_revision: int) -> dict:
    return db.runtime.mutate(epoch, principal_id="human", session_id=sid, request_id=request_id,
                             expected_revision=expected_revision, command=rt.Sidebar(title=title), owner=None).result


def _rename(db: Any, epoch: int, sid: str, title: str, request_id: str) -> dict:
    return mutate(db, epoch, sid, title, request_id, db.sessions.get(sid).runtime_revision)


def _title(db: Any, sid: str) -> str | None:
    return db.sessions.get(sid).title


def _listed(db: Any) -> dict:
    rows = [entry.as_list_row() for entry in db.sessions.list_sessions(SessionQuery(), SessionWindow(limit=50))]
    [row] = [s for s in rows if "chat" in s.get("_lineage_ids", [s["id"]])]
    return row


def test_rename_through_ended_segment_is_what_the_listing_shows(db):
    epoch = _compressed(db)
    receipt = _rename(db, epoch, "chat", "SESSION TALK", "r1")
    assert receipt["title"] == "SESSION TALK"
    assert _title(db, "chat-2") == "SESSION TALK"
    assert _title(db, "chat") is None
    assert _listed(db)["title"] == "SESSION TALK"
    # The receipt's revision is the addressed row's, so the client's next fence on that id holds.
    assert receipt["revision"] == db.sessions.get("chat").runtime_revision == 1
    assert _rename(db, epoch, "chat", "Second name", "r2")["title"] == "Second name"
    assert _title(db, "chat-2") == "Second name"


def test_name_held_by_ended_ancestor_moves_to_the_tip(db):
    epoch = _compressed(db, root_title="Old name")
    _rename(db, epoch, "chat", "Old name", "r1")
    assert _title(db, "chat-2") == "Old name"
    assert _title(db, "chat") is None
    # A rename sent to the tip itself (the classic CLI path) is unchanged.
    assert _rename(db, epoch, "chat-2", "Tip name", "r2")["title"] == "Tip name"
    assert _title(db, "chat-2") == "Tip name"


def test_a_tip_rename_makes_an_older_copy_of_any_segment_stale(db):
    """Client A read the ended segment, client B then renamed the live tip: A's rename (now landing
    on that same tip) must refuse instead of silently overwriting B's name."""
    epoch = _compressed(db)
    stale = db.sessions.get("chat").runtime_revision
    _rename(db, epoch, "chat-2", "B name", "b1")
    with pytest.raises(AuthorityRefusal, match="revision_conflict"):
        mutate(db, epoch, "chat", "A name", "a1", stale)
    assert _title(db, "chat-2") == "B name"


def test_clearing_through_an_ended_segment_clears_the_listed_name(db):
    """A rotation cut off before the title copy leaves the name on the root, and the untitled tip
    lists under it: a clear must remove that fallback too, or the sidebar keeps the old name."""
    epoch = _compressed(db, root_title="Old name")
    db.sessions.set_title("chat-2", "")  # the copy never happened: the tip is untitled
    assert _rename(db, epoch, "chat", "", "c1")["title"] is None
    assert _listed(db)["title"] is None


def test_a_name_freed_from_another_chat_advances_that_chats_revision(db):
    """Taking a name an abandoned empty chat held clears it there too: that row's revision must move,
    or a client's older copy of it still passes the fence."""
    seed_session(db, "ghost", "desktop", title="Shared name", end_reason="user_exit")
    epoch = _compressed(db)
    before = db.sessions.get("ghost").runtime_revision
    _rename(db, epoch, "chat", "Shared name", "g1")
    assert (_title(db, "ghost"), _title(db, "chat-2")) == (None, "Shared name")
    assert db.sessions.get("ghost").runtime_revision > before


def test_clearing_through_a_canonical_bot_chat_ancestor_keeps_its_name(db):
    """The hidden canonical Bot Chat is found by its exact name: a clear must not reach past the
    untitled tip and empty it on the ancestor, or the bot loses its conversation."""
    epoch = _compressed(db, root_title=CANONICAL_BOT_CHAT_TITLE)
    db.sessions.set_hidden("chat", True)
    db.sessions.set_title("chat-2", "")  # the rotation's title copy never happened
    with pytest.raises(ValueError, match="canonical Bot Chat"):
        _rename(db, epoch, "chat", "", "b1")
    assert db.sessions.resolve_by_title(CANONICAL_BOT_CHAT_TITLE) is not None


def _listed_fence(row: dict) -> dict:
    return {"expected_revision": row["runtime_revision"], "expected_generation": row["runtime_generation"]}


def test_a_listed_tip_carries_the_counters_its_own_mutation_fence_checks(db):
    """The listed id is the tip's; the root's counters beside it refused every rename and delete (#151582)."""
    epoch = _compressed(db)
    # Turns after the compression advance the tip's counters alone.
    db.sessions._store.holder()._execute_write(lambda conn: conn.execute(
        "UPDATE sessions SET runtime_revision=7, runtime_generation=8 WHERE id='chat-2'"))
    row = _listed(db)
    assert row["id"] == "chat-2"

    def send(command: Any, request_id: str, fence: dict) -> Any:
        return db.runtime.mutate(epoch, principal_id="human", session_id=row["id"], request_id=request_id,
                                 command=command, owner=None, **fence).result

    assert send(rt.Sidebar(title="From the list"), "r2", _listed_fence(row))["title"] == "From the list"
    # A copy of the row read before that rename is stale: still refused.
    for request_id, command in (("r3", rt.Sidebar(title="Stale")), ("r4", rt.Delete())):
        with pytest.raises(AuthorityRefusal, match="revision_conflict"):
            send(command, request_id, _listed_fence(row))
    send(rt.Delete(), "r5", _listed_fence(_listed(db)))
    assert db.sessions.get("chat-2") is None


@pytest.mark.parametrize("compact_rows", [True, False])
def test_every_projected_tip_row_names_one_rows_fence(db, compact_rows):
    """Full rows (dashboard ``?full=1``) and the pinned back-fill go through the same projector:
    whatever id a listed row carries, its counters are that row's own (#151582)."""
    _compressed(db)
    seed_session(db, "fresh", "desktop")
    seed_messages(db, "fresh", {"role": "user", "content": "newer, unpinned"})
    db.sessions.set_pinned("chat", True)
    holder = db.sessions._store.holder()
    for sid, started, revision, generation in (("chat", 1000.0, 3, 2), ("chat-2", 1001.0, 9, 5), ("fresh", 5e9, 4, 4)):
        holder._execute_write(lambda conn, row=(started, revision, generation, sid): conn.execute(
            "UPDATE sessions SET started_at=?, runtime_revision=?, runtime_generation=? WHERE id=?", row))

    # limit=1 fills the page with "fresh"; the pinned lineage arrives only through the back-fill.
    rows = list_sessions_rich(holder, compact_rows=compact_rows, include_pinned=True, limit=1)
    assert [r["id"] for r in rows] == ["fresh", "chat-2"]
    for row in rows:
        own = db.sessions.get(row["id"])
        assert (row["runtime_revision"], row["runtime_generation"]) == (own.runtime_revision, own.runtime_generation)
