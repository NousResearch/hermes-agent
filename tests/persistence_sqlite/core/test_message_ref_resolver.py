"""``SessionSearch.resolve_message_ref`` on SQLite: an exact ``m:<hex>`` pointer back to a message's original row.

Every copy of a logical message (in-place compaction generation, carried tail, rotation child) keeps
the ``message_uid`` of the row it copies, so the EARLIEST row carrying a uid is the original, in its
original conversation position, whatever its ``active``/``compacted`` flags now say. A ref is a hex
prefix of that uid; the lookup is an index range scan, never ``LIKE`` and never a table scan.
"""

from __future__ import annotations

import contextlib
import copy
import sqlite3
import threading
import time

import pytest

from persistence import MessageId, SessionId
from persistence.conversation.lineage import CompressionChild
from persistence.conversation.messages import ConversationRequest, NewMessage, Watermark
from persistence.conversation.search import MessageRef
from persistence.sqlite._schema_ddl import SCHEMA_VERSION
from persistence_assembly import open_persistence, profile_scope
from tests.fixtures.storage_holder import raw_holder
from tests.fixtures.storage_seed import seed_messages, seed_session


@pytest.fixture()
def store(tmp_path):
    with open_persistence(profile_scope(home=tmp_path), eager=True) as handle:
        yield handle


def _rows(store, sid, *, active_only=False):
    clause = " AND active = 1" if active_only else ""
    with raw_holder(store)._read_ctx() as conn:
        return [dict(r) for r in conn.execute(
            "SELECT id, session_id, content, message_uid, active, compacted FROM messages "
            f"WHERE session_id = ?{clause} ORDER BY id", (sid,)).fetchall()]


def _seed(store, sid, n=4):
    seed_session(store, sid, "cli", model="m")
    seed_messages(store, sid, *(
        {"role": "user" if i % 2 == 0 else "assistant", "content": f"msg {i}"} for i in range(n)))
    return _rows(store, sid)


def _set_uid(store, row_id, uid):
    raw_holder(store)._execute_write(
        lambda conn: conn.execute("UPDATE messages SET message_uid = ? WHERE id = ?", (uid, row_id)))


class TestPrefixResolve:
    def test_short_and_full_refs_with_and_without_the_m_prefix(self, store):
        rows = _seed(store, "s")
        target = rows[2]
        uid = target["message_uid"]
        expected = MessageRef(message_id=MessageId(target["id"]), session_id=SessionId("s"), message_uid=uid)
        for ref in (f"m:{uid[:12]}", uid[:12], f"m:{uid}", uid, f"M:{uid[:16].upper()}", f"  m:{uid[:12]}  "):
            assert store.search.resolve_message_ref(ref) == expected, ref

    def test_a_prefix_of_all_f_digits_still_bounds_its_range(self, store):
        rows = _seed(store, "s", n=2)
        _set_uid(store, rows[0]["id"], "f" * 32)
        assert store.search.resolve_message_ref("m:" + "f" * 12).message_id == rows[0]["id"]

    def test_not_found_is_none(self, store):
        _seed(store, "s", n=2)
        assert store.search.resolve_message_ref("m:" + "0" * 12) is None


class TestEarliestRowWins:
    def test_in_place_compaction_resolves_to_the_archived_original_not_the_carried_copy(self, store):
        stored = _seed(store, "s", n=4)
        watermark = Watermark(last_active=MessageId(stored[-1]["id"]))
        seed_messages(store, "s", {"role": "user", "content": "late user"})
        late = _rows(store, "s")[4]
        restored = [m.as_openai_message() for m in store.messages.read_conversation(SessionId("s"), ConversationRequest())]
        compacted = [NewMessage.from_live(m) for m in [
            {"role": "user", "content": "[CONTEXT COMPACTION] summary"},
            copy.copy(restored[2]), copy.copy(restored[3])]]
        store.messages.compact(SessionId("s"), compacted, watermark=watermark)
        live = _rows(store, "s", active_only=True)
        copied = next(r for r in live if r["content"] == "msg 2")
        assert copied["message_uid"] == stored[2]["message_uid"] and copied["id"] != stored[2]["id"]

        resolved = store.search.resolve_message_ref("m:" + stored[2]["message_uid"][:12])
        assert resolved == MessageRef(
            message_id=MessageId(stored[2]["id"]), session_id=SessionId("s"), message_uid=stored[2]["message_uid"])
        # The concurrent late append was cloned into the new generation; its original is hidden, still first.
        assert store.search.resolve_message_ref(late["message_uid"][:12]).message_id == late["id"]

    def test_rotation_clone_resolves_to_the_parent_original(self, store):
        stored = _seed(store, "parent", n=2)
        restored = [m.as_openai_message() for m in store.messages.read_conversation(SessionId("parent"), ConversationRequest())]
        handoff = [NewMessage.from_live(m) for m in [
            {"role": "user", "content": "[CONTEXT COMPACTION] summary"}, copy.copy(restored[1])]]
        store.lineage.publish_compression_child(
            SessionId("parent"), CompressionChild(session_id=SessionId("child"), source="cli"), handoff,
            require_compression_lease=False, watermark=MessageId(stored[-1]["id"]))
        child_copy = _rows(store, "child")[1]
        assert child_copy["message_uid"] == stored[1]["message_uid"]
        resolved = store.search.resolve_message_ref("m:" + stored[1]["message_uid"][:12])
        assert resolved.message_id == stored[1]["id"] and resolved.session_id == "parent"


class TestAmbiguityAndInvalidInput:
    def test_two_uids_sharing_a_prefix_are_ambiguous_and_a_longer_ref_disambiguates(self, store):
        rows = _seed(store, "s", n=2)
        _set_uid(store, rows[0]["id"], "abcdef012345" + "0" * 20)
        _set_uid(store, rows[1]["id"], "abcdef012345" + "1" * 20)
        with pytest.raises(LookupError):
            store.search.resolve_message_ref("m:abcdef012345")
        assert store.search.resolve_message_ref("m:abcdef0123451").message_id == rows[1]["id"]
        assert store.search.resolve_message_ref("abcdef0123450").message_id == rows[0]["id"]

    def test_copies_of_one_uid_are_not_ambiguous(self, store):
        stored = _seed(store, "s", n=4)
        restored = [m.as_openai_message() for m in store.messages.read_conversation(SessionId("s"), ConversationRequest())]
        store.messages.compact(
            SessionId("s"),
            [NewMessage.from_live(m) for m in [{"role": "user", "content": "[CONTEXT COMPACTION] s"}, copy.copy(restored[3])]],
            watermark=Watermark(last_active=MessageId(stored[-1]["id"])))
        assert store.search.resolve_message_ref("m:" + stored[3]["message_uid"][:12]).message_id == stored[3]["id"]

    @pytest.mark.parametrize("ref", [
        "", "m:", "m:abc", "m:" + "a" * 11, "m:" + "a" * 33, "m:xyz0123456789", "r:abcdef012345",
        "m:abcdef01234g", "m: abcdef012345", "m:abcdef012345%", "m:abcdef_12345", None, 12345,
    ])
    def test_invalid_refs_raise_value_error(self, store, ref):
        with pytest.raises(ValueError):
            store.search.resolve_message_ref(ref)


class TestIndex:
    def test_both_lookups_use_the_message_uid_index(self, store):
        from persistence.sqlite.conversation._store.search import _MESSAGE_REF_CANDIDATES_SQL, _MESSAGE_REF_ROW_SQL
        with raw_holder(store)._read_ctx() as conn:
            for sql, params in ((_MESSAGE_REF_CANDIDATES_SQL, ("abc", "abd")), (_MESSAGE_REF_ROW_SQL, ("abc",))):
                plan = " ".join(str(r[-1]) for r in conn.execute(f"EXPLAIN QUERY PLAN {sql}", params).fetchall())
                assert "SEARCH messages USING" in plan and "idx_messages_message_uid" in plan, plan
                assert "SCAN" not in plan, plan

    def test_an_existing_store_gains_the_index_on_open(self, tmp_path):
        scope = profile_scope(home=tmp_path)
        with open_persistence(scope, eager=True):
            pass
        path = tmp_path / "state.db"
        conn = sqlite3.connect(path)
        conn.execute("DROP INDEX IF EXISTS idx_messages_message_uid")
        conn.commit()
        assert conn.execute("SELECT version FROM schema_version").fetchone()[0] == SCHEMA_VERSION
        conn.close()
        with open_persistence(scope, eager=True) as reopened:
            with raw_holder(reopened)._read_ctx() as rconn:
                assert rconn.execute(
                    "SELECT 1 FROM sqlite_master WHERE type = 'index' AND name = 'idx_messages_message_uid'"
                ).fetchone() is not None

    def test_a_settled_open_with_the_index_does_not_wait_on_a_sibling_write_lock(self, tmp_path):
        scope = profile_scope(home=tmp_path)
        with open_persistence(scope, eager=True):
            pass
        with open_persistence(scope, eager=True):
            pass
        path = tmp_path / "state.db"
        holder = sqlite3.connect(path, timeout=60)
        holder.execute("BEGIN IMMEDIATE")
        holder.execute("UPDATE state_meta SET value = value WHERE key = 'nonexistent'")
        release = threading.Timer(4.0, holder.rollback)
        release.start()
        try:
            started = time.perf_counter()
            with open_persistence(scope, eager=True):
                pass
            elapsed = time.perf_counter() - started
        finally:
            release.cancel()
            with contextlib.suppress(sqlite3.Error):
                holder.rollback()
            holder.close()
        assert elapsed < 2.0, f"open blocked on the write lock for {elapsed:.3f}s"
