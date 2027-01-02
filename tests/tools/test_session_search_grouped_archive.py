"""In-session search over a compression lineage: archived segments share one ranked pass, each keeping its own page."""
import json

import pytest

from persistence.conversation.messages import ConversationRequest, NewMessage
from persistence_assembly import open_persistence, profile_scope
from tests.fixtures.storage_holder import raw_holder
from tests.fixtures.storage_seed import seed_messages, seed_session
from tools.session_search_tool import session_search


@pytest.mark.parametrize("sort", [None, "newest", "oldest"])
def test_archived_segments_cost_a_constant_number_of_index_scans(tmp_path, sort):
    scans = {}
    for size in (3, 9):
        with open_persistence(profile_scope(home=tmp_path / str(size)), eager=True) as db:
            for i in range(size):
                seed_session(db, f"seg{i}", "cli", **({"parent_session_id": f"seg{i - 1}"} if i else {}))
                seed_messages(db, f"seg{i}", {"role": "user", "content": f"kraken step {i}"})
                if i < size - 1:
                    db.messages.compact(f"seg{i}", [NewMessage(role="assistant", content="summary")])
                    db.sessions.end(f"seg{i}", "compression")
            seen, holder = [], raw_holder(db)
            real = holder._read_retrying_ioerr

            def traced(fn):
                def run(conn):
                    conn.set_trace_callback(lambda sql: seen.append(sql) if " MATCH " in sql and "rowid IN (" not in sql else None)
                    try:
                        return fn(conn)
                    finally:
                        conn.set_trace_callback(None)
                return real(run)
            holder._read_retrying_ioerr = traced
            out = json.loads(session_search(query="kraken", session_id=f"seg{size - 1}", limit=10, sort=sort, persistence=db))
            assert sorted(r["session_id"] for r in out["results"]) == [f"seg{i}" for i in range(size)]
            scans[size] = len(seen)
    assert scans[3] == scans[9] > 0


def test_each_session_keeps_its_own_zero_result_retry(tmp_path):
    with open_persistence(profile_scope(home=tmp_path), eager=True) as db:
        for sid, text in (("exact", "kraken reef"), ("partial", "kraken only")):
            seed_session(db, sid, "cli")
            seed_messages(db, sid, {"role": "user", "content": text})
            db.messages.compact(sid, [NewMessage(role="assistant", content="summary")])
        hits = db.search.search_messages("kraken reef", compacted_in_session=["partial", "exact"])
    assert [h.session_id for h in hits] == ["partial", "exact"]


def test_grouped_pages_count_an_archived_copy_once(tmp_path):
    with open_persistence(profile_scope(home=tmp_path), eager=True) as db:
        for sid in ("a", "b"):
            seed_session(db, sid, "cli")
            seed_messages(db, sid, {"role": "user", "content": "kraken"}, {"role": "assistant", "content": "kraken"})
            for _ in range(2):  # each compaction archives another copy of both rows
                live = db.messages.read_conversation(sid, ConversationRequest(include_row_ids=True))
                db.messages.compact(sid, [NewMessage.from_live(m.as_openai_message()) for m in live], carried_tail_count=0)

        def page(owner):
            return [h.message_id for h in db.search.search_messages("kraken", compacted_in_session=owner)]
        assert page(["a", "b"]) == [*page("a"), *page("b")]
        assert len(page("a")) == 2
