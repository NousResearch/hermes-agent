"""In-session search over a compression lineage: segments with nothing archived cost no extra full-text query."""
import json

import pytest

import persistence.sqlite.conversation._store.search as store_search
from persistence.conversation.messages import NewMessage
from persistence_assembly import open_persistence, profile_scope
from tests.fixtures.storage_seed import seed_messages, seed_session
from tools.session_search_tool import session_search


@pytest.mark.parametrize("sort", [None, "newest", "oldest"])
def test_segments_without_archived_rows_are_not_searched_again(tmp_path, monkeypatch, sort):
    with open_persistence(profile_scope(home=tmp_path), eager=True) as db:
        parent = None
        for i in range(8):
            seed_session(db, f"seg{i}", "cli", **({"parent_session_id": parent} if parent else {}))
            seed_messages(db, f"seg{i}", {"role": "user", "content": f"kraken step {i}"})
            if i == 3:  # the one segment whose match left its live transcript
                db.messages.compact("seg3", [NewMessage(role="assistant", content="summary")])
            if i < 7:
                db.sessions.end(f"seg{i}", "compression")
            parent = f"seg{i}"
        calls, real = [], store_search._search_indexed
        monkeypatch.setattr(store_search, "_search_indexed", lambda h, q, r: calls.append(r["compacted_in_session"]) or real(h, q, r))
        out = json.loads(session_search(query="kraken", session_id="seg7", limit=10, sort=sort, persistence=db))
    assert sorted(r["session_id"] for r in out["results"]) == [f"seg{i}" for i in range(8)]
    assert [sid for sid in calls if sid is not None] == ["seg3"]
