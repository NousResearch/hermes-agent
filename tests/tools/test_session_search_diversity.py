"""One conversation with many mentions should not hide the next matching conversation."""
import json
from types import SimpleNamespace

import pytest

from persistence.conversation.messages import NewMessage
from persistence_assembly import open_persistence, profile_scope
from tests.fixtures.storage_holder import raw_holder
from tests.fixtures.storage_seed import seed_session
from tools.registry import registry
from tools.session_search_tool import session_search


@pytest.mark.parametrize("sort,source,expected", [
    (None, "cli", ["busy", "quiet"]),
    ("newest", "cli", ["busy", "quiet"]),
    ("newest", "cron", ["quiet", "busy"]),
])
def test_discovery_reaches_another_session_without_promoting_cron(tmp_path, sort, source, expected):
    with open_persistence(profile_scope(home=tmp_path), eager=True) as db:
        seed_session(db, "quiet", "cli")
        seed_session(db, "busy", source)
        db.messages.append("quiet", NewMessage("user", "cedarmemo " + "report " * 30, timestamp=1))
        db.messages.append_batch("busy", [NewMessage("user", f"cedarmemo {i}", timestamp=i + 2) for i in range(300)])
        args = {"query": "cedarmemo", "limit": 2}
        if sort:
            args["sort"] = sort
        result = json.loads(registry.dispatch("session_search", args, db=SimpleNamespace(db_path=tmp_path / "state.db")))
    assert [r["session_id"] for r in result["results"]] == expected
    assert [r["detail"] for r in result["results"]] == ["full", "compact"]


def test_mixed_roles_keep_exclusions_and_count_hidden_hits_only_once(tmp_path):
    with open_persistence(profile_scope(home=tmp_path), eager=True) as db:
        seed_session(db, "parent", "cli")
        seed_session(db, "child", "cli", parent_session_id="parent")
        seed_session(db, "excluded", "cli")
        seed_session(db, "older", "cli")
        db.messages.append("parent", NewMessage("user", "cedarmemo hidden", timestamp=1000))
        # The two search legs each supply part of the first page. Neither has 300 hits on its own.
        db.messages.append_batch("excluded", [
            NewMessage("tool" if i % 2 else "user", f"cedarmemo {i}", timestamp=i + 2) for i in range(300)
        ])
        db.messages.append("older", NewMessage("user", "cedarmemo evidence", timestamp=1))
        result = json.loads(session_search(query="cedarmemo", sort="newest", role_filter="user,tool", limit=1,
                                           current_session_id="child",
                                           exclude_session_ids=["excluded"], persistence=db))
    assert [r["session_id"] for r in result["results"]] == ["older"]
    assert result["hidden_same_lineage"]["count"] == 1


@pytest.mark.parametrize("sort", [None, "newest"])
@pytest.mark.parametrize("excluded", ["child", "root"])
def test_excluded_hits_cannot_fill_both_windows(tmp_path, sort, excluded):
    with open_persistence(profile_scope(home=tmp_path), eager=True) as db:
        seed_session(db, "older", "cli")
        seed_session(db, "root", "cli")
        seed_session(db, "child", "cli", parent_session_id="root")
        seed_session(db, "sibling", "cli", parent_session_id="root")
        db.messages.append("older", NewMessage("user", "cedarmemo " + "report " * 30, timestamp=1))
        db.messages.append("sibling", NewMessage("user", "cedarmemo sibling", timestamp=2))
        # A listed child also excludes its root. In the reverse direction all
        # 640 hits belong to an unlisted child discovered on the first page.
        first = "root" if excluded == "child" else "child"
        for start, owner in ((3, first), (323, "child")):
            db.messages.append_batch(owner, [
                NewMessage("user", f"cedarmemo {i}", timestamp=i) for i in range(start, start + 320)
            ])
        result = json.loads(session_search(query="cedarmemo", sort=sort, limit=2,
                                           exclude_session_ids=[excluded], persistence=db))
    assert [r["session_id"] for r in result["results"]] == ["older"]


@pytest.mark.parametrize("stale", [False, True])
def test_widening_does_not_silently_relax_an_excluded_match(tmp_path, monkeypatch, stale):
    with open_persistence(profile_scope(home=tmp_path), eager=True) as db:
        seed_session(db, "excluded", "cli")
        seed_session(db, "older", "cli")
        db.messages.append("older", NewMessage("user", "concatenate cedar", timestamp=1))
        db.messages.append_batch("excluded", [
            NewMessage("user", "cat cedar memo", timestamp=i + 2) for i in range(300)
        ])
        if stale:
            monkeypatch.setattr(raw_holder(db), "_fts_stale", True)

        def search(query):
            return json.loads(session_search(query=query, sort="newest", exclude_session_ids=["excluded"],
                                             persistence=db))

        if not stale:  # A stale index uses substring matching from the start.
            assert search("cat")["results"] == []
        relaxed = search("cedar memo")
        assert [r["session_id"] for r in relaxed["results"]] == ["older"]
        assert relaxed["relaxed_from"] == "cedar memo"
