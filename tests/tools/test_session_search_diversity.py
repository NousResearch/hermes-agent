"""One conversation with many mentions should not hide the next matching conversation."""
import json
from types import SimpleNamespace

import pytest

from persistence.conversation.messages import NewMessage
from persistence_assembly import open_persistence, profile_scope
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
