"""Meeting recall gate: automatic discovery never resurfaces a withheld meeting; explicit access stays open."""

import json

import pytest

import tools.session_search_tool as sst
from agent.meeting_recall import mark_meeting
from tests.fixtures.storage_seed import seed_messages, seed_session
from tests.gateway.fixtures.storage_handles import storage_handle

MEETING_TEXT = "quarterly pricing decision: raise tier two by forty percent"


@pytest.fixture
def db(tmp_path):
    db = storage_handle(tmp_path)
    seed_session(db, "s_meet", "cli", title="pricing sync")
    seed_messages(db, "s_meet", {"role": "user", "content": MEETING_TEXT},
                  {"role": "assistant", "content": "noted the pricing decision"})
    db.sessions.end("s_meet", "compression")
    # Compression child carries the meeting forward; a /new-reset successor of it does not.
    seed_session(db, "s_meet_cont", "cli", parent_session_id="s_meet")
    seed_messages(db, "s_meet_cont", {"role": "user", "content": "follow up on the pricing decision summary"})
    seed_session(db, "s_plain", "cli", title="garden plans")
    seed_messages(db, "s_plain", {"role": "user", "content": "pricing decision for tomato seeds"},
                  {"role": "assistant", "content": "ok"})
    seed_session(db, "s_asker", "cli")
    seed_messages(db, "s_asker", {"role": "user", "content": "what was the pricing decision?"})
    return db


@pytest.fixture
def policy(db):
    mark_meeting(db, "s_meet", meeting_id="sync", workspace="group")


def test_browse_reaches_ordinary_chats_beyond_hidden_meetings(db, policy):
    for n in range(45):
        sid = f"private-{n}"
        seed_session(db, sid, "cli")
        seed_messages(db, sid, {"role": "user", "content": "private meeting"})
        mark_meeting(db, sid, meeting_id=sid, workspace="group")
    assert [row["session_id"] for row in _run(db)["results"]] == ["s_plain"]


def _run(db, **kw):
    return json.loads(sst.session_search(db=db, persistence=db, current_session_id="s_asker", **kw))


@pytest.mark.parametrize("query", ["pricing decision", "pricing sync", "forty OR zzzunmatched", "forty zzzunmatched"])
def test_automatic_recall_withholds_meeting_and_its_carriers(db, policy, query):
    """Keyword, title, any-term retry and browse: no snippet, title or id of the meeting lineage."""
    for out in (_run(db, query=query, detail="full", limit=10), _run(db)):
        assert out["success"] is True, out
        dumped = json.dumps({k: v for k, v in out.items() if k not in ("query", "relaxed_from")})
        for leaked in ("forty percent", "pricing sync", "s_meet", "summary"):
            assert leaked not in dumped, (query, out)
    assert {r["session_id"] for r in _run(db, query="pricing decision")["results"]} == {"s_plain"}


def test_explicit_access_stays_open_and_lineage_expansion_is_gated(db, policy):
    read = _run(db, session_id="s_meet")
    assert MEETING_TEXT in json.dumps(read)
    mid = read["messages"][0]["id"]
    assert _run(db, session_id="s_meet", around_message_id=mid)["success"] is True
    inside = _run(db, session_id="s_meet", query="pricing decision")
    assert {r["session_id"] for r in inside["results"]} == {"s_meet"}  # named session yes, its carrier child no
    from_child = _run(db, session_id="s_meet_cont", query="pricing decision")
    assert {r["session_id"] for r in from_child["results"]} == {"s_meet_cont"}


def test_policy_failure_withholds(db, monkeypatch):
    def broken(store, session_id, *, current_session_id=None):
        raise RuntimeError("policy store unavailable")
    monkeypatch.setattr(sst, "can_recall", broken)
    assert _run(db, query="pricing decision")["results"] == []
    assert _run(db)["results"] == []
    assert MEETING_TEXT in json.dumps(_run(db, session_id="s_meet"))
