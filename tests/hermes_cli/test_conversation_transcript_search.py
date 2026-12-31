"""One conversation's stored-transcript search and the jump to a hit, across its compression lineage."""

from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from persistence.conversation.messages import NewMessage
from persistence_assembly import open_persistence, profile_scope
from tests.fixtures.storage_holder import raw_holder
from tests.fixtures.storage_read import transcript_rows
from tests.fixtures.storage_seed import seed_messages, seed_session, settle_claim


def _append(store, session_id, messages):
    store.messages.append_batch(session_id, [NewMessage.from_live(message) for message in messages])


def _compact(store, session_id):
    """Archive the live rows and re-write them as the new generation (a protected-tail copy each)."""
    live = [{key: row[key] for key in ("role", "content", "timestamp", "tool_call_id", "message_uid")}
            for row in transcript_rows(store, session_id)]
    store.messages.compact(session_id, [NewMessage.from_live(message) for message in live])


@pytest.fixture
def stores(tmp_path, monkeypatch):
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    home = tmp_path / ".hermes"
    work = home / "profiles" / "work"
    work.mkdir(parents=True)
    monkeypatch.setenv("HERMES_HOME", str(home))
    from hermes_cli.web_routers.sessions import manage_router

    app = FastAPI()
    app.include_router(manage_router)
    with open_persistence(profile_scope(home=home)) as db, open_persistence(profile_scope(home=work)) as other:
        with TestClient(app) as client:
            yield {"default": db, "work": other}, client


def _search_all(client, profile, query):
    hits, offset = [], 0
    while True:
        page = client.get("/api/sessions/root/messages/search", params={
            "profile": profile, "q": query, "limit": 1, "offset": offset})
        assert page.status_code == 200, page.text
        body = page.json()
        assert (body["session_id"], body["profile"]) == ("tip", profile)
        hits += body["results"]
        if not body["pagination"]["has_more"]:
            return hits
        offset = body["pagination"]["next_offset"]


def test_search_covers_the_owned_lineage_once_per_message_and_every_hit_jumps(stores):
    dbs, client = stores
    for name, db in dbs.items():
        seed_session(db, "root", "desktop")
        _append(db, "root", [{"role": "user", "content": f"{name} needle ask", "timestamp": 1},
                             {"role": "assistant", "content": f"{name} needle answer", "timestamp": 2}])
        db.sessions.end("root", "compression")
        seed_session(db, "tip", "desktop", parent_session_id="root")
        _append(db, "tip", [{"role": "user", "content": f"{name} recent ask", "timestamp": 3},
                            {"role": "assistant", "content": f"{name} recent answer", "timestamp": 4},
                            # Past the word index's tool prefix: only the full-body route finds it.
                            {"role": "tool", "content": "x " * 40000 + f"{name} needle tail", "timestamp": 5,
                             "tool_call_id": "call-1"}])
        _compact(db, "tip")  # every tip message now has an archived original and a live copy
        seed_session(db, "unrelated", "desktop")
        seed_messages(db, "unrelated", {"role": "user", "content": "needle unrelated"})
        seed_session(db, "child", "tool", parent_session_id="tip")
        seed_messages(db, "child", {"role": "user", "content": "needle child"})
        rewound, = seed_messages(db, "tip", {"role": "assistant", "content": "needle rewound", "timestamp": 6})
        raw_holder(db)._execute_write(
            lambda conn, row=rewound: conn.execute("UPDATE messages SET active = 0, compacted = 0 WHERE id = ?", (row,)))
    for name in ("default", "work", "default"):
        hits = _search_all(client, name, "needle")
        assert [hit["role"] for hit in hits] == ["user", "assistant", "tool"]
        assert len({hit["row_id"] for hit in hits}) == 3
        assert all(name in hit["snippet"] for hit in hits)
        for hit in hits:
            jump = client.get("/api/sessions/root/messages/match", params={
                "profile": name, "row_id": hit["row_id"], "limit": 2})
            assert jump.status_code == 200, jump.text
            body = jump.json()
            assert body["messages"][0]["id"] == body["pagination"]["row_id"] == hit["row_id"]
            assert len(body["messages"]) <= 2 and body["pagination"]["total"] == 5
        absent = client.get("/api/sessions/root/messages/search", params={"profile": name, "q": "absent"})
        assert absent.json()["results"] == []


def test_a_hit_on_an_archived_copy_jumps_to_its_shown_row_and_foreign_rows_are_refused(stores):
    dbs, client = stores
    db = dbs["default"]
    seed_session(db, "chat", "desktop")
    _append(db, "chat", [{"role": "user", "content": "retained needle", "timestamp": 1},
                         {"role": "assistant", "content": "needle answer", "timestamp": 2},
                         *[{"role": "assistant", "content": f"step {i}", "timestamp": i + 3} for i in range(150)]])
    original = transcript_rows(db, "chat")[0]["id"]
    _compact(db, "chat")
    hits = client.get("/api/sessions/chat/messages/search?q=needle").json()["results"]
    assert len(hits) == 2 and original not in {hit["row_id"] for hit in hits}
    jump = client.get(f"/api/sessions/chat/messages/match?row_id={original}")
    assert jump.status_code == 200, jump.text
    body = jump.json()
    assert body["messages"][0]["id"] == body["pagination"]["row_id"] == hits[0]["row_id"]
    assert len(body["messages"]) == 120 and body["pagination"]["has_newer"] is True
    seed_session(db, "foreign", "desktop")
    foreign, = seed_messages(db, "foreign", {"role": "user", "content": "foreign needle"})
    assert client.get(f"/api/sessions/chat/messages/match?row_id={foreign}").status_code == 404
    assert client.get("/api/sessions/missing/messages/search?q=needle").status_code == 404
    assert client.get("/api/sessions/chat/messages/search?limit=101&q=needle").status_code == 422


def test_search_reaches_the_messages_shown_from_before_an_overflow_reset(stores):
    """A chat Hermes itself emptied at its context limit still shows its earlier messages, so search finds them."""
    dbs, client = stores
    db, fresh = dbs["default"], "20261230_120000_abcdef12"
    seed_session(db, "full", "desktop", chat_id="full")
    seed_messages(db, "full", {"role": "user", "content": "needle before the reset", "timestamp": 1})
    epoch = db.runtime.begin_epoch(instance_id="overflow")
    db.admissions.admit(epoch=epoch, principal_id="user", session_id="full", request_id="turn", payload={"text": "go"})
    settle_claim(db, db.admissions.claim(epoch=epoch, session_id="full"), "failed",
                 {"result": {"session_id": "full", "failed": True, "compression_exhausted": True}})
    db.sessions.end("full", "session_reset")
    seed_session(db, fresh, "desktop", chat_id="full", parent_session_id="full", model_config={"_reset_from": "full"})
    seed_messages(db, fresh, {"role": "user", "content": "continue", "timestamp": 2})
    hit, = client.get(f"/api/sessions/{fresh}/messages/search?q=needle").json()["results"]
    jump = client.get(f"/api/sessions/{fresh}/messages/match?row_id={hit['row_id']}")
    assert jump.status_code == 200, jump.text
    assert [row["content"] for row in jump.json()["messages"]] == ["needle before the reset", "continue"]
