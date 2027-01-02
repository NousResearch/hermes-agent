"""The Library's per-chat item cache through real requests against temporary profile stores."""

from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from hermes_cli import library_items_cache
from persistence.conversation.messages import NewMessage
from persistence_assembly import open_persistence, profile_scope
from tests.fixtures.storage_seed import seed_session

ITEM = {
    "kind": "file",
    "value": "/work/report.md",
    "label": "report.md",
    "timestamp": 5000.0,
    "on_user_device": False,
    "explicit": False,
}


def _say(store, session_id, text):
    store.messages.append_batch(session_id, [NewMessage.from_live({"role": "assistant", "content": text})])


@pytest.fixture
def library(tmp_path, monkeypatch):
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    from hermes_cli.web_routers.library_items import router

    app = FastAPI()
    app.include_router(router)
    with open_persistence(profile_scope(home=home)) as db:
        seed_session(db, "chat", "desktop")
        _say(db, "chat", "MEDIA:/work/report.md")
        with TestClient(app) as client:
            yield db, client, home


def _get(client, session_id="chat", version=3):
    return client.get(f"/api/sessions/{session_id}/library-items", params={"version": version})


def _put(client, revision, session_id="chat", **extra):
    return client.put(f"/api/sessions/{session_id}/library-items",
                      json={"version": 3, "revision": revision, "items": [ITEM], **extra})


def test_items_answer_until_the_transcript_changes(library):
    db, client, _ = library
    first = _get(client).json()
    assert first["items"] is None
    assert _put(client, first["revision"], indexed_count=1, last_row_id=7).json() == {"stored": True}

    kept = _get(client).json()
    assert kept["items"] == [ITEM]
    assert (kept["indexed_count"], kept["last_row_id"]) == (1, 7)
    # Another extractor's list is not this one's.
    assert _get(client, version=4).json()["items"] is None

    _say(db, "chat", "MEDIA:/work/second.md")
    changed = _get(client).json()
    assert changed["items"] is None
    assert changed["revision"] != first["revision"]
    # A slow client that read the old transcript cannot file it as the new one's.
    assert _put(client, first["revision"]).status_code == 409


def test_unknown_chats_and_oversized_lists_leave_nothing_on_disk(library):
    _, client, home = library
    revision = _get(client).json()["revision"]
    assert _get(client, "missing").status_code == 404
    assert _put(client, revision, "missing").status_code == 404
    assert _put(client, revision, items=[ITEM] * 401).status_code == 422
    assert _put(client, revision, items=[{**ITEM, "value": "x" * 2049}]).status_code == 422
    assert not (home / "cache" / "library_items").exists()


def test_deleting_a_chat_removes_its_items(library):
    from session_retention import after_sessions_removed

    db, client, home = library
    assert _put(client, _get(client).json()["revision"]).status_code == 200
    kept = home / "cache" / "library_items"
    assert len(list(kept.iterdir())) == 1
    after_sessions_removed(db, home, ["chat"], reason="delete")
    assert list(kept.iterdir()) == []


def test_the_oldest_entries_go_past_the_cap(tmp_path, monkeypatch):
    import os

    monkeypatch.setattr(library_items_cache, "MAX_ENTRIES", 2)
    for age, name in enumerate(("a", "b", "c")):
        library_items_cache.write_entry(tmp_path, name, {"version": 1, "revision": "r", "items": []})
        path = library_items_cache._entry_path(tmp_path, name)
        if path.exists():
            os.utime(path, (1000 + age, 1000 + age))
    held = [name for name in "abc" if library_items_cache.read_entry(tmp_path, name, version=1, revision="r")]
    assert held == ["b", "c"]


def test_the_single_chat_delete_route_clears_the_entry(tmp_path, monkeypatch):
    """The desktop's ``DELETE /api/sessions/{id}`` bypasses ``after_sessions_removed``: it must still forget the
    chat's Library items, or a later Library pass serves the deleted chat's files forever."""
    import asyncio
    from types import SimpleNamespace

    import httpx
    from gateway.session_authority import LiveSession, SessionAuthority
    from hermes_cli import web_server
    from hermes_cli.web_routers.sessions import manage_router
    from tests.gateway.fixtures.storage_handles import storage_handle

    monkeypatch.setattr(web_server, "_SESSION_TOKEN", "fixture-token")
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    app = FastAPI()
    app.state.auth_required = False
    app.include_router(manage_router)
    with open_persistence(profile_scope(home=tmp_path)) as store:
        seed_session(store, "chat", "desktop")
        epoch = store.runtime.begin_epoch(instance_id="owner")
        authority = SessionAuthority(
            SimpleNamespace(_draining=False), profile_id=str(tmp_path), instance_id="owner",
            epoch=epoch, persistence=storage_handle(tmp_path))
        authority.sessions["chat"] = LiveSession(None, "route")
        app.state.session_authority = authority
        library_items_cache.write_entry(tmp_path, "chat", {"version": 3, "revision": "r", "items": [ITEM]})
        kept = tmp_path / "cache" / "library_items"
        assert len(list(kept.iterdir())) == 1

        async def delete():
            async with httpx.AsyncClient(
                    transport=httpx.ASGITransport(app=app), base_url="http://localhost",
                    headers={"Authorization": "Bearer fixture-token"}) as client:
                return await client.delete(
                    "/api/sessions/chat",
                    params={"request_id": "delete", "expected_revision": 0, "expected_generation": 0})

        deleted = asyncio.run(delete())

        assert deleted.status_code == 200, deleted.text
        assert deleted.json()["deleted_ids"] == ["chat"]
        assert list(kept.iterdir()) == []


def test_the_revision_covers_the_rows_an_overflow_reset_still_shows(library, monkeypatch):
    """The Desktop reads a DISPLAY page across an overflow reset, so the revision must count those earlier
    rows: a change there refuses the kept list instead of serving items from a transcript that moved."""
    from persistence.sqlite.conversation._store import messages as store_messages

    db, client, _ = library
    seed_session(db, "parent", "cli")
    _say(db, "parent", "MEDIA:/work/before.md")
    db.sessions.end("parent", "session_reset")
    seed_session(db, "child", "desktop", parent_session_id="parent")
    # A real reset proves out of room through its admission ledger; the lineage rule under test is this hop.
    monkeypatch.setattr(store_messages, "is_overflow_reset", lambda *_args: True)

    first = _get(client, "child").json()
    assert _put(client, first["revision"], "child").json() == {"stored": True}

    _say(db, "parent", "MEDIA:/work/after.md")

    changed = _get(client, "child").json()
    assert changed["revision"] != first["revision"]
    assert changed["items"] is None
