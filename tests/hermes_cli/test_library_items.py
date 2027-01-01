"""The Library's list of what Hermes made, over ``GET /api/profiles/library-items``."""
from __future__ import annotations

import json

import pytest
from starlette.testclient import TestClient


@pytest.fixture
def library(tmp_path, monkeypatch, _isolate_hermes_home):
    from hermes_cli import profiles
    from hermes_cli.web_routers import profiles as profiles_routes
    from hermes_cli.web_server import _SESSION_HEADER_NAME, _SESSION_TOKEN, app
    from hermes_constants import get_hermes_home
    from persistence_assembly import open_persistence, profile_scope
    from tests.fixtures.storage_seed import seed_messages, seed_session

    home = get_hermes_home()
    (home / "config.yaml").write_text("{}\n", encoding="utf-8")
    monkeypatch.setattr(profiles, "_get_default_hermes_home", lambda: home)
    monkeypatch.setattr(profiles, "_get_profiles_root", lambda: home / "profiles")
    # Each request reads the store: the test changes it between requests faster than the burst cache lets go.
    monkeypatch.setattr(profiles_routes, "_SIDEBAR_CACHE_TTL_SECONDS", 0)
    http = TestClient(app)
    http.headers[_SESSION_HEADER_NAME] = _SESSION_TOKEN

    def chat(session_id, *messages, source="desktop", **fields):
        with open_persistence(profile_scope(home=home)) as store:
            if store.sessions.get(session_id) is None:
                seed_session(store, session_id, source, **fields)
            seed_messages(store, session_id, *messages)

    def listed(**headers):
        response = http.get("/api/profiles/library-items", headers=headers)
        body = response.json() if response.status_code == 200 else {"items": []}
        return response, [(item["kind"], item["value"], item["session_id"]) for item in body["items"]]

    return chat, listed, tmp_path


def _call(name, arguments, call_id="call_1"):
    return {"role": "assistant", "content": "", "tool_calls": [
        {"id": call_id, "type": "function", "function": {"name": name, "arguments": json.dumps(arguments)}}]}


def test_lists_what_a_reply_delivered_or_named_as_made_and_what_a_generation_tool_made(library):
    chat, listed, tmp = library
    report, chart, clip, poster = (tmp / name for name in ("report.pdf", "chart.png", "clip.mp4", "poster.png"))
    for made in (report, chart, clip, poster):
        made.write_bytes(b"made")
    chat(
        "made", {"role": "user", "content": f"Here is my photo ![me]({tmp}/pasted.png) and MEDIA:{tmp}/mine.png"},
        {"role": "assistant", "content": f"Saved the report to {report}.\nMEDIA:{clip}\nSee [the chart](#media:{chart})."},
        {"role": "assistant", "content": "MEDIA:~/out/brief.md"},
        # A recording the speech tool made: the reply left its path out, so the gateway added the delivery.
        {"role": "assistant", "content": "Here is the recording.",
         "display_metadata": {"auto_media_suffix": f"\nMEDIA:{tmp}/voice.ogg"}},
        _call("image_generate", {"prompt": "a poster"}),
        {"role": "tool", "tool_call_id": "call_1", "tool_name": "image_generate",
         "content": json.dumps({"success": True, "image": str(poster)})},
        title="Quarterly report")
    chat(
        "not-made",
        {"role": "assistant", "content": f"I read {tmp}/notes.md and https://example.com/guide.pdf, then edited it."},
        _call("browser_vision", {"question": "what is on screen"}),
        {"role": "tool", "tool_call_id": "call_1", "tool_name": "browser_vision",
         "content": f"Screenshot path: {tmp}/shot.png"},
        _call("write_file", {"path": f"{tmp}/edited.py", "content": "x"}, "call_2"),
        {"role": "tool", "tool_call_id": "call_2", "tool_name": "write_file",
         "content": json.dumps({"files_modified": [f"{tmp}/edited.py"]})})
    chat("scheduled", {"role": "assistant", "content": f"MEDIA:{tmp}/nightly.pdf"}, source="cron")

    response, items = listed()

    assert response.status_code == 200
    # A path delivered from the home folder keeps its spelling: what a person hid or starred is found by it.
    assert sorted(items) == sorted([
        ("document", str(report), "made"), ("video", str(clip), "made"),
        ("image", str(chart), "made"), ("image", str(poster), "made"), ("document", "~/out/brief.md", "made"), ("file", f"{tmp}/voice.ogg", "made")])


def test_an_unchanged_list_answers_304_and_a_file_gone_from_this_disk_stays_listed(library):
    chat, listed, tmp = library
    (tmp / "kept.csv").write_text("a,b\n", encoding="utf-8")
    chat("first", {"role": "assistant", "content": f"MEDIA:{tmp}/kept.csv\nMEDIA:/workspace/in-a-container/table.csv"})

    first, _items = listed()
    again, _items = listed(**{"If-None-Match": first.headers["ETag"]})
    assert (first.status_code, again.status_code, again.content) == (200, 304, b"")
    assert {item["value"]: item.get("missing", False) for item in first.json()["items"]} == {
        f"{tmp}/kept.csv": False, "/workspace/in-a-container/table.csv": True}

    chat("first", {"role": "assistant", "content": f"Wrote the summary to {tmp}/summary.md"})
    changed, items = listed(**{"If-None-Match": first.headers["ETag"]})
    assert changed.status_code == 200
    assert ("document", f"{tmp}/summary.md", "first") in items and len(items) == 3


def test_deleting_a_chat_removes_its_items(library, monkeypatch):
    from hermes_cli import library_items
    from hermes_constants import get_hermes_home
    from persistence_assembly import open_persistence, profile_scope
    from session_retention import after_sessions_removed

    chat, listed, tmp = library
    chat("gone", {"role": "assistant", "content": f"MEDIA:{tmp}/private-plan.pdf"})
    chat("stays", {"role": "assistant", "content": f"MEDIA:{tmp}/handbook.pdf"})
    listed()
    home = get_hermes_home()
    kept = home / "cache" / "library_items.json"
    assert "private-plan.pdf" in kept.read_text(encoding="utf-8")
    transcripts = home / "sessions"
    transcripts.mkdir(exist_ok=True)

    def delete(session_id):
        (transcripts / f"session_{session_id}.json").write_text("{}", encoding="utf-8")
        with open_persistence(profile_scope(home=home)) as store:
            after_sessions_removed(store, home, [session_id], reason="delete", sessions_dir=transcripts)
        return (transcripts / f"session_{session_id}.json").exists()

    # The chat's file names leave the disk with it, before anyone opens the Library again.
    assert delete("gone") is False
    assert "private-plan.pdf" not in kept.read_text(encoding="utf-8")
    assert "handbook.pdf" in kept.read_text(encoding="utf-8")

    # A list that will not be written again is removed whole, and the delete's other clean-up still runs.
    monkeypatch.setattr(library_items, "atomic_json_write", lambda *_args, **_kwargs: (_ for _ in ()).throw(OSError("disk full")))
    assert delete("stays") is False
    assert not kept.exists()


def test_the_single_chat_delete_route_clears_the_entry(tmp_path, monkeypatch):
    """The desktop's ``DELETE /api/sessions/{id}`` bypasses ``after_sessions_removed``: it must still forget the
    chat's Library items, or the kept list names the deleted chat's files until the Library is next opened."""
    import asyncio
    from types import SimpleNamespace

    import httpx
    from fastapi import FastAPI
    from gateway.session_authority import LiveSession, SessionAuthority
    from hermes_cli import web_server
    from hermes_cli.web_routers.sessions import manage_router
    from persistence_assembly import open_persistence, profile_scope
    from tests.fixtures.storage_seed import seed_session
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
        kept = tmp_path / "cache" / "library_items.json"
        kept.parent.mkdir(exist_ok=True)
        item = {"kind": "document", "value": "/work/private-plan.pdf", "message_id": 1, "timestamp": 5.0, "local": True}
        kept.write_text(json.dumps({"version": 1, "chats": {
            "chat": {"revision": [["chat"], 1, 5.0], "items": [item]},
            "other": {"revision": [["other"], 1, 5.0], "items": [{**item, "value": "/work/handbook.pdf"}]}}}), encoding="utf-8")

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
        assert list(json.loads(kept.read_text(encoding="utf-8"))["chats"]) == ["other"]
