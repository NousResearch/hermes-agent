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
    assert sorted(items) == sorted([
        ("document", str(report), "made"), ("video", str(clip), "made"),
        ("image", str(chart), "made"), ("image", str(poster), "made")])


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
