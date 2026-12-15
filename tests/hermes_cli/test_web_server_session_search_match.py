"""GET /api/sessions/search says why each hit matched and which project owns it.

A sidebar result for an unloaded chat is built only from its search hit, so the hit must
carry what the loaded listing row would: the matched field (``id`` / ``title`` /
``message``), the matched words of a message hit as offsets into plain text (literal
``>>>`` / ``<<<`` or markup in the message stays text), and the chat's project membership
(``project_id`` tri-state plus the folder fields the sidebar infers a project from).

Real state.db, real route handler.
"""

import asyncio

import pytest

import hermes_cli.web_server_sessions as _web_server_sessions
import hermes_cli.web_routers.sessions as _rt_sessions
from persistence_assembly import open_persistence, profile_scope
from tests.fixtures.storage_holder import raw_holder
from tests.fixtures.storage_seed import seed_messages, seed_session


@pytest.fixture
def db(tmp_path, monkeypatch):
    with open_persistence(profile_scope(home=tmp_path)) as store:
        seed_session(store, "titled", "cli", model="m", title="Zephyr launch plan", cwd="/work/zephyr")
        seed_messages(store, "titled", {"role": "user", "content": "hello"})
        seed_session(store, "body", "cli", model="m", title="Weekly sync")
        seed_messages(store, "body", {
            "role": "assistant",
            "content": "keep >>>raw<<< text and <b>tags</b>; the zephyr route is open"})
        seed_session(store, "detached", "cli", model="m", title="Loose notes")
        seed_messages(store, "detached", {"role": "user", "content": "zephyr again"})
        raw_holder(store)._execute_write(lambda c: c.executemany(
            "UPDATE sessions SET project_id=? WHERE id=?", [("proj-a", "body"), ("", "detached")]))
        monkeypatch.setattr(_web_server_sessions, "_session_db_path_for_profile", lambda profile: tmp_path / "state.db")
        yield store


def _by_id(response):
    return {row["session_id"]: row for row in response["results"]}


def test_hits_name_the_matched_field_spans_and_project(db):
    rows = _by_id(asyncio.run(_rt_sessions.search_sessions(q="zephyr", limit=20)))

    assert rows["titled"]["match"] == "title"
    body = rows["body"]
    assert body["match"] == "message"
    # Literal marker text and markup survive as text; only the real match is a span.
    text = body["snippet_text"]
    assert ">>>raw<<<" in text and "<b>tags</b>" in text
    assert [text[start:end] for start, end in body["snippet_spans"]] == ["zephyr"]

    # Membership travels with the hit: explicit id, explicit detach (""), folder-infer (None + cwd).
    assert body["project_id"] == "proj-a"
    assert rows["detached"]["project_id"] == ""
    assert rows["titled"]["project_id"] is None and rows["titled"]["cwd"] == "/work/zephyr"


def test_pasted_session_id_resolves_first_as_an_id_match(db):
    results = asyncio.run(_rt_sessions.search_sessions(q="detached", limit=20))["results"]
    assert results[0]["session_id"] == "detached"
    assert results[0]["match"] == "id"
