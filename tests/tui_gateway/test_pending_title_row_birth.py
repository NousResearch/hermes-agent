"""Regression for #148805: a create-time title lands with the session's row, not after turn 1.

Bot Mode resolves its canonical chat by exact title. ``session.create {title, hidden}`` defers both to
``_ensure_session_db_row`` (the first prompt); the title used to wait for the turn to complete, so between
the first prompt and the first reply the chat existed but could not be found by name, and opening the bot
again in that window started a fresh chat.
"""

import pytest
import tui_gateway.server as srv
from persistence_assembly import open_persistence, profile_scope
from tests.fixtures.storage_read import session_row


@pytest.fixture
def db(tmp_path, monkeypatch):
    with open_persistence(profile_scope(home=tmp_path)) as db:
        monkeypatch.setattr(srv, "_get_db", lambda: db)
        monkeypatch.setattr(srv, "_schedule_agent_build", lambda sid: None)
        monkeypatch.setattr(srv, "_schedule_session_cap_enforcement", lambda: None)
        yield db


@pytest.fixture
def create():
    sids = []

    def _create(params):
        created = srv._methods["session.create"](1, params)
        assert "error" not in created, created
        sids.append(created["result"]["session_id"])
        return srv._sessions[sids[-1]]

    yield _create
    for sid in sids:
        srv._sessions.pop(sid, None)


def test_canonical_chat_resolves_by_title_from_its_first_prompt(db, create):
    session = create({"title": "Bot Chat", "hidden": True})
    key = session["session_key"]

    assert srv._ensure_session_db_row(session)  # prompt.submit: no turn has completed yet

    row = session_row(db, key)
    assert (row["title"], row["hidden"]) == ("Bot Chat", 1)
    assert db.sessions.get_by_title("Bot Chat").session_id == key
    assert session["pending_title"] is None


def test_a_title_held_by_another_session_is_dropped_at_row_birth(db, create):
    holder = create({"title": "Planning", "hidden": True})
    assert srv._ensure_session_db_row(holder)
    session = create({"title": "Planning"})

    assert srv._ensure_session_db_row(session)  # the row is still written; only the title is refused

    assert session_row(db, session["session_key"])["title"] is None
    assert session["pending_title"] is None  # dropped, not retried every turn; auto-title takes over
    assert session_row(db, holder["session_key"])["title"] == "Planning"
