"""``goals.related``: the chats linked to the same tracked goal, read from explicit links only.

Contract: each linked chat comes back qualified by its profile and resolved by its exact stored id;
a chat that was removed reads ``available: false`` and is never swapped for another chat that took
its title; the RPC never creates a tracker for a profile that has none.
"""

from __future__ import annotations

import importlib
from unittest.mock import MagicMock, patch

import pytest


@pytest.fixture()
def server(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setattr("pathlib.Path.home", lambda: tmp_path)
    monkeypatch.setenv("HERMES_HOME", str(home))
    with patch.dict("sys.modules", {"hermes_cli.env_loader": MagicMock(), "hermes_cli.banner": MagicMock()}):
        mod = importlib.import_module("tui_gateway.server")
    monkeypatch.setattr(mod, "_hermes_home", home)
    yield mod


def _sessions(*titled):
    from hermes_state import SessionDB

    db = SessionDB()
    try:
        for sid, title in titled:
            db.create_session(sid, source="desktop")
            db.set_session_title(sid, title)
    finally:
        db.close()


def _related(server, sid):
    return server._methods["goals.related"](7, {"session_id": sid})


def test_a_removed_link_reads_unavailable_and_is_never_resolved_by_title(server):
    from hermes_cli.goals import portfolio
    from hermes_state import SessionDB

    _sessions(("chat-plan", "Plan the Lisbon trip"), ("chat-flights", "Book flights"))
    goal = portfolio.track("Lisbon in May")
    portfolio.link_session(goal.id, "chat-plan")
    portfolio.link_session(goal.id, "chat-flights")

    before = _related(server, "chat-plan")["result"]["goals"]
    assert [(g["id"], g["title"]) for g in before] == [(goal.id, "Lisbon in May")]
    assert [(c["session_id"], c["title"], c["available"], c["current"], c["profile"])
            for c in before[0]["chats"]] == [
        ("chat-plan", "Plan the Lisbon trip", True, True, "default"),
        ("chat-flights", "Book flights", True, False, "default"),
    ]
    # Reached from the other chat, the same objective lists the first one to return to.
    back = _related(server, "chat-flights")["result"]["goals"][0]["chats"]
    assert [(c["session_id"], c["current"]) for c in back] == [("chat-plan", False), ("chat-flights", True)]

    db = SessionDB()
    try:
        db.delete_session("chat-flights")
    finally:
        db.close()
    _sessions(("chat-imposter", "Book flights"))  # a new chat takes the removed chat's exact title

    after = _related(server, "chat-plan")["result"]["goals"][0]["chats"]
    assert [(c["session_id"], c["title"], c["available"]) for c in after] == [
        ("chat-plan", "Plan the Lisbon trip", True),
        ("chat-flights", "", False),
    ]


def test_a_profile_without_a_tracker_has_no_related_goals_and_gets_none_created(server):
    from hermes_cli.goals import portfolio

    _sessions(("chat-solo", "Solo"))

    assert _related(server, "chat-solo")["result"] == {"goals": []}
    assert not portfolio.portfolio_path().exists()
    assert _related(server, "")["error"]["code"] == 4001
