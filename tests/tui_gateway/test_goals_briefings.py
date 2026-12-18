"""``goals.briefings`` / ``goals.brief.open``: resume a tracked goal's briefing from a chat it links.

Contract: the preferred report opens first; when it is gone the next readable one opens instead and
only that one is marked opened; a permission failure marks neither; a goal that does not link the
chat cannot be opened from it; without the goal dossier there are no briefings at all.
"""

from __future__ import annotations

import importlib
import os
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


def _chat(sid):
    from hermes_state import SessionDB

    db = SessionDB()
    try:
        db.create_session(sid, source="desktop")
    finally:
        db.close()


def _call(server, name, **params):
    return server._methods[name](7, params)


def test_no_briefings_without_the_goal_dossier(server, monkeypatch):
    from hermes_cli.goals import briefings, portfolio

    _chat("chat-a")
    portfolio.link_session(portfolio.track("Launch").id, "chat-a")
    monkeypatch.setattr(briefings, "_dossier", lambda: None)

    assert _call(server, "goals.briefings", session_id="chat-a")["result"] == {"goals": []}
    assert _call(server, "goals.brief.open", session_id="chat-a", goal_id="x")["error"]["code"] == 4041


def test_resume_falls_through_a_missing_report_and_a_permission_failure_marks_nothing(server, tmp_path):
    dossier = pytest.importorskip("hermes_cli.goals.dossier")
    from hermes_cli.goals import portfolio

    _chat("chat-a")
    _chat("chat-b")
    goal = portfolio.track("Launch")
    other = portfolio.track("Unrelated")
    portfolio.link_session(goal.id, "chat-a")
    portfolio.link_session(other.id, "chat-b")
    first, second = tmp_path / "week1.md", tmp_path / "week2.md"
    first.write_text("week one")
    second.write_text("week two")
    dossier.link(goal.id, f"report:{first}")
    dossier.link(goal.id, f"report:{second}")

    opened = _call(server, "goals.brief.open", session_id="chat-a", goal_id=goal.id, preferred=f"report:{first}")
    assert opened["result"]["text"] == "week one" and not opened["result"]["fell_through"]
    [row] = _call(server, "goals.briefings", session_id="chat-a")["result"]["goals"]
    assert row["resume"] == f"report:{first}"

    # The preferred report is gone: the next readable one opens, and only it is marked.
    first.unlink()
    opened = _call(server, "goals.brief.open", session_id="chat-a", goal_id=goal.id, preferred=row["resume"])
    assert opened["result"]["ref"] == f"report:{second}" and opened["result"]["fell_through"]
    marks = {r.ref: r.opened_at for r in dossier.refs(goal.id) if r.kind == "report"}

    # Unreadable preferred report: an error, and neither report's opened time moves.
    second.chmod(0)
    if os.access(second, os.R_OK):
        pytest.skip("running with permissions that ignore file modes")
    first.write_text("back")
    denied = _call(server, "goals.brief.open", session_id="chat-a", goal_id=goal.id, preferred=f"report:{second}")
    assert denied["error"]["code"] == 4091
    assert {r.ref: r.opened_at for r in dossier.refs(goal.id) if r.kind == "report"} == marks

    # Another goal's briefings cannot be opened from a chat it does not link.
    assert _call(server, "goals.brief.open", session_id="chat-a", goal_id=other.id)["error"]["code"] == 4041
