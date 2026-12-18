"""``goals.briefings`` / ``goals.brief.open``: resume a tracked goal's briefing from a chat it links.

Contract: opening reads without marking; only a confirm with that open's receipt (same chat and goal,
once) marks the report it read, so a reply lost before the viewer showed it marks nothing. The
preferred report opens first; when it is gone the next readable one opens instead; a permission
failure marks nothing; a goal that does not link the chat cannot be opened from it; without the goal
dossier there are no briefings at all.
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


def _marks(dossier, goal_id):
    return {r.ref: r.opened_at for r in dossier.refs(goal_id) if r.kind == "report"}


def test_only_a_confirmed_open_marks_and_a_lost_reply_or_refused_read_marks_nothing(server, tmp_path):
    dossier = pytest.importorskip("hermes_cli.goals.dossier")
    if not hasattr(dossier, "read_briefing"):
        pytest.skip("goal dossier without read_briefing")
    from hermes_cli.goals import portfolio

    _chat("chat-a")
    _chat("chat-b")
    goal = portfolio.track("Launch")
    other = portfolio.track("Unrelated")
    portfolio.link_session(goal.id, "chat-a")
    portfolio.link_session(goal.id, "chat-b")
    portfolio.link_session(other.id, "chat-b")
    first, second = tmp_path / "week1.md", tmp_path / "week2.md"
    first.write_text("week one")
    second.write_text("week two")
    dossier.link(goal.id, f"report:{first}")
    dossier.link(goal.id, f"report:{second}")

    # Lost reply: the read happened, the viewer never confirmed, nothing is marked.
    lost = _call(server, "goals.brief.open", session_id="chat-a", goal_id=goal.id, preferred=f"report:{first}")
    assert lost["result"]["text"] == "week one"
    assert all(v is None for v in _marks(dossier, goal.id).values())

    # A receipt is bound to its chat and goal, and works once.
    opened = _call(server, "goals.brief.open", session_id="chat-a", goal_id=goal.id, preferred=f"report:{first}")
    receipt = opened["result"]["receipt"]
    assert _call(server, "goals.brief.confirm", session_id="chat-b", goal_id=goal.id, receipt=receipt)["error"]["code"] == 4041
    assert _call(server, "goals.brief.confirm", session_id="chat-a", goal_id=goal.id, receipt=lost["result"]["receipt"] + "x")["error"]["code"] == 4041
    assert all(v is None for v in _marks(dossier, goal.id).values())
    confirmed = _call(server, "goals.brief.confirm", session_id="chat-a", goal_id=goal.id, receipt=receipt)["result"]
    assert confirmed["ref"] == f"report:{first}"
    assert _call(server, "goals.brief.confirm", session_id="chat-a", goal_id=goal.id, receipt=receipt)["error"]["code"] == 4041
    [row] = _call(server, "goals.briefings", session_id="chat-a")["result"]["goals"]
    assert row["resume"] == f"report:{first}"

    # Fallback: the preferred report is gone, the next readable one is read; confirming marks only it.
    first.unlink()
    marked = _marks(dossier, goal.id)
    opened = _call(server, "goals.brief.open", session_id="chat-a", goal_id=goal.id, preferred=row["resume"])
    assert opened["result"]["ref"] == f"report:{second}" and opened["result"]["fell_through"]
    assert _marks(dossier, goal.id) == marked
    _call(server, "goals.brief.confirm", session_id="chat-a", goal_id=goal.id, receipt=opened["result"]["receipt"])
    after = _marks(dossier, goal.id)
    assert after[str(second)] is not None and after[str(first)] == marked[str(first)]

    # Unreadable preferred report: an error, no receipt, and no mark moves.
    second.chmod(0)
    if os.access(second, os.R_OK):
        pytest.skip("running with permissions that ignore file modes")
    first.write_text("back")
    denied = _call(server, "goals.brief.open", session_id="chat-a", goal_id=goal.id, preferred=f"report:{second}")
    assert denied["error"]["code"] == 4091 and "marked" not in denied["error"]["message"]
    assert _marks(dossier, goal.id) == after

    # Another goal's briefings cannot be opened from a chat it does not link.
    assert _call(server, "goals.brief.open", session_id="chat-a", goal_id=other.id)["error"]["code"] == 4041
