"""Tracked goals (``hermes goals``): kept, not run.

Contracts: tracking never starts a loop or touches a linked chat's ``/goal``; ideas stay tentative
until one explicit, idempotent promotion; milestones keep their own status and cannot swallow
their parent; retire/restore keeps history; a stale reorder is refused without losing a
concurrent edit.
"""

from __future__ import annotations

import pytest


@pytest.fixture
def portfolio(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    from hermes_cli.goals import manager
    from hermes_cli.goals import portfolio as module

    manager._DB_CACHE.clear()
    yield module
    manager._DB_CACHE.clear()


def test_tracking_and_retiring_never_touch_linked_loops(portfolio):
    from hermes_cli.goals import GoalState, load_goal, save_goal

    save_goal("chat-1", GoalState(goal="tidy the garage", status="paused", paused_reason="user-paused"))
    goal = portfolio.track("Clear the garage", intent="Room for a workbench")
    portfolio.link_session(goal.id, "chat-1")
    portfolio.link_session(goal.id, "chat-2")
    portfolio.set_status(goal.id, "paused")
    portfolio.retire(goal.id, "Selling the house")

    restored = portfolio.restore(goal.id)

    assert (restored.id, restored.status, restored.title) == (goal.id, "paused", "Clear the garage")
    assert portfolio.links(goal.id) == ["chat-1", "chat-2"]
    assert [e.action for e in portfolio.history(goal.id)] == [
        "created", "linked", "linked", "paused", "retired", "restored"]
    assert load_goal("chat-1").status == "paused"
    assert load_goal("chat-2") is None


def test_ideas_stay_tentative_until_one_promotion(portfolio):
    idea, _ = portfolio.propose("Trip to Lisbon", origin="radar", evidence="flight-search emails")

    assert portfolio.list_records(kind="goal") == []
    assert [i.id for i in portfolio.list_records(kind="idea")] == [idea.id]

    first, changed_first = portfolio.promote(idea.id)
    second, changed_second = portfolio.promote(idea.id)

    assert (changed_first, changed_second) == (True, False)
    goals = portfolio.list_records(kind="goal")
    assert [g.id for g in goals] == [idea.id] and first.id == second.id
    assert (goals[0].origin, goals[0].evidence) == ("radar", "flight-search emails")
    assert portfolio.list_records(kind="idea") == []


def test_adapter_source_is_kept_once_and_ids_match_only_literal_prefixes(portfolio):
    import importlib

    first, created = portfolio.propose("Trip to Lisbon", origin="radar task t-17", evidence="flight hold email",
                                       source_id="radar:task:t-17")
    portfolio = importlib.reload(portfolio)  # a new process reads the same store
    again, created_again = portfolio.propose("Lisbon trip", origin="radar task t-17", source_id="radar:task:t-17")
    goal, _ = portfolio.promote(first.id)
    after_promote, created_late = portfolio.propose("Lisbon", origin="radar task t-17", source_id="radar:task:t-17")

    assert (created, created_again, created_late) == (True, False, False)
    assert again.id == after_promote.id == goal.id == first.id and after_promote.kind == "goal"
    assert [(g.title, g.evidence) for g in portfolio.list_records()] == [("Trip to Lisbon", "flight hold email")]
    assert portfolio.list_records(kind="idea") == []
    for pattern in ("%", "_", "g%", "g-" + "_" * 8, "%" + first.id[-3:]):
        with pytest.raises(portfolio.PortfolioError):
            portfolio.get(pattern)


def test_linked_chat_shows_the_loop_where_compression_moved_it(portfolio, capsys):
    from hermes_cli.goals import GoalState, migrate_goal_to_session, save_goal
    from hermes_cli.goals.manager import _get_session_db
    from hermes_cli.subcommands.goals import cmd_goals
    from persistence.conversation.sessions import NewSession

    sessions = _get_session_db().sessions
    sessions.create(NewSession(session_id="20261207_101500_ab12cd", source="cli"))
    save_goal("20261207_101500_ab12cd", GoalState(goal="tidy the garage", status="paused"))
    goal = portfolio.track("Clear the garage")
    ns = __import__("argparse").Namespace
    cmd_goals(ns(goals_action="link", id=goal.id, session="20261207_101500"))  # the short id a chat prints
    sessions.end("20261207_101500_ab12cd", "compression")
    sessions.create(NewSession(session_id="20261207_113000_ef34gh", source="cli",
                               parent_session_id="20261207_101500_ab12cd"))
    migrate_goal_to_session("20261207_101500_ab12cd", "20261207_113000_ef34gh", reason="compression")
    capsys.readouterr()

    cmd_goals(ns(goals_action="show", id=goal.id, json=False))

    out = capsys.readouterr().out
    assert portfolio.links(goal.id) == ["20261207_101500_ab12cd"]
    assert "/goal loop paused: tidy the garage (continued in 20261207_113000_ef34gh)" in out


def test_export_snapshots_goals_db_while_another_writer_holds_it(tmp_path, monkeypatch):
    import sqlite3
    import tarfile
    from pathlib import Path

    from hermes_cli.goals import portfolio
    from hermes_cli.profiles import export_profile, import_profile

    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setenv("HERMES_HOME", str(home))
    kept = portfolio.track("Learn Portuguese")
    writer = sqlite3.connect(portfolio.portfolio_path(), isolation_level=None)
    writer.execute("BEGIN IMMEDIATE")  # another terminal mid-write: its rollback journal is on disk
    writer.execute("UPDATE goals SET title = 'half-written' WHERE id = ?", (kept.id,))
    assert portfolio.portfolio_path().with_name("portfolio.db-journal").exists()
    archive = tmp_path / "out" / "default.tar.gz"
    archive.parent.mkdir()

    try:
        export_profile("default", str(archive))
    finally:
        writer.execute("ROLLBACK")
        writer.close()
    with tarfile.open(archive) as tar:
        names = tar.getnames()
    imported = import_profile(str(archive), name="copy")
    monkeypatch.setenv("HERMES_HOME", str(imported))

    assert "default/goals/portfolio.db" in names and not [n for n in names if n.endswith("-journal")]
    db = sqlite3.connect(imported / "goals" / "portfolio.db")
    assert db.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
    assert [g.title for g in portfolio.list_records()] == ["Learn Portuguese"]


def test_retired_goal_keeps_its_active_descendants_listed(portfolio, capsys):
    import json

    from hermes_cli.subcommands.goals import build_goals_parser

    a = portfolio.track("House move")
    c = portfolio.track("Pack the kitchen", parent_id=a.id)
    e = portfolio.track("Buy boxes", parent_id=c.id)
    portfolio.retire(a.id, "Staying put")
    parser = __import__("argparse").ArgumentParser()
    build_goals_parser(parser.add_subparsers())

    assert [g.id for g in portfolio.list_records()] == [c.id, e.id]
    for argv in (["goals", "list"], ["goals", "list", "--json"]):
        args = parser.parse_args(argv)
        assert args.func(args) == 0
        out = capsys.readouterr().out
        assert "Buy boxes" in out and "Pack the kitchen" in out and "House move" not in out
    assert [g["id"] for g in json.loads(out)] == [c.id, e.id]


def test_milestones_keep_independent_status_and_refuse_cycles(portfolio):
    parent = portfolio.track("Run a marathon")
    a, b, c = (portfolio.track(t, parent_id=parent.id) for t in ("10k", "Half", "Shoes"))

    portfolio.set_status(a.id, "paused")

    assert [portfolio.get(x.id).status for x in (a, b, c)] == ["paused", "active", "active"]
    assert portfolio.get(parent.id).status == "active"
    assert portfolio.rollup(parent.id) == {"active": 2, "paused": 1}
    with pytest.raises(portfolio.PortfolioError):
        portfolio.set_parent(parent.id, a.id)
    with pytest.raises(portfolio.PortfolioError):
        portfolio.set_parent(parent.id, parent.id)
    assert portfolio.get(parent.id).parent_id is None


def test_stale_reorder_is_refused_and_keeps_concurrent_edit(portfolio):
    x, y, z = (portfolio.track(t) for t in ("X", "Y", "Z"))
    seen = [x.id, y.id, z.id]

    assert portfolio.reorder(z.id, "first", expect_order=seen) == [z.id, x.id, y.id]
    portfolio.edit(x.id, title="X renamed", expect_revision=x.revision)

    with pytest.raises(portfolio.PortfolioConflict) as conflict:
        portfolio.reorder(y.id, 0, expect_order=seen)

    assert conflict.value.current == [z.id, x.id, y.id]
    assert [g.title for g in portfolio.list_records()] == ["Z", "X renamed", "Y"]
    with pytest.raises(portfolio.PortfolioConflict):
        portfolio.edit(x.id, title="lost update", expect_revision=x.revision)


def test_keyboard_rank_paints_moves_and_reloads_on_conflict(portfolio):
    from hermes_cli.subcommands.goals import RankSession

    a, b, c = (portfolio.track(t) for t in ("A", "B", "C"))
    screen = RankSession(portfolio, None)
    screen.step(1), screen.step(1), screen.toggle(), screen.step(-1)

    assert [g.id for g in screen.rows] == [a.id, c.id, b.id]  # painted before it is written
    assert [g.id for g in portfolio.list_records()] == [a.id, b.id, c.id]
    screen.flush(), screen.step(-1), screen.flush()
    assert [g.id for g in portfolio.list_records()] == [c.id, a.id, b.id]

    portfolio.reorder(b.id, 0)  # another terminal reorders and renames while this screen is open
    portfolio.edit(a.id, title="A renamed")
    screen.step(1), screen.flush()

    assert [(g.id, g.title) for g in screen.rows] == [(b.id, "B"), (c.id, "C"), (a.id, "A renamed")]
    assert [g.id for g in portfolio.list_records()] == [b.id, c.id, a.id]
    assert not screen.holding and screen.rows[screen.cursor].id == c.id


def test_default_profile_export_carries_goals_and_ideas(tmp_path, monkeypatch):
    from pathlib import Path

    from hermes_cli.goals import portfolio
    from hermes_cli.profiles import export_profile, import_profile

    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setenv("HERMES_HOME", str(home))
    goal = portfolio.track("Learn Portuguese", intent="Order dinner in Lisbon")
    idea, _ = portfolio.propose("Weekend in Porto", origin="chat on Dec 10")
    archive = tmp_path / "out" / "default.tar.gz"
    archive.parent.mkdir()

    export_profile("default", str(archive))
    imported = import_profile(str(archive), name="copy")
    monkeypatch.setenv("HERMES_HOME", str(imported))

    assert [(g.id, g.intent) for g in portfolio.list_records()] == [(goal.id, "Order dinner in Lisbon")]
    assert [(i.id, i.origin) for i in portfolio.list_records(kind="idea")] == [(idea.id, "chat on Dec 10")]
