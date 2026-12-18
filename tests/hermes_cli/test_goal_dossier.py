"""Goal dossiers: typed links from a tracked goal to existing work.

Contracts: a link points at live work (chats, reports, board cards, scheduled jobs) and never
caches its content, so a report that becomes unreadable shows as unavailable; progress counts
dated milestones and confirmed outcomes once each, apart from loop activity; a briefing opens the
preferred report, falls back past a missing one, and is marked read only after a successful open;
retiring a goal stops only work confirmed as owned by it and not shared with another goal, and
records any write that failed.
"""

from __future__ import annotations

import errno
import os
import sqlite3

import pytest


@pytest.fixture
def goals(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    from hermes_cli.goals import dossier, manager
    from hermes_cli.goals import portfolio

    manager._DB_CACHE.clear()
    yield portfolio, dossier
    manager._DB_CACHE.clear()


def _chat(session_id: str) -> None:
    from hermes_cli.goals.manager import _get_session_db
    from persistence.conversation.sessions import NewSession

    _get_session_db().sessions.create(NewSession(session_id=session_id, source="cli"))


def _job(name: str) -> str:
    from cron.jobs import create_job

    return create_job(prompt=f"check {name}", schedule="every 1d", name=name)["id"]


@pytest.mark.platforms("posix")
def test_dossier_links_sessions_and_a_report_and_never_shows_revoked_content(goals, tmp_path):
    portfolio, dossier = goals
    goal = portfolio.track("Ship the garden plan")
    _chat("chat-a")
    _chat("chat-b")
    report = tmp_path / "soil-report.md"
    report.write_text("pH 6.5, add compost", encoding="utf-8")

    dossier.link(goal.id, "chat-a")
    dossier.link(goal.id, "session:chat-b")
    dossier.link(goal.id, f"report:{report}")
    with pytest.raises(portfolio.PortfolioError):
        dossier.link(goal.id, "chat-from-another-agent")  # owner check: not a chat of this profile

    views = {v.ref.kind + ":" + v.ref.ref: v for v in dossier.inspect_all(goal.id)}
    assert set(views) == {"session:chat-a", "session:chat-b", f"report:{report}"}
    assert views[f"report:{report}"].available

    os.chmod(report, 0)
    try:
        if os.access(report, os.R_OK):
            pytest.skip("running as a user that ignores file modes")
        revoked = next(v for v in dossier.inspect_all(goal.id) if v.ref.kind == "report")
    finally:
        os.chmod(report, 0o600)
    assert not revoked.available and "access" in revoked.state
    assert "compost" not in repr(revoked)
    assert any(text.startswith("linked") and "soil-report.md" in text for _, text in dossier.recent_updates(goal.id))


def test_automatic_progress_keys_keep_distinct_outcomes_and_deduplicate_replays(goals):
    portfolio, dossier = goals
    goal = portfolio.track("Report")
    for summary in ("发布报告", "收到回复", "weekly " * 12 + "first", "weekly " * 12 + "second"):
        entry, created = dossier.record_progress(goal.id, summary)
        assert created
        repeat, created = dossier.record_progress(goal.id, "  " + summary.upper())
        assert not created and repeat.key == entry.key


@pytest.mark.platforms("posix")
def test_detaching_a_replaced_report_never_detaches_its_new_target(goals, tmp_path):
    portfolio, dossier = goals
    goal = portfolio.track("Report")
    original, other = tmp_path / "report.md", tmp_path / "other.md"
    for path in (original, other):
        path.write_text("report", encoding="utf-8")
        dossier.link(goal.id, f"report:{path}")
    original.unlink()
    original.symlink_to(other)
    dossier.resolve(goal.id, f"report:{original}", "detach")
    assert [ref.ref for ref in dossier.refs(goal.id)] == [str(other)]
    assert original.is_symlink() and other.is_file()


def test_failed_turns_leave_progress_and_a_replayed_milestone_counts_once(goals):
    portfolio, dossier = goals
    from hermes_cli.goals import GoalState, save_goal

    goal = portfolio.track("Learn to sail")
    _chat("chat-sail")
    dossier.link(goal.id, "chat-sail")
    save_goal("chat-sail", GoalState(goal="sail", turns_used=10, last_verdict="continue"))

    before = dossier.momentum(goal.id)
    assert (before.progress, before.activity_turns) == (0, 10)

    first, created = dossier.record_progress(goal.id, "Passed the dinghy course", key="dinghy", at=1_700_000_000)
    replay, created_again = dossier.record_progress(goal.id, "Passed the dinghy course", key="dinghy")
    assert (created, created_again) == (True, False) and replay.at == first.at
    assert dossier.momentum(goal.id).progress == 1

    dossier.correct_progress(goal.id, "dinghy", retracted=True)
    assert dossier.momentum(goal.id).progress == 0
    assert [e.retracted for e in dossier.progress_entries(goal.id)] == [True]


@pytest.mark.platforms("posix")
def test_briefing_falls_back_past_a_missing_report_and_permission_failure_marks_nothing(goals, tmp_path):
    portfolio, dossier = goals
    goal = portfolio.track("Plan the trip")
    preferred, fallback = tmp_path / "brief-1.md", tmp_path / "brief-2.md"
    preferred.write_text("week one", encoding="utf-8")
    fallback.write_text("week two", encoding="utf-8")
    dossier.link(goal.id, f"report:{fallback}")
    dossier.link(goal.id, f"report:{preferred}")

    preferred.unlink()
    os.chmod(fallback, 0)
    try:
        if os.access(fallback, os.R_OK):
            pytest.skip("running as a user that ignores file modes")
        with pytest.raises(dossier.BriefingError):
            dossier.open_briefing(goal.id, f"report:{preferred}")
        assert all(r.opened_at is None for r in dossier.refs(goal.id))
    finally:
        os.chmod(fallback, 0o600)

    # Reading for a viewer marks nothing until the viewer confirms it showed the text.
    _ref, text = dossier.read_briefing(goal.id, f"report:{preferred}")
    assert text == "week two" and all(r.opened_at is None for r in dossier.refs(goal.id))

    ref, text = dossier.open_briefing(goal.id, f"report:{preferred}")
    assert (ref.ref, text) == (str(fallback), "week two")
    opened = {r.ref: r.opened_at for r in dossier.refs(goal.id)}
    assert opened[str(fallback)] is not None and opened[str(preferred)] is None


def test_retiring_stops_only_owned_unshared_work_and_records_failed_writes(goals):
    portfolio, dossier = goals
    from cron.jobs import get_job, remove_job

    garden, budget = portfolio.track("Garden"), portfolio.track("Budget")
    owned, shared, linked, vanished = _job("water"), _job("weekly-review"), _job("news"), _job("gone")
    dossier.link(garden.id, f"job:{owned}", owned=True)
    dossier.link(garden.id, f"job:{shared}", owned=True)
    dossier.link(budget.id, f"job:{shared}")
    dossier.link(garden.id, f"job:{linked}")
    dossier.link(garden.id, f"job:{vanished}", owned=True)
    remove_job(vanished)
    from hermes_cli.kanban_db import create_task
    from hermes_cli.kanban_db_connect import connect_closing

    with connect_closing() as conn:
        card = create_task(conn, title="Build raised beds")
    dossier.link(garden.id, f"card:{card}", owned=True)
    card = f"default/{card}"

    outcomes = {o.ref.ref: o for o in dossier.retire(garden.id, "moved flat", pause_owned=True)}

    assert portfolio.get(garden.id).status == "retired"
    assert get_job(owned)["state"] == "paused"
    assert get_job(shared)["state"] != "paused" and outcomes[shared].action == "left" and budget.id in outcomes[shared].note
    assert get_job(linked)["state"] != "paused" and outcomes[linked].action == "left"
    assert outcomes[vanished].error
    after = {r.ref: r for r in dossier.refs(garden.id)}
    assert set(after) == {owned, shared, linked, vanished, card}
    assert after[vanished].last_error and after[owned].last_action == "paused"
    assert outcomes[card].action == "left" and dossier.inspect(after[card]).state == "card ready"
    with pytest.raises(portfolio.PortfolioError):  # shared work is never deleted from one goal
        dossier.resolve(garden.id, f"job:{shared}", "delete")
    assert get_job(shared) is not None and dossier.refs(garden.id)[1].last_error is None


def test_one_item_actions_refuse_shared_or_merely_linked_work_however_the_path_is_spelled(goals, tmp_path):
    portfolio, dossier = goals
    from cron.jobs import get_job

    garden, budget = portfolio.track("Garden"), portfolio.track("Budget")
    shared, linked = _job("weekly-review"), _job("news")
    dossier.link(garden.id, f"job:{shared}", owned=True)
    dossier.link(budget.id, f"job:{shared}")
    dossier.link(garden.id, f"job:{linked}")
    (tmp_path / "folder").mkdir()
    note = tmp_path / "note.md"
    note.write_text("shared plan", encoding="utf-8")
    dossier.link(garden.id, f"report:{note}", owned=True)
    dossier.link(budget.id, f"report:{tmp_path / 'folder' / '..' / 'note.md'}")

    for text, action in ((f"job:{shared}", "pause"), (f"job:{linked}", "pause"), (f"report:{note}", "delete")):
        with pytest.raises(portfolio.PortfolioError):
            dossier.resolve(garden.id, text, action)
    assert [(get_job(j) or {}).get("state") for j in (shared, linked)] == ["scheduled", "scheduled"]
    assert note.read_text(encoding="utf-8") == "shared plan"
    assert all(r.last_action is None for r in dossier.refs(garden.id))


def test_a_card_stays_on_its_board_and_recent_updates_show_real_changes(goals):
    portfolio, dossier = goals
    from hermes_cli.kanban_db import block_task, create_task, set_current_board
    from hermes_cli.kanban_db_boards import create_board
    from hermes_cli.kanban_db_connect import connect_closing

    goal = portfolio.track("Garden")
    with connect_closing() as conn:
        card = create_task(conn, title="Build raised beds")
    job = _job("water")
    dossier.link(goal.id, f"card:{card}")
    dossier.link(goal.id, f"job:{job}")

    create_board("allotment")
    set_current_board("allotment")  # the link keeps the board it was made on
    with connect_closing(board="default") as conn:
        block_task(conn, card, reason="waiting for timber")
    view = next(v for v in dossier.inspect_all(goal.id) if v.ref.kind == "card")
    assert (view.available, view.state) == (True, "card blocked")

    updates = [text for _, text in dossier.recent_updates(goal.id)]
    assert any(text.startswith("card Build raised beds: card blocked") for text in updates)
    assert any(text.startswith("job water: job scheduled") for text in updates)


def test_a_locked_check_spans_the_write_and_one_failed_save_does_not_stop_the_rest(goals, monkeypatch):
    portfolio, dossier = goals
    from cron import jobs

    garden = portfolio.track("Garden")
    broken, water = _job("feed"), _job("water")
    dossier.link(garden.id, f"job:{broken}", owned=True)
    dossier.link(garden.id, f"job:{water}", owned=True)
    real_pause, other_writer = jobs.pause_job, []

    def pause_job(job_id, **kwargs):
        try:  # another process trying to link or restore now must wait for this write
            with sqlite3.connect(portfolio.portfolio_path(), timeout=0) as conn:
                conn.execute("BEGIN IMMEDIATE")
            other_writer.append("got in")
        except sqlite3.OperationalError:
            other_writer.append("waited")
        if job_id == broken:
            raise OSError(errno.EFBIG, "File too large")
        return real_pause(job_id, **kwargs)

    monkeypatch.setattr(jobs, "pause_job", pause_job)
    outcomes = {o.ref.ref: o for o in dossier.retire(garden.id, pause_owned=True)}

    assert other_writer == ["waited", "waited"]
    assert outcomes[broken].action == "failed" and "File too large" in outcomes[broken].error
    assert outcomes[water].action == "paused" and jobs.get_job(water)["state"] == "paused"
    assert jobs.get_job(broken)["state"] == "scheduled"
    assert {r.ref: r.last_error for r in dossier.refs(garden.id)}[broken]


def test_an_impossible_progress_date_is_refused_before_anything_is_recorded(goals, capsys):
    portfolio, dossier = goals
    import argparse

    from hermes_cli.subcommands.goals import build_goals_parser

    goal = portfolio.track("Learn to sail")
    parser = argparse.ArgumentParser(prog="hermes")
    build_goals_parser(parser.add_subparsers())
    with pytest.raises(SystemExit) as exit_info:
        parser.parse_args(["goals", "progress", goal.id, "--add", "done", "--date", "2026-02-30"])
    assert exit_info.value.code == 2 and "not a date" in capsys.readouterr().err
    assert dossier.progress_entries(goal.id) == []
