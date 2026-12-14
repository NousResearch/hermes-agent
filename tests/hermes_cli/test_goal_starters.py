"""Goal starters (``hermes goals start``): a vague ambition becomes a tracked goal with one first step.

Contracts: the starter asks one question and previews success, the first step and the data it
needs before anything is written; declining the first step keeps only the goal; a preview or a
cancelled prompt writes nothing; nothing is ever scheduled, booked or run.
"""

from __future__ import annotations

import argparse
import json
import sys

import pytest


@pytest.fixture
def home(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    return home


def _run(argv: list[str]) -> int:
    from hermes_cli.subcommands.goals import build_goals_parser

    parser = argparse.ArgumentParser()
    build_goals_parser(parser.add_subparsers())
    args = parser.parse_args(["goals", *argv])
    return args.func(args)


def test_writing_starter_offers_a_manual_step_and_declining_it_keeps_only_the_goal(home, monkeypatch, capsys):
    from hermes_cli.goals import portfolio

    answers, asked = iter(["", "y", "n"]), []
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr(sys.stdout, "isatty", lambda: True)
    monkeypatch.setattr("hermes_cli.cli_output.line_input", lambda text: asked.append(text) or next(answers))

    assert _run(["start", "writing"]) == 0

    out = capsys.readouterr().out
    assert len(asked) == 3 and "three 30-minute sessions" in asked[0]
    assert "First step: Write for 30 minutes once, at a time you choose" in out
    assert "does not read your calendar or reserve time" in out
    assert "First step not added" in out and "Nothing was scheduled or started." in out
    [goal] = portfolio.list_records(include_retired=True)
    assert (goal.title, goal.intent) == ("Make time for writing",
                                         "You write three 30-minute sessions a week, most weeks.")
    assert portfolio.rollup(goal.id) == {}
    assert [e.action for e in portfolio.history(goal.id)] == ["created"]
    assert not (home / "cron" / "jobs.json").exists() and not (home / "state.db").exists()
    assert not any(home.glob("sessions/*"))


def test_preview_and_cancel_write_nothing_and_accepting_adds_one_milestone(home, monkeypatch, capsys):
    from hermes_cli.goals import portfolio

    assert _run(["start", "writing", "--answer", "two mornings", "--preview", "--json"]) == 0
    preview = json.loads(capsys.readouterr().out)
    assert preview["schedules_anything"] is False and preview["success"].startswith("You write two mornings")
    assert not (home / "goals").exists()

    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr(sys.stdout, "isatty", lambda: True)

    def interrupted(_text):
        raise KeyboardInterrupt

    monkeypatch.setattr("hermes_cli.cli_output.line_input", interrupted)
    assert _run(["start", "custom", "--title", "Finish the novel"]) == 130
    assert not (home / "goals").exists()
    assert capsys.readouterr().out.strip() == "Nothing was saved."

    assert _run(["start", "custom", "--title", "Finish the novel", "--answer", "A full draft exists",
                 "--first-step", "--json"]) == 0
    saved = json.loads(capsys.readouterr().out)
    goal, step = portfolio.get(saved["goal"]["id"]), portfolio.get(saved["first_step"]["id"])
    assert (goal.title, goal.intent, saved["scheduled_anything"]) == ("Finish the novel", "A full draft exists", False)
    assert (step.parent_id, step.title) == (goal.id, "Spend 15 minutes on the first piece of: Finish the novel")
    assert portfolio.rollup(goal.id) == {"active": 1}
    assert _run(["start", "custom", "--json"]) == 2
