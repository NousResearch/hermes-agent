"""brief-edition: steer one upcoming edition, keep per-story feedback reversible, and drop
items tied to a goal that has since closed."""
import json
import sys
from typing import Any

from cron import suggestions
from tests.skills.test_brief_edition_skill import Fixture, _run

STORIES = [
    {"id": "s1", "title": "Cup final moved to Sunday", "labels": ["sports"]},
    {"id": "s2", "title": "Council approves bike lanes", "labels": ["local"]},
    {"id": "s3", "title": "Marathon road closures", "labels": ["sports", "local"]},
    {"id": "s4", "title": "Library storytime for kids", "labels": ["family"]},
]
TEMPLATE = {"max_items": 4, "decide": [{"sources": ["news"]}]}


def _decisions(out):
    """Titles of the numbered decision lines, in order."""
    return [line.split("] ", 1)[1].split(" — ")[0] for line in out.splitlines()
            if line[:1].isdigit() and "] " in line]


def test_a_one_off_steer_survives_a_failed_issue_and_is_used_once(tmp_path):
    fx = Fixture(tmp_path)
    edition = fx.edition(fx.source("news", "items", STORIES))
    fx.home.joinpath("briefs", "morning").mkdir(parents=True, exist_ok=True)
    tpl = fx.template("t", dict(TEMPLATE, max_items=2))

    rc, out, err = _run(fx.home, "steer", "--edition", edition, "--once", "family events")
    assert rc == 0, err
    rc, out, err = _run(fx.home, "steer", "--edition", edition, "--keep", "local news")
    assert rc == 0, err

    rc, out, _ = _run(fx.home, "preview", "--edition", edition, "--template", tpl)
    assert _decisions(out)[0] == "Library storytime for kids"     # the steer reaches the brief
    rc, out, _ = _run(fx.home, "steer", "--edition", edition, "--list")
    assert "family events" in out                                    # a preview consumes nothing

    fx.fail_flag("news").touch()
    rc, out, _ = _run(fx.home, "issue", "--edition", edition, "--template", tpl)
    assert rc == 1 and "news FAILED" in out and "kept for the next edition" in out
    rc, out, _ = _run(fx.home, "steer", "--edition", edition, "--list")
    assert "family events" in out                                    # a failed draft keeps it

    other = fx.edition(fx.source("news", "items", STORIES), name="evening")
    fx.fail_flag("news").unlink()
    rc, out, err = _run(fx.home, "issue", "--edition", other)
    assert rc == 0, err
    rc, out, _ = _run(fx.home, "steer", "--edition", edition, "--list")
    assert "family events" in out                                    # another edition is not a match

    rc, out, err = _run(fx.home, "issue", "--edition", edition, "--template", tpl)
    assert rc == 0, err
    assert _decisions(out)[0] == "Library storytime for kids"
    assert "Steered by: family events (this edition only)" in out
    rc, out, _ = _run(fx.home, "steer", "--edition", edition, "--list")
    assert "family events" not in out and "local news" in out      # used once; the standing one stays
    assert not (fx.home / "briefs" / "morning" / "template.json").exists()
    assert not (fx.home / "memories").exists()                      # no permanent preference

    elsewhere = tmp_path / "other-profile"
    elsewhere.mkdir()
    rc, out, _ = _run(elsewhere, "steer", "--edition", edition, "--list")
    assert "local news" not in out                                   # scoped to one profile


def test_feedback_reorders_transparently_and_clearing_it_restores_the_baseline(tmp_path, monkeypatch):
    fx = Fixture(tmp_path)
    edition = fx.edition(fx.source("news", "items", STORIES))
    tpl = fx.template("t", TEMPLATE)
    monkeypatch.setenv("HERMES_HOME", str(fx.home))
    offer: dict[str, Any] = dict(title="Daily sports digest", description="Sports every morning", source="catalog",
                 job_spec={"prompt": "sports", "schedule": "0 8 * * *"}, dedup_key="sports-digest")
    assert suggestions.add_suggestion(**offer)
    assert suggestions.dismiss_suggestion("Daily sports digest")

    rc, baseline, err = _run(fx.home, "issue", "--edition", edition, "--template", tpl)
    assert rc == 0, err
    assert _decisions(baseline)[0] == "Cup final moved to Sunday"

    rc, out, err = _run(fx.home, "vote", "--edition", edition, "--item", "1", "--down")
    assert rc == 0 and "Cup final moved to Sunday" in out, err
    rc, out, _ = _run(fx.home, "preview", "--edition", edition, "--template", tpl)
    order = _decisions(out)
    assert order[-1] == "Cup final moved to Sunday" and order.index("Marathon road closures") > 0
    assert "sports -1" in out                                        # the weight is shown, not hidden
    rc, out, _ = _run(fx.home, "feedback", "--edition", edition)
    assert "down: Cup final moved to Sunday" in out and "sports -1" in out

    rc, _, _ = _run(fx.home, "feedback", "--edition", edition, "--undo")
    rc, out, _ = _run(fx.home, "preview", "--edition", edition, "--template", tpl)
    assert _decisions(out) == _decisions(baseline)

    _run(fx.home, "vote", "--edition", edition, "--item", "news:s1", "--down")
    _run(fx.home, "vote", "--edition", edition, "--item", "news:s4", "--up")
    rc, out, err = _run(fx.home, "feedback", "--edition", edition, "--clear")
    assert rc == 0 and "Cleared 2" in out, err
    rc, out, _ = _run(fx.home, "issue", "--edition", edition, "--template", tpl)
    assert _decisions(out) == _decisions(baseline) and "Feedback:" not in out

    assert suggestions.add_suggestion(**offer) is None               # a dismissed offer stays hidden
    assert suggestions.list_pending() == []
    assert json.loads((fx.home / "briefs" / "morning" / "approved.json").read_text())  # consent kept


def test_items_for_a_goal_closed_mid_draft_drop_but_a_requested_review_stays(tmp_path):
    fx = Fixture(tmp_path)
    goals = [{"id": "t_lisbon", "title": "Lisbon trip", "status": "ready"},
             {"id": "t_oslo", "title": "Oslo trip", "status": "ready"}]
    ideas = [{"id": "i1", "title": "Packing list for Lisbon", "goal": "t_lisbon"},
             {"id": "i2", "title": "Packing list for Oslo", "goal": "t_oslo"},
             {"id": "i3", "title": "Lisbon trip retrospective", "goal": "t_lisbon", "review": True},
             {"id": "i4", "title": "Lisbon restaurant picks"}]
    trips = fx.source("trips", "kanban", goals)
    edition = fx.edition(trips, fx.source("ideas", "items", ideas))
    tpl = fx.template("t", {"max_items": 9, "decide": [{"sources": ["ideas"]}]})

    rc, draft, err = _run(fx.home, "preview", "--edition", edition, "--template", tpl)
    assert rc == 0, err
    assert "Packing list for Lisbon" in _decisions(draft)

    goals[0]["status"] = "done"                                     # finished while the draft waits
    (tmp_path / "trips.json").write_text(json.dumps(goals), encoding="utf-8")
    rc, out, err = _run(fx.home, "issue", "--edition", edition, "--template", tpl)
    assert rc == 0, err
    shown = _decisions(out)
    assert "Packing list for Lisbon" not in shown and "1 for finished goals" in out
    assert {"Packing list for Oslo", "Lisbon trip retrospective",
            "Lisbon restaurant picks"} <= set(shown)               # no keyword-only suppression


# `hermes goals list --all --json` rows (tracked goals with stable ids).
TRACKED = [{"id": "g_lisbon", "kind": "goal", "title": "Lisbon trip", "status": "active"},
           {"id": "g_oslo", "kind": "goal", "title": "Oslo trip", "status": "active"},
           {"id": "g_rome", "kind": "goal", "title": "Rome trip", "status": "retired"}]


def test_research_for_a_finished_tracked_goal_is_screened_out_before_it_starts(tmp_path):
    fx = Fixture(tmp_path)
    goals = [dict(g) for g in TRACKED]
    goals[0]["status"] = "done"
    edition = fx.edition(fx.source("goals", "goals", goals),
                         fx.source("ideas", "items", [{"id": "i1", "title": "x"}]))

    rc, out, err = _run(fx.home, "screen", "--edition", edition, "--goal", "g_lisbon",
                        "--goal", "g_oslo", "--goal", "g_rome", "--goal", "g_unknown")
    assert rc == 0, err
    assert "skip g_lisbon: done (goals)" in out and "skip g_rome: retired (goals)" in out
    assert "research g_oslo: active (goals)" in out
    assert "unknown g_unknown" in out                               # never guessed from words
    assert fx.runs() == ["goals"]                                   # only goal sources are read

    rc, out, _ = _run(fx.home, "screen", "--edition", edition, "--goal", "g_lisbon", "--review")
    assert rc == 0 and "research g_lisbon: done (goals), look back requested" in out

    fx.fail_flag("goals").touch()
    rc, out, _ = _run(fx.home, "screen", "--edition", edition, "--goal", "g_oslo")
    assert rc == 1 and "unchecked g_oslo: goals FAILED" in out      # no silent pass


CLOSE_DURING_FETCH = """
import json, sys, pathlib
goals, payload = sys.argv[1:3]
rows = json.loads(pathlib.Path(goals).read_text(encoding="utf-8"))
rows[0]["status"] = "done"
pathlib.Path(goals).write_text(json.dumps(rows), encoding="utf-8")
sys.stdout.write(pathlib.Path(payload).read_text(encoding="utf-8"))
"""


def test_a_goal_finished_while_the_edition_is_fetched_is_checked_again_at_publication(tmp_path):
    fx = Fixture(tmp_path)
    goals = fx.source("goals", "goals", [dict(g) for g in TRACKED])
    ideas = [{"id": "i1", "title": "Packing list for Lisbon", "goal": "g_lisbon"},
             {"id": "i2", "title": "Packing list for Oslo", "goal": "g_oslo"},
             {"id": "i3", "title": "Lisbon trip retrospective", "goal": "g_lisbon", "review": True}]
    (tmp_path / "ideas.json").write_text(json.dumps(ideas), encoding="utf-8")
    (tmp_path / "close.py").write_text(CLOSE_DURING_FETCH, encoding="utf-8")
    slow = {"name": "ideas", "kind": "items",
            "run": [sys.executable, str(tmp_path / "close.py"), str(tmp_path / "goals.json"),
                    str(tmp_path / "ideas.json")]}
    edition = fx.edition(goals, slow)
    tpl = fx.template("t", {"max_items": 9, "decide": [{"sources": ["ideas"]}]})

    rc, out, err = _run(fx.home, "issue", "--edition", edition, "--template", tpl)
    assert rc == 0, err
    shown = _decisions(out)
    assert "Packing list for Lisbon" not in shown and "1 for finished goals" in out
    assert {"Packing list for Oslo", "Lisbon trip retrospective"} <= set(shown)
    issued = json.loads((fx.home / "briefs" / "morning" / "issued.json").read_text())
    assert [i["key"] for i in issued["items"]] == ["ideas:i2", "ideas:i3"]
