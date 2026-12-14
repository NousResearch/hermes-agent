"""brief-edition: steer one upcoming edition, keep per-story feedback reversible, and drop
items tied to a goal that has since closed."""
import json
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
