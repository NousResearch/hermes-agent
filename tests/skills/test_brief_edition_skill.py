"""brief-edition helper: compose a capped, source-linked brief from chosen sources only."""
import json
import subprocess
import sys
from pathlib import Path

SCRIPT = (Path(__file__).resolve().parents[2]
          / "optional-skills/productivity/brief-edition/scripts/edition.py")
NOW = "2026-12-14T07:00:00+00:00"

# A stand-in source command: prints the JSON fixture it is given, logs each run,
# and fails the way a lapsed Google sign-in does when the fail flag exists.
FAKE_SOURCE = """
import json, sys, pathlib
name, payload, log, fail = sys.argv[1:5]
with open(log, "a", encoding="utf-8") as fh:
    fh.write(name + "\\n")
if pathlib.Path(fail).exists():
    sys.stderr.write("ERROR: invalid_grant: Token has been expired or revoked.\\n")
    sys.exit(1)
sys.stdout.write(pathlib.Path(payload).read_text(encoding="utf-8"))
"""
FAKE_CHECK = """
import sys, pathlib
sys.exit(1 if pathlib.Path(sys.argv[1]).exists() else 0)
"""


def _run(home, *args):
    proc = subprocess.run([sys.executable, str(SCRIPT), *map(str, args), "--now", NOW],
                          capture_output=True, text=True, encoding="utf-8", check=False,
                          env={"HERMES_HOME": str(home), "PATH": "", "SYSTEMROOT": ""})
    return proc.returncode, proc.stdout, proc.stderr


class Fixture:
    def __init__(self, tmp_path):
        self.root = tmp_path
        self.home = tmp_path / "home"
        self.home.mkdir()
        self.log = tmp_path / "runs.log"
        (tmp_path / "source.py").write_text(FAKE_SOURCE, encoding="utf-8")
        (tmp_path / "check.py").write_text(FAKE_CHECK, encoding="utf-8")

    def fail_flag(self, name):
        return self.root / f"{name}.fail"

    def source(self, name, kind, payload, *, role=None, check=False):
        data = self.root / f"{name}.json"
        data.write_text(json.dumps(payload), encoding="utf-8")
        src = {"name": name, "kind": kind,
               "run": [sys.executable, str(self.root / "source.py"), name, str(data),
                       str(self.log), str(self.fail_flag(name))]}
        if role:
            src["role"] = role
        if check:
            src["check"] = [sys.executable, str(self.root / "check.py"), str(self.fail_flag(name))]
        return src

    def edition(self, *sources, name="morning"):
        path = self.root / f"{name}.edition.json"
        path.write_text(json.dumps({"name": name, "sources": list(sources)}), encoding="utf-8")
        return path

    def template(self, name, body):
        path = self.root / f"{name}.template.json"
        path.write_text(json.dumps(body), encoding="utf-8")
        return path

    def runs(self):
        return self.log.read_text(encoding="utf-8").split() if self.log.exists() else []


def _tasks(*titles, urgent=False):
    return [{"id": f"t_{i}", "title": t, "status": "ready", "priority": 2 if urgent else 0}
            for i, t in enumerate(titles)]


def test_edition_compiles_only_chosen_sources_and_names_the_failed_one(tmp_path):
    fx = Fixture(tmp_path)
    watch = tmp_path / "watchlist.txt"
    watch.write_text("Rust 2.0 release notes\nLocal council vote on bike lanes\n", encoding="utf-8")
    edition = fx.edition(
        fx.source("calendar", "calendar", [], check=True),
        fx.source("tasks", "kanban", _tasks("Approve the Q1 budget", "Reply to the landlord")),
        {"name": "watchlist", "kind": "lines", "file": str(watch), "role": "interests"},
    )
    decide = fx.template("t", {"max_items": 5, "decide": [{"sources": ["tasks"]}]})
    fx.fail_flag("calendar").touch()

    rc, out, err = _run(fx.home, "preview", "--edition", edition, "--template", decide)

    assert rc == 0, err
    assert "calendar" in out and "invalid_grant" in out          # the lapsed source is named
    assert "[tasks] Approve the Q1 budget" in out and "kanban:t_0" in out
    assert "[watchlist] Rust 2.0 release notes" in out
    assert sorted(fx.runs()) == ["calendar", "tasks"]               # nothing else was run
    assert not (fx.home / "cron").exists()                           # no recurring job saved

    chats = dict(json.loads(edition.read_text()), sources=[{"name": "chats", "kind": "sessions"}])
    edition.write_text(json.dumps(chats), encoding="utf-8")
    rc, _, err = _run(fx.home, "preview", "--edition", edition)
    assert rc == 2 and "sessions" in err                             # chats are not a source


def test_decision_budget_quiet_day_and_urgent_overflow(tmp_path):
    fx = Fixture(tmp_path)
    news = [{"id": f"m{i}", "threadId": f"th{i}", "from": f"Digest {i} <news@list.example>",
             "subject": f"Weekly digest #{i}", "labels": ["CATEGORY_PROMOTIONS"]} for i in range(30)]
    template = fx.template("short", {
        "max_items": 5,
        "decide": [{"keywords": ["approve", "sign"]}],
        "urgent": [{"min_priority": 2}],
        "exclude": [{"name": "newsletters", "labels": ["CATEGORY_PROMOTIONS"]}],
        "quiet_day": "Quiet day: nothing needs you.",
    })

    rc, out, err = _run(fx.home, "preview", "--edition",
                        fx.edition(fx.source("mail", "gmail", news)), "--template", template)
    assert rc == 0, err
    assert len(out.strip().splitlines()) == 1
    assert "Quiet day: nothing needs you." in out and "30 newsletters" in out

    urgent = _tasks(*(f"Sign contract {n}" for n in "ABCDEF"), urgent=True)
    rc, out, err = _run(fx.home, "preview", "--edition",
                        fx.edition(fx.source("tasks", "kanban", urgent), name="busy"),
                        "--template", template)
    assert rc == 0, err
    assert "limit 5" in out and "over the limit" in out
    assert all(f"Sign contract {n}" in out for n in "ABCDEF")       # overflow is shown, not hidden


def test_rehearse_compares_templates_on_one_snapshot_and_revocation_clears_it(tmp_path):
    fx = Fixture(tmp_path)
    mail = [{"id": "m1", "threadId": "a", "from": "Ana <ana@example.com>",
             "subject": "Approve the venue deposit", "labels": ["IMPORTANT"]},
            {"id": "m2", "threadId": "b", "from": "Ben <ben@example.com>",
             "subject": "Sign the NDA when you can", "labels": []},
            {"id": "m3", "threadId": "c", "from": "Cy <cy@example.com>",
             "subject": "Lunch next week?", "labels": []}]
    edition = fx.edition(fx.source("mail", "gmail", mail, check=True))
    loose = fx.template("loose", {"max_items": 5, "decide": [{"keywords": ["approve", "sign", "lunch"]}]})
    tight = fx.template("tight", {"max_items": 5, "decide": [{"labels": ["IMPORTANT"]}]})

    assert _run(fx.home, "rehearse", "--edition", edition, "--template", loose,
                "--template", tight)[0] == 2                          # snapshot is opt-in
    rc, _, err = _run(fx.home, "snapshot", "--edition", edition, "--ttl-hours", "12")
    assert rc == 0, err
    rc, out, err = _run(fx.home, "rehearse", "--edition", edition, "--template", loose,
                        "--template", tight)
    assert rc == 0, err
    assert "Dropped" in out and "Sign the NDA when you can" in out and "Lunch next week?" in out
    assert fx.runs() == ["mail"]                                      # no second fetch

    rc, _, err = _run(fx.home, "adopt", "--edition", edition, "--template", tight)
    assert rc == 0, err
    saved = fx.home / "briefs" / "morning" / "template.json"
    assert json.loads(saved.read_text()) == json.loads(tight.read_text())

    fx.fail_flag("mail").touch()                                     # access revoked
    rc, _, err = _run(fx.home, "rehearse", "--edition", edition, "--template", loose,
                      "--template", tight)
    assert rc == 2 and "mail" in err
    assert not (fx.home / "briefs" / "morning" / "snapshot.json").exists()
    assert fx.runs() == ["mail"]
