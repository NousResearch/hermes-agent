"""brief-edition helper: compose a capped, source-linked brief from chosen sources only."""
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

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
if pathlib.Path(sys.argv[1]).exists():
    sys.exit(1)
print('{"account": "ana@example.com"}')
"""


def _run(home, *args, cwd=None, env=None):
    proc = subprocess.run([sys.executable, str(SCRIPT), *map(str, args), "--now", NOW],
                          capture_output=True, text=True, encoding="utf-8", check=False, cwd=cwd,
                          env={"HERMES_HOME": str(home), "HOME": str(home.parent),
                               "PATH": "", "SYSTEMROOT": "", **(env or {})})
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

    def edition(self, *sources, name="morning", approve=True):
        path = self.root / f"{name}.edition.json"
        path.write_text(json.dumps({"name": name, "sources": list(sources)}), encoding="utf-8")
        if approve and sources:
            rc, _, err = _run(self.home, "approve", "--edition", path)
            assert rc == 0, err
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


def test_unapproved_or_malformed_sources_never_pass_as_a_quiet_day(tmp_path):
    fx = Fixture(tmp_path)
    tasks = fx.source("tasks", "kanban", _tasks("Approve the Q1 budget"))
    tasks["run"][1] = "~/source.py"                                  # expanded at run time
    edition = fx.edition(tasks, approve=False)
    rc, _, err = _run(fx.home, "preview", "--edition", edition)
    assert rc == 2 and "approve" in err and "kanban" in err          # the read list is shown first
    assert fx.runs() == []                                           # and nothing ran

    big = tmp_path / "big.txt"
    big.write_text("x" * (3 * 1024 * 1024), encoding="utf-8")
    edition = fx.edition(
        tasks,
        fx.source("calendar", "calendar", {"error": {"code": 401, "message": "invalid_grant"}}),
        fx.source("feed", "items", [{"title": "ok"}, "not a row"]),
        {"name": "huge", "kind": "lines", "file": str(big)},
    )
    rc, out, err = _run(fx.home, "preview", "--edition", edition)
    assert rc == 0, err
    assert "Quiet day" not in out
    assert "calendar FAILED" in out and "feed FAILED" in out and "huge FAILED" in out
    assert "tasks ok (1)" in out and "Approve the Q1 budget" in out  # healthy sources still show

    alone = fx.edition(fx.source("cal", "calendar", {"error": "unauthorized"}), name="cal")
    rc, out, err = _run(fx.home, "preview", "--edition", alone)
    assert rc == 0 and "cal FAILED" in out and "Quiet day" not in out and "incomplete" in out

    grown = dict(json.loads(edition.read_text()))
    grown["sources"].append({"name": "notes", "kind": "lines", "file": str(big)})
    edition.write_text(json.dumps(grown), encoding="utf-8")
    rc, _, err = _run(fx.home, "preview", "--edition", edition)
    assert rc == 2 and "notes" in err                                # a changed list needs approval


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


def test_replacing_approval_retires_snapshot_before_old_commands_can_run(tmp_path):
    fx = Fixture(tmp_path)
    mail = fx.source("mail", "gmail", [{"id": "m", "subject": "Private deposit"}], check=True)
    keep = {"name": "other", "kind": "lines", "file": str(tmp_path / "other.txt")}
    (tmp_path / "other.txt").write_text("Other\n")
    original = fx.edition(mail, keep).rename(tmp_path / "original.json")
    template = fx.template("both", {"decide": [{"sources": ["mail", "other"]}]})
    assert _run(fx.home, "snapshot", "--edition", original)[0] == 0
    snap = fx.home / "briefs" / "morning" / "snapshot.json"
    saved = snap.read_bytes()
    fx.edition(mail, keep)
    assert snap.read_bytes() == saved
    fx.edition(keep)
    assert not snap.exists()
    (tmp_path / "check.py").write_text("from pathlib import Path; Path('called').touch()")
    for command in [("preview", "--from-snapshot"), ("rehearse", "--template", template, "--template", template)]:
        snap.write_bytes(saved)  # A pre-upgrade snapshot can survive a change in approval.
        rc, out, err = _run(fx.home, *command, "--edition", original)
        assert rc == 2 and not out and "not approved" in err and not snap.exists()
        assert not (tmp_path / "called").exists()
    assert fx.runs() == ["mail"]


def test_rule_values_are_checked_before_preview_or_adoption(tmp_path):
    fx = Fixture(tmp_path)
    edition = fx.edition(fx.source("tasks", "kanban", _tasks("pear", "Approve the budget")))
    good = fx.template("good", {"decide": [{"keywords": ["approve"]}]})
    assert _run(fx.home, "adopt", "--edition", edition, "--template", good)[0] == 0
    saved = fx.home / "briefs" / "morning" / "template.json"
    before = saved.read_text()

    for bad in ({"decide": [{"keywords": "approve"}]}, {"urgent": [{"min_priority": "2"}]},
                {"decide": [{"due_within_hours": True}]}, {"urgent": [{"urgent": "yes"}]}):
        path = fx.template("bad", bad)
        rc, out, err = _run(fx.home, "preview", "--edition", edition, "--template", path)
        assert rc == 2 and "Traceback" not in err and not out, (bad, err)
        rc, _, err = _run(fx.home, "adopt", "--edition", edition, "--template", path)
        assert rc == 2, (bad, err)
        assert saved.read_text() == before                          # the adopted template stays


def test_rehearsal_keys_items_by_source_and_snapshots_fail_closed(tmp_path):
    fx = Fixture(tmp_path)
    watch, other = tmp_path / "watch.txt", tmp_path / "other.txt"
    watch.write_text("Alpha\n", encoding="utf-8")
    other.write_text("Beta\n", encoding="utf-8")
    edition = fx.edition({"name": "watch", "kind": "lines", "file": str(watch)},
                         {"name": "other", "kind": "lines", "file": str(other)})
    pick_a = fx.template("a", {"decide": [{"sources": ["watch"]}]})
    pick_b = fx.template("b", {"decide": [{"sources": ["other"]}]})
    assert _run(fx.home, "snapshot", "--edition", edition, "--ttl-hours", "1")[0] == 0
    rc, out, err = _run(fx.home, "rehearse", "--edition", edition, "--template", pick_a,
                        "--template", pick_b)
    assert rc == 0, err
    assert "Added (1)" in out and "[other] Beta" in out
    assert "Dropped (1)" in out and "[watch] Alpha" in out

    snap = fx.home / "briefs" / "morning" / "snapshot.json"
    stale = dict(json.loads(snap.read_text()), expires_at="2026-01-01T00:00:00+00:00")
    snap.write_text(json.dumps(stale), encoding="utf-8")
    proc = subprocess.run([sys.executable, str(SCRIPT), "preview", "--edition", str(edition),
                           "--from-snapshot", "--now", "2020-01-01T00:00:00+00:00"],
                          capture_output=True, text=True, encoding="utf-8", check=False,
                          env={"HERMES_HOME": str(fx.home), "PATH": "", "SYSTEMROOT": ""})
    assert proc.returncode == 2 and not snap.exists()                # --now cannot extend a snapshot

    assert _run(fx.home, "snapshot", "--edition", edition, "--ttl-hours", "1")[0] == 0
    other.unlink()                                                   # a file source vanished
    rc, _, err = _run(fx.home, "rehearse", "--edition", edition, "--template", pick_a,
                      "--template", pick_b)
    assert rc == 2 and "other" in err and not snap.exists()

    mail = fx.edition(fx.source("mail", "gmail", []), name="mail")
    rc, _, err = _run(fx.home, "snapshot", "--edition", mail)
    assert rc == 2 and "check" in err                                # protected data needs a probe

    src = fx.source("mail", "gmail", [], check=True)
    mail = fx.edition(src, name="mail")
    msnap = fx.home / "briefs" / "mail" / "snapshot.json"
    assert _run(fx.home, "snapshot", "--edition", mail)[0] == 0
    data = json.loads(msnap.read_text())
    src["check"] = [str(tmp_path / "no-such-check")]
    mail = fx.edition(src, name="mail")
    rc, _, err = _run(fx.home, "snapshot", "--edition", mail)
    assert rc == 2 and "Traceback" not in err and not msnap.exists()  # unrunnable check = lapsed

    msnap.write_text(json.dumps(data), encoding="utf-8")
    mail.write_text(json.dumps({"name": "mail", "sources": []}), encoding="utf-8")
    rc, _, err = _run(fx.home, "rehearse", "--edition", mail, "--template", pick_a,
                      "--template", pick_b)
    assert rc == 2 and not msnap.exists()                            # last source removed

    msnap.write_text(json.dumps(data), encoding="utf-8")
    proc = subprocess.run([sys.executable, str(SCRIPT), "forget", "--name", "mail"],
                          capture_output=True, text=True, encoding="utf-8", check=False,
                          env={"HERMES_HOME": str(fx.home), "PATH": "", "SYSTEMROOT": ""})
    assert proc.returncode == 0 and not msnap.exists()


def test_relative_sources_resolve_from_the_approved_edition_not_the_shell(tmp_path):
    fx = Fixture(tmp_path)
    here, elsewhere = tmp_path / "here", tmp_path / "elsewhere"
    for folder, line in ((here, "Approved line"), (elsewhere, "Unapproved line")):
        folder.mkdir()
        (folder / "watch.txt").write_text(line + "\n", encoding="utf-8")
    edition = here / "e.json"
    edition.write_text(json.dumps({"name": "rel", "sources": [
        {"name": "watch", "kind": "lines", "file": "watch.txt",
         "check": [sys.executable, "-c", "import os,sys; sys.exit(0 if os.path.exists('watch.txt') else 1)"]},
    ]}), encoding="utf-8")
    assert _run(fx.home, "approve", "--edition", edition, cwd=elsewhere)[0] == 0
    assert _run(fx.home, "snapshot", "--edition", edition, cwd=elsewhere)[0] == 0

    for cwd in (elsewhere, here):                                    # the shell's directory is irrelevant
        rc, out, err = _run(fx.home, "preview", "--edition", edition, cwd=cwd)
        assert rc == 0 and "Approved line" in out and "Unapproved" not in out, (cwd, out, err)
    rc, out, err = _run(fx.home, "preview", "--edition", edition, "--from-snapshot", cwd=tmp_path)
    assert rc == 0 and "Approved line" in out, err                   # relative check ran from the edition

    moved = elsewhere / "e.json"                                     # same text, other directory
    moved.write_text(edition.read_text(encoding="utf-8"), encoding="utf-8")
    rc, out, err = _run(fx.home, "preview", "--edition", moved, cwd=elsewhere)
    assert rc == 2 and "approve" in err and not out                  # reads elsewhere/: needs approval
    rc, _, err = _run(fx.home, "preview", "--edition", moved, "--from-snapshot", cwd=elsewhere)
    assert rc == 2 and not (fx.home / "briefs" / "rel" / "snapshot.json").exists()


# Stand-ins for the google-workspace scripts: each Google service answers only when the
# grant file lists it, the way a partial OAuth grant behaves. setup.py --check-live, like the
# real one, asks Calendar.
FAKE_GOOGLE_API = """
import json, sys, pathlib
service, action = sys.argv[1:3]
granted = pathlib.Path.home().joinpath("grant").read_text().split()
if service not in granted:
    sys.stderr.write("HttpError 403: Request had insufficient authentication scopes.\\n")
    sys.exit(1)
out = {("gmail", "labels"): [{"id": "INBOX", "name": "INBOX", "type": "system"}],
       ("gmail", "access"): {"account": "ana@example.com", "can_read_mail": True},
       ("gmail", "search"): [{"id": "m1", "threadId": "t1", "from": "Ana <ana@example.com>",
                              "subject": "Approve the venue deposit", "labels": ["IMPORTANT"]}]}
print(json.dumps(out.get((service, action), [])))
"""
FAKE_SETUP = """
import sys, pathlib
if "calendar" not in pathlib.Path.home().joinpath("grant").read_text().split():
    sys.exit(1)
print("LIVE_CHECK_OK: Real API call succeeded.")
"""


def test_shipped_gmail_source_checks_gmail_access_not_calendar(tmp_path):
    fx = Fixture(tmp_path)
    gw = tmp_path / ".hermes/skills/productivity/google-workspace/scripts"
    gw.mkdir(parents=True)
    (gw / "google_api.py").write_text(FAKE_GOOGLE_API, encoding="utf-8")
    (gw / "setup.py").write_text(FAKE_SETUP, encoding="utf-8")
    example = json.loads((SCRIPT.parents[1] / "templates/edition.example.json").read_text())
    mail = next(s for s in example["sources"] if s["kind"] == "gmail")
    for argv in (mail["run"], mail["check"]):
        argv[0] = sys.executable                                     # the test env has no PATH
    edition = fx.edition(mail, name="mail")
    grant = tmp_path / "grant"
    tpl = fx.template("t", {"decide": [{"labels": ["IMPORTANT"]}]})

    grant.write_text("gmail", encoding="utf-8")                      # Gmail-only grant
    assert _run(fx.home, "snapshot", "--edition", edition)[0] == 0
    rc, out, err = _run(fx.home, "rehearse", "--edition", edition, "--template", tpl,
                        "--template", tpl)
    assert rc == 0 and "Approve the venue deposit" in out, err       # snapshot survives

    grant.write_text("calendar", encoding="utf-8")                   # Gmail revoked, Calendar kept
    rc, _, err = _run(fx.home, "preview", "--edition", edition, "--from-snapshot")
    assert rc == 2 and "'mail'" in err
    assert not (fx.home / "briefs" / "mail" / "snapshot.json").exists()


# Staged `gws` for the real google_api.py (HERMES_GWS_BIN): each call answers per OAuth scope
# the way Google documents it, from ~/g/{scopes,account}. Calls are logged to ~/g/calls.log.
STAGED_GWS = """#!{python}
import json, pathlib, sys
g = pathlib.Path.home() / "g"
args = sys.argv[1:]
params = json.loads(args[args.index("--params") + 1]) if "--params" in args else {}
call = " ".join(a for a in args[:4] if not a.startswith("--"))
with (g / "calls.log").open("a") as fh:
    fh.write(call.replace(" ", ".") + ("+" + params["fields"] if "fields" in params else "") + "\\n")
scopes = set((g / "scopes").read_text().split())
account = (g / "account").read_text().strip()
read = {"gmail.readonly", "gmail.modify"}
cal = {"calendar", "calendar.readonly", "calendar.events", "calendar.events.readonly"}
needs = {"gmail users labels list": read | {"gmail.labels", "gmail.metadata"},
         "gmail users getProfile": read | {"gmail.metadata"},
         # gmail.metadata lists and gets headers, but refuses a search query (q)
         "gmail users messages list": read | ({"gmail.metadata"} if "q" not in params else set()),
         "gmail users messages get": read | {"gmail.metadata"},
         "calendar events list": cal}[call]
if not scopes & needs:
    sys.stderr.write("HttpError 403: Request had insufficient authentication scopes.\\n")
    sys.exit(1)
mail = {"id": "m1", "threadId": "t1", "labelIds": ["IMPORTANT"], "snippet": "",
        "payload": {"headers": [{"name": "From", "value": "Ana <ana@example.com>"},
                                {"name": "Subject", "value": "Approve the venue deposit"}]}}
event = {"id": "e1", "summary": "Dentist " + account, "start": {"dateTime": "2026-12-14T09:00:00Z"},
         "end": {"dateTime": "2026-12-14T10:00:00Z"}}
out = {"gmail users labels list": {"labels": [{"id": "INBOX", "name": "INBOX"}]},
       "gmail users getProfile": {"emailAddress": account, "messagesTotal": 1},
       "gmail users messages list": {"messages": [{"id": "m1"}], "resultSizeEstimate": 1},
       "gmail users messages get": mail,
       "calendar events list": {"summary": account, "updated": "changes-every-call",
                                "items": [event]}}[call]
if params.get("fields"):
    out = {k: out[k] for k in params["fields"].split(",") if k in out}
print(json.dumps(out))
"""
# Before this check existed, Calendar was checked with setup.py --check-live: a calendarList
# call that needs a calendar list scope and prints the same line for every account.
STAGED_SETUP = """
import pathlib, sys
if not {"calendar", "calendar.readonly"} & set((pathlib.Path.home() / "g/scopes").read_text().split()):
    sys.exit(1)
print("LIVE_CHECK_OK: Real API call succeeded.")
"""


@pytest.mark.skipif(sys.platform == "win32", reason="staged gws is a #! script")
def test_google_replay_needs_the_same_account_and_the_grant_the_brief_reads_with(tmp_path):
    fx = Fixture(tmp_path)
    gw = tmp_path / ".hermes/skills/productivity/google-workspace/scripts"
    shutil.copytree(SCRIPT.parents[2] / "google-workspace/scripts", gw)
    (gw / "setup.py").write_text(STAGED_SETUP, encoding="utf-8")
    g = tmp_path / "g"
    g.mkdir()
    gws = g / "gws"
    gws.write_text(STAGED_GWS.replace("{python}", sys.executable), encoding="utf-8")
    gws.chmod(0o755)
    (fx.home / "google_token.json").write_text("{}", encoding="utf-8")
    env = {"HERMES_GWS_BIN": str(gws)}
    example = json.loads((SCRIPT.parents[1] / "templates/edition.example.json").read_text())
    tpl = fx.template("t", {"decide": [{"kinds": ["gmail", "calendar"]}]})

    def grant(scopes, account="ana@example.com"):
        (g / "scopes").write_text(scopes, encoding="utf-8")
        (g / "account").write_text(account, encoding="utf-8")

    status_only = dict(next(s for s in example["sources"] if s["kind"] == "calendar"),
                       check=[sys.executable, str(gw / "setup.py")])  # prints a status line
    status_only["run"] = [sys.executable] + status_only["run"][1:]
    grant("calendar")
    rc, _, err = _run(fx.home, "snapshot", "--edition", fx.edition(status_only, name="st"), env=env)
    assert rc == 2 and "JSON object naming the account" in err

    for kind, shown, scopes, narrower in (
            ("gmail", "Approve the venue deposit", "gmail.readonly", ("gmail.labels", "gmail.metadata")),
            ("calendar", "Dentist ana@example.com", "calendar.events.readonly", ("gmail.readonly",))):
        src = next(s for s in example["sources"] if s["kind"] == kind)
        for argv in (src["run"], src["check"]):
            argv[0] = sys.executable                                 # the test env has no PATH
        edition = fx.edition(src, name=kind)
        snap = fx.home / "briefs" / kind / "snapshot.json"
        for replay in (("preview", "--edition", edition, "--from-snapshot"),
                       ("rehearse", "--edition", edition, "--template", tpl, "--template", tpl)):
            grant(scopes)                                              # least-privilege grant
            rc, _, err = _run(fx.home, "snapshot", "--edition", edition, env=env)
            assert rc == 0 and snap.is_file(), (kind, err)
            rc, out, err = _run(fx.home, *replay, env=env)
            assert rc == 0 and shown in out, (kind, err)              # same account: replays
            for narrow in narrower:                                    # grant no longer reads it
                grant(scopes)
                _run(fx.home, "snapshot", "--edition", edition, env=env)
                grant(narrow)
                rc, out, err = _run(fx.home, *replay, env=env)
                assert rc == 2 and f"'{src['name']}'" in err and shown not in out, (kind, narrow, out)
                assert not snap.exists()
            grant(scopes)                                              # another account signs in
            _run(fx.home, "snapshot", "--edition", edition, env=env)
            grant(scopes, "bo@example.org")
            rc, out, err = _run(fx.home, *replay, env=env)
            assert rc == 2 and f"'{src['name']}'" in err and "ana@" not in out, (kind, out)
            assert not snap.exists()
    calls = (g / "calls.log").read_text().split()
    assert calls.count("gmail.users.messages.get") == 8             # mail fetched by snapshots only
    assert {c for c in calls if "+" in c} == {"gmail.users.messages.list+resultSizeEstimate",
                                              "calendar.events.list+summary"}  # checks: no content
