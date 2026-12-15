"""Invariants for meeting-action-items action_review.py (real server subprocess)."""
import json
import subprocess
import sys
import threading
import urllib.error
import urllib.request
from pathlib import Path

SKILL = Path(__file__).resolve().parents[2] / "skills/productivity/meeting-action-items/scripts"
NOTE = "- Worried Priya is overloaded this quarter\n"
GENERATED = {
    "decisions": [{"id": "D1", "text": "Ship the beta on March 3", "source": "[00:04:12] Priya"}],
    "actions": [
        {"id": "A1", "outcome": "Send invite list", "owner": "Priya", "due": "2027-02-20", "source": "[00:05:01]"},
        {"id": "A2", "outcome": "Draft pricing FAQ", "owner": "", "due": "", "source": "[00:11:30] Sam",
         "quote": "someone should write the pricing FAQ"},
        {"id": "A3", "outcome": "Fix SSO login redirect", "owner": "Lee", "due": "", "source": "[00:20:02]"},
        {"id": "A4", "outcome": "Draft pricing FAQ.", "owner": "Sam", "due": "", "source": "[00:31:00]"},
    ],
}
TICKETS = [{"id": "ENG-88", "title": "Fix SSO login redirect", "status": "open", "owner": "Lee"}]


MINUTES_PY = [sys.executable, "-I", str(SKILL / "minutes.py")]
CLI = [sys.executable, "-I", str(SKILL / "action_review.py")]


def _refresh(tmp_path, ws, generated):
    gen = tmp_path / "gen.json"
    gen.write_text(json.dumps(generated), encoding="utf-8")
    srcs = tmp_path / "s.json"
    srcs.write_text(json.dumps([{"kind": "transcript", "path": "/srv/rec/meet.vtt"}]), encoding="utf-8")
    subprocess.run([*MINUTES_PY, "refresh", ws, "--generated", gen, "--sources", srcs], check=True,
                   capture_output=True)


def _workspace(tmp_path):
    ws = tmp_path / "ws"
    subprocess.run([*MINUTES_PY, "init", ws, "--title", "Beta", "--date", "2027-02-14"], check=True)
    with open(ws / "notes.md", "a", encoding="utf-8") as fh:
        fh.write(NOTE)
    _refresh(tmp_path, ws, GENERATED)
    (ws / "tickets.json").write_text(json.dumps(TICKETS), encoding="utf-8")
    return ws


def _cli(*args):
    return subprocess.run([*CLI, *map(str, args)], capture_output=True, text=True, encoding="utf-8", check=False)


def _serve(ws):
    proc = subprocess.Popen([sys.executable, "-I", str(SKILL / "action_review.py"), "serve", str(ws)],
                            stdout=subprocess.PIPE, text=True, encoding="utf-8")
    url = proc.stdout.readline().split()[2]
    page = urllib.request.urlopen(url, timeout=10).read().decode("utf-8")
    token = json.loads(page.split("const TOKEN = ", 1)[1].split(";", 1)[0])
    return proc, url, token, page


def _revs(page):
    rows = json.loads(page.split("let rows = ", 1)[1].split(";\nconst inflight", 1)[0])
    return {r["id"]: r["revision"] for r in rows}


def _post(url, token, path, body):
    req = urllib.request.Request(url.rstrip("/") + path, data=json.dumps(body).encode(), method="POST",
                                 headers={"Content-Type": "application/json", "X-Review-Token": token})
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            return resp.status, json.loads(resp.read())
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read())


def test_edited_double_start_opens_one_scoped_draft(tmp_path):
    ws = _workspace(tmp_path)
    minutes_before = (ws / "minutes.json").read_bytes()
    proc, url, token, page = _serve(ws)
    rev = _revs(page)
    try:
        assert "[00:11:30] Sam" in page and "Existing ticket" in page
        assert _post(url, token, "/start", {"id": "A2"})[0] == 400  # the page must say which version
        results = []
        clicks = [threading.Thread(target=lambda: results.append(
            _post(url, token, "/start", {"id": "A2", "revision": rev["A2"], "owner": "Sam",
                                         "due": "2027-03-01"}))) for _ in range(2)]
        for t in clicks:
            t.start()
        for t in clicks:
            t.join()
        assert [s for s, _ in results] == [200, 200]
        assert sorted(r["created"] for _, r in results) == [False, True]
        assert len({r["draft"]["draft_id"] for _, r in results}) == 1
        assert _post(url, "wrong", "/start", {"id": "A1"})[0] == 403
        # the duplicate proposal links to the same draft; ids never escape drafts/
        status, dup = _post(url, token, "/start", {"id": "A4", "revision": rev["A4"]})
        assert status == 200 and not dup["created"] and dup["draft"]["draft_id"] == results[0][1]["draft"]["draft_id"]
        assert _post(url, token, "/start", {"id": "../minutes", "revision": "x"})[0] == 404
    finally:
        proc.terminate()
        proc.wait(timeout=10)
    drafts = list((ws / "drafts").iterdir())
    assert [p.name for p in drafts] == ["A2.json"]
    draft = json.loads(drafts[0].read_text(encoding="utf-8-sig"))
    assert draft["action"] == {"id": "A2", "outcome": "Draft pricing FAQ", "owner": "Sam", "due": "2027-03-01"}
    assert draft["context"]["source_span"] == "[00:11:30] Sam" and draft["external_effects"] == []
    text = drafts[0].read_text(encoding="utf-8-sig")
    for leaked in ("overloaded", "/srv/rec", "Send invite list", "ENG-88", "Ship the beta"):
        assert leaked not in text, leaked
    assert (ws / "minutes.json").read_bytes() == minutes_before


def test_existing_ticket_is_review_only_and_bad_date_refused(tmp_path):
    ws = _workspace(tmp_path)
    out = _cli("start", ws, "A3")
    assert out.returncode == 2 and "existing ticket ENG-88" in out.stderr
    out = _cli("start", ws, "A1", "--due", "next week")
    assert out.returncode == 2 and "never invent" in out.stderr
    assert not (ws / "drafts").exists() and not (ws / "review.json").exists()


def test_stale_page_and_ticketed_duplicate_never_reach_a_draft(tmp_path):
    """A page loaded before a refresh can't edit, start or reopen the changed action; a
    ticket on any duplicate wins over an existing draft; old drafts are kept, never reattributed."""
    ws = _workspace(tmp_path)
    proc, url, token, page = _serve(ws)
    old = _revs(page)
    try:
        status, first = _post(url, token, "/start", {"id": "A2", "revision": old["A2"], "owner": "Sam"})
        assert status == 200 and first["created"]
        assert _post(url, token, "/edit", {"id": "A2", "revision": old["A2"], "due": "2027-04-01"})[0] == 409
        assert _cli("start", ws, "A2", "--owner", "Lee").returncode == 2  # owner fixed once drafted
        changed = json.loads(json.dumps(GENERATED))
        changed["actions"][1]["quote"] = "Sam: I'll write the pricing FAQ"  # same id and outcome
        _refresh(tmp_path, ws, changed)
        for path in ("/start", "/edit"):  # reopen included: the draft belongs to the old version
            status, body = _post(url, token, path, {"id": "A2", "revision": old["A2"], "owner": "Sam"})
            assert status == 409 and "changed since" in body["error"], (path, body)
        new = _revs(urllib.request.urlopen(url, timeout=10).read().decode("utf-8"))
        assert new["A2"] != old["A2"] and new["A1"] == old["A1"]
        listed = _cli("list", ws).stdout
        assert "A2: Draft pricing FAQ | owner unresolved" in listed and "draft A2" not in listed
        status, second = _post(url, token, "/start", {"id": "A2", "revision": new["A2"]})
        assert status == 200 and second["created"]
        assert second["draft"]["context"]["quote"] == "Sam: I'll write the pricing FAQ"
        # a ticket recorded on the duplicate A4 covers A2 too, before any reopen
        changed["actions"][3]["ticket"] = "ENG-90"
        _refresh(tmp_path, ws, changed)
        (ws / "tickets.json").write_text(json.dumps(
            TICKETS + [{"id": "ENG-90", "title": "Pricing FAQ page", "status": "open"}]), encoding="utf-8")
        new = _revs(urllib.request.urlopen(url, timeout=10).read().decode("utf-8"))
        status, body = _post(url, token, "/start", {"id": "A2", "revision": new["A2"]})
        assert status == 409 and "ENG-90" in body["error"]
        out = _cli("start", ws, "A2")
        assert out.returncode == 2 and "existing ticket ENG-90" in out.stderr
    finally:
        proc.terminate()
        proc.wait(timeout=10)
    current = json.loads((ws / "drafts" / "A2.json").read_text(encoding="utf-8-sig"))
    assert current["draft_id"] == second["draft"]["draft_id"]
    kept = [json.loads(p.read_text(encoding="utf-8-sig")) for p in (ws / "drafts" / "superseded").iterdir()]
    assert [(d["draft_id"], d["revision"]) for d in kept] == [(first["draft"]["draft_id"], old["A2"])]
