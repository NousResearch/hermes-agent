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


def _workspace(tmp_path):
    ws, gen = tmp_path / "ws", tmp_path / "gen.json"
    gen.write_text(json.dumps(GENERATED), encoding="utf-8")
    srcs = tmp_path / "s.json"
    srcs.write_text(json.dumps([{"kind": "transcript", "path": "/srv/rec/meet.vtt"}]), encoding="utf-8")
    run = [sys.executable, "-I", str(SKILL / "minutes.py")]
    subprocess.run([*run, "init", ws, "--title", "Beta", "--date", "2027-02-14"], check=True)
    with open(ws / "notes.md", "a", encoding="utf-8") as fh:
        fh.write(NOTE)
    subprocess.run([*run, "refresh", ws, "--generated", gen, "--sources", srcs], check=True)
    (ws / "tickets.json").write_text(json.dumps(TICKETS), encoding="utf-8")
    return ws


def _serve(ws):
    proc = subprocess.Popen([sys.executable, "-I", str(SKILL / "action_review.py"), "serve", str(ws)],
                            stdout=subprocess.PIPE, text=True, encoding="utf-8")
    url = proc.stdout.readline().split()[2]
    page = urllib.request.urlopen(url, timeout=10).read().decode("utf-8")
    token = json.loads(page.split("const TOKEN = ", 1)[1].split(";", 1)[0])
    return proc, url, token, page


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
    try:
        assert "[00:11:30] Sam" in page and "Existing ticket" in page
        results = []
        clicks = [threading.Thread(target=lambda: results.append(
            _post(url, token, "/start", {"id": "A2", "owner": "Sam", "due": "2027-03-01"}))) for _ in range(2)]
        for t in clicks:
            t.start()
        for t in clicks:
            t.join()
        assert [s for s, _ in results] == [200, 200]
        assert sorted(r["created"] for _, r in results) == [False, True]
        assert len({r["draft"]["draft_id"] for _, r in results}) == 1
        assert _post(url, "wrong", "/start", {"id": "A1"})[0] == 403
        # the duplicate proposal links to the same draft; ids never escape drafts/
        status, dup = _post(url, token, "/start", {"id": "A4"})
        assert status == 200 and not dup["created"] and dup["draft"]["draft_id"] == results[0][1]["draft"]["draft_id"]
        assert _post(url, token, "/start", {"id": "../minutes"})[0] == 404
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
    cli = [sys.executable, "-I", str(SKILL / "action_review.py")]
    def start(*extra):
        return subprocess.run([*cli, "start", ws, *extra], capture_output=True, text=True, encoding="utf-8",
                              check=False)

    out = start("A3")
    assert out.returncode == 2 and "existing ticket ENG-88" in out.stderr
    out = start("A1", "--due", "next week")
    assert out.returncode == 2 and "never invent" in out.stderr
    assert not (ws / "drafts").exists() and not (ws / "review.json").exists()
