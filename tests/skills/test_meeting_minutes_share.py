"""Invariants for the meeting-action-items minutes CLI (real subprocess runs)."""
import hashlib
import json
import subprocess
import sys
from pathlib import Path

SCRIPT = (Path(__file__).resolve().parents[2]
          / "skills/productivity/meeting-action-items/scripts/minutes.py")

GENERATED = {
    "decisions": [
        {"id": "D1", "text": "Ship the beta on March 3", "source": "[00:04:12] Priya"},
        {"id": "D2", "text": "Draft lives at https://docs.example.test/d?token=abc", "source": "[00:09:40] Sam"},
        {"id": "D3", "text": "Legal sign-off may slip past the beta", "source": "[00:15:20] Sam"},
    ],
    "actions": [
        {"id": "A1", "outcome": "Send invite list", "owner": "Priya", "due": "2027-02-20", "source": "[00:05:01]"},
        {"id": "A2", "outcome": "Draft pricing FAQ", "owner": "  ", "due": " \t", "source": "[00:11:30]"},
    ],
}
NOTE = "- Legal sign-off may slip past the beta - private worry\n"


def _run(*args, check=True):
    proc = subprocess.run([sys.executable, "-I", str(SCRIPT), *map(str, args)],
                          capture_output=True, text=True, encoding="utf-8", check=False)
    assert (proc.returncode == 0) == check, proc.stdout + proc.stderr
    return proc.stdout + proc.stderr


def _workspace(tmp_path):
    ws, gen = tmp_path / "ws", tmp_path / "gen.json"
    gen.write_text(json.dumps(GENERATED), encoding="utf-8")
    srcs = tmp_path / "sources.json"
    srcs.write_text(json.dumps([{"kind": "transcript", "path": "/srv/rec/meet.vtt"}]), encoding="utf-8")
    _run("init", ws, "--title", "Beta", "--date", "2027-02-14")
    with open(ws / "notes.md", "a", encoding="utf-8") as fh:
        fh.write(NOTE)
    return ws, gen, srcs


def test_refresh_keeps_private_note_and_share_projection_excludes_private(tmp_path):
    ws, gen, srcs = _workspace(tmp_path)
    before = (ws / "notes.md").read_bytes()
    invalid = tmp_path / "invalid.json"
    for change in ({"id": 1}, {"owner": ["Ada"]}, {"due": 42}, {"id": "A2"}):
        bad = json.loads(gen.read_text(encoding="utf-8"))
        bad["actions"][0].update(change)
        invalid.write_text(json.dumps(bad), encoding="utf-8")
        assert "REFUSED" in _run("refresh", ws, "--generated", invalid, check=False)
    out = _run("refresh", ws, "--generated", gen, "--sources", srcs)
    assert "D3: repeats your private note" in out
    assert (ws / "notes.md").read_bytes() == before
    with (ws / "notes.md").open("a", encoding="utf-8") as fh:
        fh.write("# Project Owl\n[share] [slides](../internal.pdf)\n"
                 "[share] See `/agenda.md`\n[share] See `C:/Users/Ada/agenda.md`\n"
                 "[share] See docs/agenda.md\n[share] Compare Q1/Q2\n")
    data = json.loads(gen.read_text(encoding="utf-8"))
    data["decisions"].append({"id": "D4", "text": "Discuss Project Owl", "source": "S4"})
    gen.write_text(json.dumps(data), encoding="utf-8")
    _run("refresh", ws, "--generated", gen)
    minutes = ws / "minutes.json"
    cur = json.loads(minutes.read_text(encoding="utf-8"))
    assert [cur["generated"]["actions"][1][field] for field in ("owner", "due")] == ["unresolved", "unresolved"]
    cur["title"] = "Budget https://private.example/export"
    minutes.write_text(json.dumps(cur), encoding="utf-8")
    _run("approve-action", ws, "A1")
    preview = _run("preview", ws)
    shared = preview.split("-" * 72)[1]
    assert "agenda.md" not in shared and "Compare Q1/Q2" in shared
    assert "Ship the beta on March 3" in shared and "Send invite list" in shared
    for private in ("Project Owl", "internal.pdf", "private.example", "Legal sign-off", "://", "token", "00:0", "/srv/rec", "Draft pricing FAQ"):
        assert private not in shared, private


def test_export_needs_fresh_single_use_approval_of_exact_preview(tmp_path):
    ws, gen, _ = _workspace(tmp_path)
    _run("refresh", ws, "--generated", gen)
    with (ws / "notes.md").open("a", encoding="utf-8") as fh:
        fh.write("[share] See /agenda.md\n[share] File C:/Users/Ada/agenda.md\n")
    data = json.loads(gen.read_text(encoding="utf-8"))
    data["actions"][0]["outcome"] += " | updated"
    gen.write_text(json.dumps(data), encoding="utf-8")
    _run("refresh", ws, "--generated", gen)
    out = tmp_path / "share.md"
    assert "no fresh approval" in _run("export", ws, "--out", out, check=False)
    digest = _run("preview", ws).rsplit("digest: ", 1)[1].strip()
    assert "does not match" in _run("approve", ws, "--digest", "0" * 64, check=False)
    _run("approve", ws, "--digest", digest)
    _run("approve-action", ws, "A1")  # projection changes after approval
    assert "changed after approval" in _run("export", ws, "--out", out, check=False)
    digest = _run("preview", ws).rsplit("digest: ", 1)[1].strip()
    _run("approve", ws, "--digest", digest)
    _run("export", ws, "--out", out)
    assert "no fresh approval" in _run("export", ws, "--out", tmp_path / "again.md", check=False)
    assert hashlib.sha256(out.read_bytes()).hexdigest() == digest
    text = out.read_text(encoding="utf-8")
    assert "agenda.md" not in text

    concern = "Legal sign-off may slip past the beta"
    (ws / "notes.md").write_text("[share] See S4\n[share] See Qsource123\n[share] See docs/meet.vtt\n", encoding="utf-8")
    data["questions"] = [{"id": "Q1", "text": concern, "source": "Qsource123"}]
    data["actions"][0].update(outcome=concern, source="S4")
    gen.write_text(json.dumps(data), encoding="utf-8")
    _run("refresh", ws, "--generated", gen)
    minutes = ws / "minutes.json"
    cur = json.loads(minutes.read_text(encoding="utf-8"))
    cur["title"] = concern
    minutes.write_text(json.dumps(cur), encoding="utf-8")
    _run("approve-action", ws, "A1")
    before = _run("preview", ws)
    assert concern in before
    _run("approve", ws, "--digest", before.rsplit("digest: ", 1)[1].strip())
    with (ws / "notes.md").open("a", encoding="utf-8") as fh:
        fh.write(NOTE)
    after = _run("preview", ws).split("-" * 72)[1]
    assert all(value not in after for value in (concern, "S4", "Qsource123", "docs/meet.vtt"))
    blocked = tmp_path / "blocked.md"
    assert "changed after approval" in _run("export", ws, "--out", blocked, check=False)
    assert not blocked.exists()
    assert "Q1: repeats" in _run("refresh", ws, "--generated", gen)
    assert r"Send invite list \| updated | Priya | 2027-02-20" in text
