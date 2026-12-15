"""Invariants for meeting-action-items speaker renames (real subprocess runs)."""
import hashlib
import json
import subprocess
import sys
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[2] / "skills/productivity/meeting-action-items/scripts"

GENERATED = {
    "decisions": [{"id": "D1", "text": "Party is on May 9", "speaker": "SPEAKER_01",
                   "recording": "rec-a", "source": "rec-a 00:00:12"}],
    "actions": [
        {"id": "A1", "outcome": "Book the hall", "owner": "Speaker 2", "due": "2027-04-02",
         "recording": "rec-a", "source": "rec-a 00:00:20 Speaker 2"},
        {"id": "A2", "outcome": "Order chairs", "owner": "Speaker 2?", "owner_uncertain": True,
         "recording": "rec-a", "source": "rec-a 00:00:41"},
        {"id": "A3", "outcome": "Send guest list", "owner": "Speaker 2", "due": "2027-04-01",
         "recording": "rec-a", "source": "rec-a 00:00:45"},
        {"id": "A4", "outcome": "Print flyers", "owner": "Speaker 2", "recording": "rec-b",
         "source": "rec-b 00:00:11"},
        {"id": "A5", "outcome": "Pick a caterer", "owner": "", "source": "rec-a 00:00:50"},
    ],
}
REC_A = {"segments": [
    {"speaker": "SPEAKER_01", "start": 12, "end": 19, "text": "Lock May 9."},
    {"speaker": "SPEAKER_02", "start": 20, "end": 31, "text": "I'll book the hall."},
    {"start": 48, "end": 52, "text": "(crosstalk)"},
    {"speaker": "SPEAKER_02", "start": 53, "end": 60, "text": "Agreed."},
]}
REC_B = "[00:00:05] Speaker 1: Flyer follow-up.\n[00:00:11] Speaker 2: I will print flyers.\n"


def _run(script, *args, check=True, cwd=None):
    proc = subprocess.run([sys.executable, "-I", str(SCRIPTS / script), *map(str, args)], cwd=cwd,
                          capture_output=True, text=True, encoding="utf-8", check=False)
    assert (proc.returncode == 0) == check, proc.stdout + proc.stderr
    return proc.stdout + proc.stderr


def _meeting(tmp_path):
    ws = tmp_path / "ws"
    (tmp_path / "gen.json").write_text(json.dumps(GENERATED), encoding="utf-8")
    (tmp_path / "rec-a.json").write_text(json.dumps(REC_A), encoding="utf-8")
    (tmp_path / "rec-b.txt").write_text(REC_B, encoding="utf-8")
    _run("minutes.py", "init", ws, "--title", "Party", "--date", "2027-03-20")
    _run("minutes.py", "refresh", ws, "--generated", tmp_path / "gen.json")
    _run("minutes.py", "approve-action", ws, "A3")
    _run("speakers.py", "ingest", ws, "--recording", "rec-a", "--transcript", tmp_path / "rec-a.json")
    _run("speakers.py", "ingest", ws, "--recording", "rec-b", "--transcript", tmp_path / "rec-b.txt")
    return ws


def _digest(ws):
    return {n: hashlib.sha256((ws / n).read_bytes()).hexdigest() for n in ("minutes.json", "share.json", "notes.md")}


def test_rename_after_minutes_updates_one_recording_and_keeps_uncertain_and_approved(tmp_path):
    ws = _meeting(tmp_path)
    before = _digest(ws)
    _run("speakers.py", "rename", ws, "--recording", "rec-a", "Speaker 2", "Dana Okafor")
    spans = _run("speakers.py", "spans", ws)
    rec_a, rec_b = spans.split("## rec-b")
    assert rec_a.count("Dana Okafor (SPEAKER_02)") == 2 and "(no speaker): (crosstalk)" in rec_a
    assert "Dana" not in rec_b and "Speaker 2: I will print flyers." in rec_b
    _run("speakers.py", "proposals", ws, "--out", tmp_path / "p.json")
    actions = {a["id"]: a for a in json.loads((tmp_path / "p.json").read_text(encoding="utf-8-sig"))["actions"]}
    assert actions["A1"]["owner"] == "Dana Okafor" and actions["A1"]["source"].endswith("Dana Okafor")
    assert actions["A2"]["owner"] == "Speaker 2?"      # uncertain: never resolved by a rename
    assert actions["A3"]["owner"] == "Speaker 2"       # approved record: held
    assert actions["A4"]["owner"] == "Speaker 2"       # other recording's Speaker 2
    assert actions["A5"]["owner"] == "unresolved"
    assert _digest(ws) == before                        # minutes/share/notes never written
    assert "Dana Okafor" in _run("minutes.py", "refresh", ws, "--generated", tmp_path / "p.json",
                                 "--expect-rev", "1") + _run("minutes.py", "show", ws)


def test_repeated_correction_keeps_label_and_respects_uncertain_decisions(tmp_path):
    ws = _meeting(tmp_path)
    gen = json.loads((tmp_path / "gen.json").read_text(encoding="utf-8"))
    gen["actions"][0].update(source="SPEAKER_02 00:20", outcome="SPEAKER_02 will call")
    gen["decisions"] = [
        dict(id="D1", owner="Speaker 2", owner_uncertain=True, recording="rec-a", text="Speaker 2 agreed", source="S1"),
        dict(id="D2", speaker="Speaker 2", text="Ambiguous", source="S2"),
        dict(id="D3", speaker="Will", recording="rec-c", text="Will will send the draft", source="S3"),
        dict(id="D4", speaker="SPEAKER_02", recording="rec-a", text="Speaker 2 agreed", source="SPEAKER_02"),
    ]
    (tmp_path / "will.txt").write_text("[00:00:01] Will: Hello", encoding="utf-8")
    _run("speakers.py", "ingest", ws, "--recording", "rec-c", "--transcript", tmp_path / "will.txt")
    path = tmp_path / "input.json"
    path.write_text(json.dumps(gen), encoding="utf-8")
    for name in ("Dana", "Robin"):
        _run("minutes.py", "refresh", ws, "--generated", path)
        _run("speakers.py", "rename", ws, "--recording", "rec-a", "Speaker 2", name)
        path = tmp_path / f"{name}.json"
        report = _run("speakers.py", "proposals", ws, "--out", path)
        result = json.loads(path.read_text(encoding="utf-8"))
        assert result["decisions"][:3] == gen["decisions"][:3]
        assert "ambiguous: Speaker 2" in report and "uncertain" in report
        assert result["decisions"][3]["text"] == f"{name} agreed"
        action = result["actions"][0]
        assert (action["owner"], action["source"], action["outcome"]) == (name, f"{name} 00:20", f"{name} will call")

    _run("minutes.py", "refresh", ws, "--generated", path)
    _run("speakers.py", "ingest", ws, "--recording", "rec-a", "--replace", "--transcript", tmp_path / "rec-b.txt")
    _run("speakers.py", "rename", ws, "--recording", "rec-a", "Speaker 2", "Casey")
    out = tmp_path / "replaced.json"
    assert "recording changed" in _run("speakers.py", "proposals", ws, "--out", out)
    assert json.loads(out.read_text(encoding="utf-8"))["actions"][0]["owner"] == "Robin"


def test_rename_refuses_ambiguous_or_unknown_labels(tmp_path):
    ws = _meeting(tmp_path)
    assert "has no speaker" in _run("speakers.py", "rename", ws, "--recording", "rec-a", "Speaker 9", "X",
                                    check=False)
    _run("speakers.py", "rename", ws, "--recording", "rec-a", "Speaker 1", "Lee Park")
    assert "already named" in _run("speakers.py", "rename", ws, "--recording", "rec-a", "Speaker 2",
                                   "lee park", check=False)
    _run("speakers.py", "ingest", ws, "--recording", "rec-a", "--replace", "--transcript", tmp_path / "rec-b.txt")
    assert "Lee Park" not in _run("speakers.py", "spans", ws)
    unscoped = dict(GENERATED["actions"][3], recording=None)
    minutes = json.loads((ws / "minutes.json").read_text(encoding="utf-8-sig"))
    minutes["generated"]["actions"] = [unscoped]
    (tmp_path / "ws2").mkdir()
    for name in ("speakers.json",):
        (tmp_path / "ws2" / name).write_bytes((ws / name).read_bytes())
    (tmp_path / "ws2" / "minutes.json").write_text(json.dumps(minutes), encoding="utf-8")
    _run("speakers.py", "rename", tmp_path / "ws2", "--recording", "rec-a", "Speaker 2", "Dana Okafor")
    assert "ambiguous: Speaker 2 is in rec-a, rec-b" in _run("speakers.py", "proposals", tmp_path / "ws2")
