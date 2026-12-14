"""daily-interview helper: reads only chosen files and appends each entry once."""
import json
import subprocess
import sys
from pathlib import Path

SCRIPT = (Path(__file__).resolve().parents[2]
          / "optional-skills/productivity/daily-interview/scripts/daily_entry.py")


def _run(*args):
    proc = subprocess.run([sys.executable, str(SCRIPT), *map(str, args)],
                          capture_output=True, text=True, encoding="utf-8", check=False)
    return proc.returncode, json.loads(proc.stdout or proc.stderr)


def _entry(tmp_path, entry_id, answers):
    path = tmp_path / f"{entry_id}.json"
    path.write_text(json.dumps({"id": entry_id, "links": ["2026-12-13"], "answers": answers,
                                "agent": ["Goals note lists the parser fix first."]}), encoding="utf-8")
    return path


def _preview_and_append(vault, private, entry):
    common = ("--note-dir", vault / "daily", "--date", "2026-12-14", "--entry", entry, "--protect", private)
    rc, shown = _run("preview", *common)
    assert rc == 0
    rc, done = _run("append", *common, "--confirm", shown["sha256"])
    assert rc == 0
    return shown, done


def test_interview_reads_only_chosen_files_and_appends_once(tmp_path):
    vault = tmp_path / "vault"
    private = vault / "Private"
    private.mkdir(parents=True)
    (private / "diary.md").write_text("secret", encoding="utf-8")
    (vault / "Goals.md").write_text("Ship the parser fix", encoding="utf-8")
    (vault / "Unchosen.md").write_text("never read", encoding="utf-8")

    rc, got = _run("gather", "--note-dir", vault / "daily", "--date", "2026-12-14",
                   "--source", vault / "Goals.md", "--source", private / "diary.md",
                   "--protect", private)
    assert rc == 0 and got["note_exists"] is False
    assert [s.get("text") for s in got["sources"]] == ["Ship the parser fix", None]
    assert "protected" in got["sources"][1]["refused"]
    assert "never read" not in json.dumps(got) and "secret" not in json.dumps(got)

    first = _entry(tmp_path, "morning-1", [{"question": "Q1?", "answer": "Parser fix."},
                                           {"question": "Q2?", "answer": None}])
    shown, done = _preview_and_append(vault, private, first)
    note = vault / "daily" / "2026-12-14.md"
    assert done["status"] == "created" and shown["creates_note"] is True
    assert "_(skipped)_" in note.read_text(encoding="utf-8-sig")
    assert "> - Goals note lists the parser fix first." in shown["block"]

    user_text = note.read_bytes() + b"My own paragraph, written by hand.\n"
    note.write_bytes(user_text)
    assert _preview_and_append(vault, private, first)[1]["status"] == "already-appended"
    second = _entry(tmp_path, "morning-2", [{"question": "Q3?", "answer": "Lunch walk."}])
    assert _preview_and_append(vault, private, second)[1]["status"] == "appended"
    final = note.read_bytes()
    assert final.startswith(user_text) and final.count(b"morning-1 start") == 1


def test_append_refuses_unpreviewed_entry_and_protected_note(tmp_path):
    vault = tmp_path / "vault"
    entry = _entry(tmp_path, "morning-1", [{"question": "Q1?", "answer": "A."}])
    rc, err = _run("append", "--note-dir", vault, "--date", "2026-12-14", "--entry", entry,
                   "--confirm", "0" * 64)
    assert rc == 2 and "preview again" in err["error"]
    rc, err = _run("preview", "--note-dir", vault / "Private", "--date", "2026-12-14",
                   "--entry", entry, "--protect", vault / "Private")
    assert rc == 2 and "protected" in err["error"]
    assert not vault.exists()
