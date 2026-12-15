"""Action drafts must still be safe at Start, including reopening after a notes edit."""
import json
from pathlib import Path
import subprocess
import sys


SCRIPTS = Path(__file__).resolve().parents[2] / "skills/productivity/meeting-action-items/scripts"


def test_draft_context_rechecked_on_start_and_reopen(tmp_path):
    ws = tmp_path / "workspace"
    minutes = [sys.executable, "-I", str(SCRIPTS / "minutes.py")]
    start = [sys.executable, "-I", str(SCRIPTS / "action_review.py"), "start", ws, "A1"]
    subprocess.run([*minutes, "init", ws, "--title", "Beta", "--date", "2027-02-14"], check=True)
    gen = tmp_path / "generated.json"
    private = "Delay briefing until the client signs"
    (ws / "notes.md").write_text(private, encoding="utf-8")
    action = {"id": "A1", "outcome": "Send invite list", "source": "[00:05:01] Sam", "quote": "Invite the partners"}
    for change in ({"source": "docs/meeting.vtt"}, {"quote": private}, {"owner": private}, {}):
        gen.write_text(json.dumps({"decisions": [], "questions": [], "actions": [action | change]}), encoding="utf-8")
        subprocess.run([*minutes, "refresh", ws, "--generated", gen], check=True)
        result = subprocess.run(start, check=False, capture_output=True, text=True)
        if change:
            assert result.returncode == 2 and not list((ws / "drafts").glob("*.json"))
        else:
            assert result.returncode == 0, result.stderr
    (ws / "notes.md").write_text(action["quote"], encoding="utf-8")
    assert subprocess.run(start, check=False, capture_output=True).returncode == 2
