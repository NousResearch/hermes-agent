"""Relationship context for an incoming email (google-workspace optional skill).

The helper runs the user's authorized lookup commands, links their records to the
sender only by a confirmed identity, and keeps that context apart from the message.
"""

import json
import subprocess
import sys
from pathlib import Path

SCRIPT = (
    Path(__file__).resolve().parents[2]
    / "optional-skills/productivity/google-workspace/scripts/relationship_context.py"
)

CRM_RECORDS = [
    {"account": "Acme Robotics", "emails": ["dana@acme-robotics.com"], "domains": ["acme-robotics.com"],
     "kind": "deal", "title": "Acme Robotics renewal", "status": "open", "date": "2026-11-20",
     "url": "https://crm.example.test/deals/41"},
    {"account": "Acme Robotics", "emails": ["dana@acme-robotics.com"], "kind": "commitment",
     "title": "Send the revised SOW by Dec 12", "date": "2026-12-01", "url": "https://crm.example.test/notes/7"},
    {"account": "Acme Robotics", "emails": ["dana@acme-robotics.com"], "kind": "interaction",
     "title": "Call about renewal terms", "date": "2026-11-20", "url": "https://crm.example.test/calls/3"},
    {"account": "Acme Corp", "emails": ["lee@acmecorp.test"], "domains": ["acme.test"],
     "kind": "deal", "title": "Acme Corp pilot", "status": "open", "date": "2026-10-02",
     "url": "https://crm.example.test/deals/12"},
    {"account": "Acme Logistics", "emails": ["ops@acme.test"], "domains": ["acme.test"],
     "kind": "deal", "title": "Acme Logistics expansion", "status": "open", "date": "2026-09-14",
     "url": "https://crm.example.test/deals/19"},
]


def _source(tmp_path: Path, name: str, payload, *, exit_code: int = 0, stderr: str = "", **extra) -> dict:
    script = tmp_path / f"{name}_lookup.py"
    script.write_text(
        "import json, sys\n"
        f"sys.stderr.write({stderr!r})\n"
        f"print(json.dumps({payload!r}))\n"
        f"sys.exit({exit_code})\n",
        encoding="utf-8",
    )
    return {"name": name, "argv": [sys.executable, str(script), "{sender}"], **extra}


def _run(tmp_path: Path, sender: str, sources: list[dict]) -> dict:
    message = {"id": "m1", "from": sender, "subject": "Quick question about Acme",
               "date": "Mon, 14 Dec 2026 09:02:00 -0800", "body": "Acme Corp asked me to reach out."}
    (tmp_path / "message.json").write_text(json.dumps(message), encoding="utf-8")
    (tmp_path / "sources.json").write_text(json.dumps({"sources": sources}), encoding="utf-8")
    proc = subprocess.run(
        [sys.executable, str(SCRIPT), "--message", str(tmp_path / "message.json"),
         "--sources", str(tmp_path / "sources.json"), "--json"],
        capture_output=True, text=True, encoding="utf-8", timeout=60, check=False,
    )
    assert proc.returncode == 0, proc.stderr
    return json.loads(proc.stdout)


def test_only_a_confirmed_sender_joins_a_client(tmp_path):
    crm = _source(tmp_path, "crm", CRM_RECORDS)

    # A new person at a domain two clients share, who names one of them in the body: no join.
    ambiguous = _run(tmp_path, "Sam Ortiz <sam@acme.test>", [crm])
    assert ambiguous["context"] == []
    assert ambiguous["mode"] == "email_only"
    assert any("acme.test" in note and "Acme Corp" in note and "Acme Logistics" in note
               for note in ambiguous["not_linked"])

    # One of the two clients' source drops out: the domain still proves nothing about this sender.
    one_left = _source(tmp_path, "crm_partial", [r for r in CRM_RECORDS if r["account"] != "Acme Logistics"])
    assert _run(tmp_path, "Sam Ortiz <sam@acme.test>", [one_left])["context"] == []

    # The exact address on file links the account's deal, commitment and call, each cited. A newer
    # document found by searching the address is a search hit, not context or a last interaction.
    drive = _source(tmp_path, "drive", [{"name": "Acme notes", "modifiedTime": "2026-12-02T10:00:00Z",
                                          "webViewLink": "https://drive.example.test/d/1"}], keyed_by="sender")
    confirmed = _run(tmp_path, "Dana Reyes <dana@acme-robotics.com>", [crm, drive])
    assert confirmed["mode"] == "with_context"
    assert {item["account"] for item in confirmed["context"]} == {"Acme Robotics"}
    deal = next(item for item in confirmed["context"] if item["kind"] == "deal")
    assert (deal["source"], deal["date"], deal["url"], deal["matched_by"]) == (
        "crm", "2026-11-20", "https://crm.example.test/deals/41", "exact address")
    assert confirmed["last_interaction"] == {"date": "2026-11-20", "source": "crm",
                                             "url": "https://crm.example.test/calls/3"}
    assert [m["title"] for m in confirmed["mentions"]] == ["Acme notes"]
    assert all(item["source"] == "crm" for item in confirmed["context"])
    assert confirmed["message"]["from"] == "Dana Reyes <dana@acme-robotics.com>"


def test_revoked_access_removes_that_sources_context(tmp_path):
    # Not signed in (exit 3) while still printing records: none of them reach the result.
    revoked = _source(tmp_path, "crm", CRM_RECORDS, exit_code=3)
    result = _run(tmp_path, "Dana Reyes <dana@acme-robotics.com>", [revoked])
    assert result["context"] == []
    assert result["last_interaction"] is None
    assert result["mode"] == "email_only"
    [coverage] = result["coverage"]
    assert (coverage["source"], coverage["status"]) == ("crm", "access_revoked")
    assert "renewal" not in json.dumps(result)
