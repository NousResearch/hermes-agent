"""meeting-prep-pack: one-event prep pack built from authorized sources.

Contract: attendees are resolved by identity (email / CRM id) before any context is attached,
so two attendees sharing a display name never merge; private correspondence is withheld; a
missing history reads as unknown, never as "no prior contact"; facts and suggested questions
stay separate.
"""

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SCRIPT = REPO / "skills/productivity/meeting-prep-pack/scripts/meeting_prep_pack.py"


def _load():
    spec = importlib.util.spec_from_file_location("meeting_prep_pack", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


BUNDLE = {
    "event": {
        "id": "evt-1", "title": "Renewal check-in", "start": "2026-12-15T14:00:00-08:00",
        "attendees": [
            {"name": "Alex Kim", "email": "alex.kim@acme.test"},
            {"name": "Alex Kim", "email": "akim@globex.test"},
            {"name": "Priya Shah", "email": "priya@acme.test"},
            {"name": "Sam Ortiz"},
        ],
    },
    "sources": [
        {"name": "crm", "searched": True, "records": [
            {"person": {"email": "alex.kim@acme.test"}, "kind": "contact",
             "date": "2026-11-02", "text": "Renewal call; asked for SSO pricing.", "ref": "crm:act-17"},
            {"person": {"email": "alex.kim@acme.test"}, "kind": "open_item",
             "date": "2026-11-02", "text": "Send SSO pricing sheet", "ref": "crm:task-4"},
            {"person": {"name": "Alex Kim"}, "kind": "contact", "date": "2026-10-01",
             "text": "Coffee chat about a job change.", "ref": "crm:act-9"},
        ]},
        {"name": "mail", "searched": True, "records": [
            {"person": {"email": "akim@globex.test"}, "kind": "contact", "date": "2026-12-01",
             "text": "Personal note about a family matter.", "private": True, "ref": "mail:m-88"},
        ]},
        {"name": "minutes", "searched": False, "records": []},
    ],
}


def test_same_name_attendees_stay_separate_and_private_mail_is_withheld():
    bundle = json.loads(json.dumps(BUNDLE))
    bundle["event"]["attendees"][0]["crm_id"] = "A7"
    records = bundle["sources"][0]["records"]
    records[1]["person"] = {"crm_id": "A7"}
    records.append({"private": True, "person": {"name": "Alex Kim"}, "ref": "private-filename"})
    pack = _load().build_pack(bundle)
    assert "private-filename" not in json.dumps(pack) + _load().render_markdown(pack)
    by_key = {a["key"]: a for a in pack["attendees"]}
    acme, globex = by_key["email:alex.kim@acme.test"], by_key["email:akim@globex.test"]

    assert acme["last_contact"]["date"] == "2026-11-02"
    assert [f["ref"] for f in acme["facts"]] == ["crm:act-17", "crm:task-4"]
    assert acme["same_name_as"] == ["email:akim@globex.test"]
    # The namesake gets nothing from the acme account, and its private mail is not shown.
    assert globex["facts"] == []
    assert globex["last_contact"]["status"] == "unknown"
    assert globex["withheld_private"] == 1
    rendered = _load().render_markdown(pack)
    assert "family matter" not in rendered and "job change" not in rendered
    # A name-only record is never attached to either Alex Kim.
    assert pack["unattributed"] == [{"ref": "crm:act-9", "reason": "no email or CRM id"},
                                    {"ref": "private item", "reason": "withheld"}]


def test_missing_history_is_unknown_and_questions_are_not_facts(tmp_path):
    bundle_file = tmp_path / "bundle.json"
    bundle_file.write_text(json.dumps(BUNDLE), encoding="utf-8")
    out = subprocess.run(
        [sys.executable, str(SCRIPT), str(bundle_file)],
        capture_output=True, text=True, encoding="utf-8", check=True,
    ).stdout
    assert "no prior contact" not in out.lower()
    priya = out.split("Priya Shah", 1)[1].split("\n- ", 1)[0]
    assert "unknown" in priya and "crm, mail" in priya and "minutes not checked" in priya
    assert "Sam Ortiz" in out and "identity unresolved" in out
    facts, questions = out.split("## Facts", 1)[1].split("## Suggested questions", 1)
    assert "SSO pricing sheet" in facts and "[crm:task-4]" in facts
    assert "?" not in facts
    assert "Send SSO pricing sheet" in questions and "suggestion" in questions.lower()
