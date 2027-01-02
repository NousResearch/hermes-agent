"""Renewal brief: a dated, account-specific review note that never mixes or promises.

Runs the shipped helper as a subprocess on an exported worksheet, the way the skill tells the
agent to, and reads the note it prints.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "optional-skills" / "productivity" / "renewal-brief" / "scripts" / "renewal_brief.py"


def _run(tmp_path: Path, sheet: dict) -> tuple[dict, str]:
    path = tmp_path / "acme.json"
    path.write_text(json.dumps(sheet), encoding="utf-8")
    cmd = [sys.executable, str(SCRIPT), "build", str(path)]
    result = subprocess.run(cmd + ["--json"], capture_output=True, text=True, encoding="utf-8", check=True, stdin=subprocess.DEVNULL)
    note = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", check=True, stdin=subprocess.DEVNULL).stdout
    return json.loads(result.stdout), note


def _sheet(**extra) -> dict:
    sheet = {
        "account_id": "ACME-1",
        "as_of": "2027-02-01",
        "lookback_days": 90,
        "sources": [
            {"id": "crm", "label": "CRM company and deal export"},
            {"id": "tickets", "label": "Support ticket export"},
            {"id": "usage", "label": "Usage export"},
        ],
        "accounts": [
            {"account_id": "ACME-1", "name": "Acme", "merged_from": ["BETA-9"], "source": "crm"},
            {"account_id": "BETA-9", "name": "Beta Labs", "merged_into": "ACME-1", "source": "crm"},
        ],
        "agreements": [
            {"account_id": "ACME-1", "agreement_id": "MSA-7", "status": "current", "renewal_date": "2027-03-31",
             "terms": {"seats": 50, "annual_fee": "60,000 USD"}, "source": "crm"},
            {"account_id": "BETA-9", "agreement_id": "ORD-2", "status": "current", "renewal_date": "2027-06-30",
             "terms": {"seats": 10}, "source": "crm"},
        ],
        "issues": [
            {"account_id": "ACME-1", "id": "T-1", "title": "SSO login loop", "status": "open", "opened": "2027-01-10", "source": "tickets"},
            {"account_id": "ACME-1", "id": "T-0", "title": "Old export bug", "status": "open", "opened": "2026-06-01", "source": "tickets"},
            {"account_id": "BETA-9", "id": "B-4", "title": "Billing address wrong", "status": "open", "opened": "2027-01-20", "source": "tickets"},
        ],
    }
    sheet.update(extra)
    return sheet


def test_merger_with_two_renewal_dates_is_ambiguous_and_records_stay_apart(tmp_path):
    usage = [
        {"account_id": "ACME-1", "period": "2026-11", "metric": "active_seats", "value": 40, "source": "usage"},
        {"account_id": "ACME-1", "period": "2027-01", "metric": "active_seats", "value": 30, "source": "usage"},
        {"account_id": "BETA-9", "period": "2027-01", "metric": "active_seats", "value": 9, "source": "usage"},
    ]
    brief, note = _run(tmp_path, _sheet(usage=usage))

    assert brief["status"] == "needs-review"
    assert brief["renewal_date"] is None  # never pick one of two conflicting dates
    kinds = {a["kind"] for a in brief["ambiguities"]}
    assert {"account-merger", "renewal-date-conflict"} <= kinds
    # The merged account's records are named, never folded into the target's sections.
    assert [i["id"] for i in brief["issues"]] == ["T-1"]  # T-0 is outside the lookback, B-4 is BETA-9's
    assert brief["usage"]["active_seats"]["values"] == [40, 30]
    assert brief["usage"]["active_seats"]["direction"] == "down"
    assert brief["linked_accounts"] == [{"account_id": "BETA-9", "relation": "merged into ACME-1",
                                         "issues": 1, "usage_rows": 1, "agreements": 1}]
    # Terms are reported as recorded, never as an offer; no customer copy is drafted.
    for term in brief["agreements"][0]["terms"]:
        assert term["state"] == "recorded, unconfirmed"
    assert "B-4" not in note and "Billing address" not in note
    assert "Customer-facing copy: none drafted" in note
    assert "Which renewal date governs" in note


def test_missing_usage_export_is_a_coverage_gap_not_a_flat_trend(tmp_path):
    sheet = _sheet(accounts=[{"account_id": "ACME-1", "name": "Acme", "source": "crm"}])
    sheet["agreements"] = sheet["agreements"][:1]
    brief, note = _run(tmp_path, sheet)

    assert brief["usage"] == {}
    assert any(g["area"] == "usage" for g in brief["coverage_gaps"])
    assert brief["status"] == "needs-review"
    assert brief["renewal_date"] == "2027-03-31"
    assert "Usage trend: unknown (no usage export rows for ACME-1" in note


def _complete_sheet(**extra) -> dict:
    """One account, every export supplied and readable: the control that is ready-for-review."""
    sheet = _sheet(accounts=[{"account_id": "ACME-1", "name": "Acme", "source": "crm"}])
    sheet["agreements"] = sheet["agreements"][:1]
    sheet["sources"].append({"id": "notes", "label": "Meeting notes"})
    sheet["usage"] = [
        {"account_id": "ACME-1", "period": "2026-11", "metric": "active_seats", "value": 40, "source": "usage"},
        {"account_id": "ACME-1", "period": "2026-12", "metric": "active_seats", "value": 30, "source": "usage"},
    ]
    sheet["conversations"] = [{"account_id": "ACME-1", "date": "2027-01-15", "summary": "Asked about pricing",
                               "source": "notes"}]
    sheet.update(extra)
    return sheet


def test_usage_is_dated_by_period_and_unusable_values_are_gaps(tmp_path):
    brief, _ = _run(tmp_path, _complete_sheet())
    assert brief["status"] == "ready-for-review" and brief["coverage_gaps"] == []

    sheet = _complete_sheet()
    # A later correction to November must not reorder the series, and February (still open at
    # as_of) must stay out even though its row was edited inside the window.
    sheet["usage"][0]["updated"] = "2027-01-20"
    sheet["usage"].append({"account_id": "ACME-1", "period": "2027-02", "updated": "2027-02-01",
                           "metric": "active_seats", "value": 99, "source": "usage"})
    sheet["usage"].append({"account_id": "ACME-1", "period": "2026-12", "metric": "api_calls", "value": None,
                           "source": "usage"})
    brief, _ = _run(tmp_path, sheet)
    assert brief["usage"]["active_seats"]["values"] == [40, 30]
    assert brief["usage"]["active_seats"]["direction"] == "down"
    assert [g["area"] for g in brief["coverage_gaps"]] == ["usage"]
    assert "api_calls 2026-12=None" in brief["coverage_gaps"][0]["detail"]
    assert brief["status"] == "needs-review"


def test_missing_dates_resolved_tickets_and_linked_sources_are_reported_truthfully(tmp_path):
    sheet = _complete_sheet()
    for issue in sheet["issues"]:
        issue["status"] = "resolved"  # supplied export, nothing open: not a missing export
    brief, _ = _run(tmp_path, sheet)
    assert brief["issues"] == [] and brief["coverage_gaps"] == [] and brief["status"] == "ready-for-review"

    sheet["agreements"].append({"account_id": "ACME-1", "agreement_id": "ADD-3", "status": "current",
                                "terms": {"seats": 5}, "source": "crm"})
    brief, note = _run(tmp_path, sheet)
    assert brief["renewal_date"] is None and brief["status"] == "needs-review"
    assert [g["area"] for g in brief["coverage_gaps"]] == ["renewal_date"]
    assert "What is the renewal date" in note

    merger = _sheet(usage=_complete_sheet()["usage"], conversations=_complete_sheet()["conversations"])
    merger["sources"].append({"id": "notes", "label": "Meeting notes"})
    merger["agreements"][1]["source"] = "legacy-erp"  # BETA-9's agreement drives the date conflict
    brief, _ = _run(tmp_path, merger)
    assert any(g["area"] == "sources" and "BETA-9" in g["detail"] and "legacy-erp" in g["detail"]
               for g in brief["coverage_gaps"])
