"""Behaviour contracts for the customer-feedback-matrix optional skill.

``scripts/feedback_matrix.py`` turns approved ticket/call exports plus the agent's proposal
clusters into a review matrix. The contracts that matter to a reader of that matrix: forwarded
copies of one request are one piece of evidence from one account, a dissenting customer is never
dropped, and the shareable version never names a confidential account.
"""

from __future__ import annotations

import csv
import importlib.util
import json
from pathlib import Path

import pytest

SCRIPT = (
    Path(__file__).resolve().parents[2]
    / "optional-skills" / "productivity" / "customer-feedback-matrix" / "scripts" / "feedback_matrix.py"
)

REQUEST = "We need SSO with Okta before we can roll this out to the whole team."


@pytest.fixture(scope="module")
def fm():
    spec = importlib.util.spec_from_file_location("feedback_matrix", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _records():
    original = {
        "id": "T-100", "source": "ticket", "account_id": "acme", "account_name": "Acme Corp",
        "confidential": "yes", "contact": "Dana Reyes", "date": "2026-11-02",
        "url": "https://help.example/tickets/100", "text": f"Hi team, {REQUEST} Thanks, Dana at Acme Corp",
    }
    forwards = [
        # Odd copies were forwarded by staff, so the export has no account on them.
        {**original, "id": f"T-10{n}", "account_id": "" if n % 2 else "acme",
         "account_name": "" if n % 2 else "Acme Corp",
         "text": f"Fwd: FW: request\nFrom: Dana Reyes\n> {original['text']}", "date": f"2026-11-0{n + 2}"}
        for n in range(1, 5)
    ]
    other = {
        "id": "C-7", "source": "call", "account_id": "globex", "account_name": "Globex",
        "confidential": "no", "contact": "Sam", "date": "2026-11-05", "url": "https://calls.example/7",
        "text": "SSO is the reason procurement is stalled. It blocks our renewal.",
    }
    dissent = {
        "id": "C-9", "source": "call", "account_id": "initech", "account_name": "Initech",
        "confidential": "no", "contact": "Lee", "date": "2026-11-06", "url": "https://calls.example/9",
        "text": "Honestly we do not want SSO forced on us; password login is fine for contractors.",
    }
    return [original, *forwards, other, dissent]


def _clusters():
    members = [
        {"record": rid, "excerpt": REQUEST, "stance": "supports", "urgency": "high", "why": "rollout gated"}
        for rid in ("T-100", "T-101", "T-102", "T-103", "T-104")
    ]
    members.append({"record": "C-7", "excerpt": "It blocks our renewal.", "stance": "supports",
                    "urgency": "blocker", "why": "renewal at risk"})
    members.append({"record": "C-9", "excerpt": "we do not want SSO forced on us", "stance": "contradicts",
                    "urgency": "normal", "why": "contractor access"})
    return {"proposals": [{"id": "P1", "title": "Okta SSO", "route_hint": "identity team", "members": members}]}


def test_forwarded_copies_count_once_and_dissent_stays_visible(fm, tmp_path: Path) -> None:
    # Through a real CSV export: forwarded bodies span several lines inside quoted cells.
    export = tmp_path / "tickets.csv"
    with export.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(_records()[0]))
        writer.writeheader()
        writer.writerows(_records())
    matrix = fm.build_matrix(fm.load_records(export), _clusters())
    proposal = matrix["proposals"][0]

    assert [e["record"] for e in proposal["supporting"]] == ["T-100", "C-7"]
    assert proposal["supporting"][0]["collapsed"] == ["T-101", "T-102", "T-103", "T-104"]
    assert proposal["supporting_accounts"] == 2
    assert [e["record"] for e in proposal["contradicting"]] == ["C-9"]
    assert proposal["contradicting_accounts"] == 1
    assert "blocker" in proposal["urgency_rationale"] and "renewal at risk" in proposal["urgency_rationale"]

    rendered = fm.render_markdown(matrix)
    assert "Contradicting" in rendered and "we do not want SSO forced on us" in rendered
    assert "advisory" in rendered.lower()


def test_shareable_aliases_confidential_account_and_rejects_invented_excerpts(fm) -> None:
    clusters = _clusters()
    clusters["proposals"][0]["members"].append(
        {"record": "C-7", "excerpt": "We will churn tomorrow.", "stance": "supports", "urgency": "blocker"}
    )
    matrix = fm.build_matrix(_records(), clusters, shareable=True)
    text = fm.render_markdown(matrix) + json.dumps(matrix)

    for leaked in ("Acme", "acme", "Dana", "help.example/tickets/100"):
        assert leaked not in text
    assert "Confidential account 1" in text
    assert "Globex" in text and "https://calls.example/7" in text
    assert matrix["rejected"] == [{"record": "C-7", "excerpt": "We will churn tomorrow.",
                                   "reason": "excerpt not found in source record"}]
