"""Behaviour contracts for the document-to-action-items reconciliation helpers.

Both helpers are read-only: they turn extracted invoice / receipt data into a
cited exception worksheet plus unsent drafts, and never approve a payment or
submit a reimbursement.
"""

import csv
import json
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPTS = (
    Path(__file__).resolve().parents[2]
    / "skills"
    / "productivity"
    / "document-to-action-items"
    / "scripts"
)


def _run(script: str, data: dict, tmp_path: Path, *args: str) -> dict:
    tmp_path.mkdir(parents=True, exist_ok=True)
    src = tmp_path / "input.json"
    src.write_text(json.dumps(data), encoding="utf-8")
    out = tmp_path / "out"
    proc = subprocess.run(
        [sys.executable, "-I", str(SCRIPTS / script), str(src), "--out-dir", str(out), *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    summary = json.loads(proc.stdout)
    summary["_out"] = out
    return summary


def _rows(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


PO = {
    "po": "PO-100",
    "vendor": "Acme Supply, Inc.",
    "currency": "USD",
    "source": "po-100.pdf#p1",
    "lines": [{"line": "1", "description": "Widget", "qty": "10", "unit_price": "100.00"}],
}


def _invoice(inv_id, qty, *, po="PO-100", currency="USD", vendor="ACME SUPPLY INC", page=1):
    return {
        "invoice_id": inv_id,
        "vendor": vendor,
        "po": po,
        "currency": currency,
        "date": f"2026-11-0{page}",
        "source": f"invoices.pdf#p{page}",
        "lines": [{"po_line": "1", "qty": str(qty), "unit_price": "100.00"}],
    }


def test_partial_invoices_reconcile_and_exceptions_stay_separate(tmp_path):
    data = {
        "purchase_orders": [PO, {**PO, "po": "PO-200", "source": "po-200.pdf#p1"}],
        "invoices": [
            _invoice("INV-001", 4, page=1),
            _invoice("INV-002", 6, page=2),
            # Same invoice number, different punctuation/case: a duplicate.
            _invoice("inv 001", 4, page=3),
            # Right PO, wrong currency: never converted or matched.
            _invoice("INV-003", 1, po="PO-200", currency="EUR", page=4),
            # No PO reference: the vendor has open POs, but the name alone
            # must not match it.
            _invoice("INV-004", 1, po="", page=5),
        ],
    }
    summary = _run("reconcile_invoices.py", data, tmp_path)

    status = {r["invoice_id"]: r["status"] for r in _rows(summary["_out"] / "invoices.csv")}
    assert status["INV-001"] == status["INV-002"] == "matched"
    assert status["inv 001"] == status["INV-003"] == status["INV-004"] == "exception"

    codes = {}
    for row in _rows(summary["_out"] / "exceptions.csv"):
        codes.setdefault(row["invoice_id"], set()).add(row["code"])
        assert row["source"], "every exception cites its source"
    assert codes["inv 001"] == {"DUPLICATE_INVOICE"}
    assert codes["INV-003"] == {"CURRENCY_MISMATCH"}
    assert codes["INV-004"] == {"MISSING_PO"}
    assert "INV-001" not in codes and "INV-002" not in codes

    balance = {(r["po"], r["line"]): r for r in _rows(summary["_out"] / "po_balance.csv")}
    assert balance[("PO-100", "1")]["remaining_qty"] == "0"
    # The duplicate did not consume the PO.
    assert balance[("PO-100", "1")]["billed_qty"] == "10"
    assert summary["payment_approved"] is False


def test_prior_billing_and_tolerances_are_explicit(tmp_path):
    data = {
        "purchase_orders": [PO],
        "prior_billing": [
            {"po": "PO-100", "line": "1", "qty": "8", "invoice_id": "INV-OLD", "source": "ledger.xlsx#Sheet1!A2"}
        ],
        "invoices": [
            {**_invoice("INV-010", 2), "lines": [{"po_line": "1", "qty": "2", "unit_price": "101.00"}]},
            # 8 prior + 2 above leaves 2; billing 3 more overruns the PO line.
            _invoice("INV-011", 3, page=2),
            # Re-billing a prior invoice number is a duplicate too.
            _invoice("INV OLD", 1, page=3),
        ],
    }
    strict = _run("reconcile_invoices.py", data, tmp_path / "strict")
    codes = {r["invoice_id"]: r["code"] for r in _rows(strict["_out"] / "exceptions.csv")}
    assert codes["INV-010"] == "PRICE_VARIANCE"
    assert codes["INV-011"] == "OVER_BILLED"
    assert codes["INV OLD"] == "DUPLICATE_INVOICE"

    tolerant = _run("reconcile_invoices.py", data, tmp_path / "tol", "--price-tolerance-pct", "1")
    status = {r["invoice_id"]: r["status"] for r in _rows(tolerant["_out"] / "invoices.csv")}
    assert status["INV-010"] == "matched"
    assert tolerant["tolerances"]["price_tolerance_pct"] == "1"


def test_invoice_drafts_are_unsent_and_grouped_by_vendor(tmp_path):
    data = {"purchase_orders": [PO], "invoices": [_invoice("INV-004", 1, po="PO-999")]}
    summary = _run("reconcile_invoices.py", data, tmp_path)
    drafts = list((summary["_out"] / "drafts").glob("*.md"))
    assert len(drafts) == 1
    text = drafts[0].read_text(encoding="utf-8")
    assert text.startswith("DRAFT")
    assert "not sent" in text.lower()
    assert "INV-004" in text and "invoices.pdf#p1" in text


POLICY = {
    "rules": [
        {"id": "MEAL-1", "category": "meals", "max_per_person": "75.00", "citation": "Travel policy §4.2"},
        {"id": "RCPT-1", "category": "*", "receipt_required_over": "25.00", "citation": "Travel policy §2.1"},
        {"id": "GIFT-1", "category": "gifts", "ambiguous": True, "citation": "Travel policy §6 ('reasonable')"},
    ]
}


def test_expense_split_refund_ocr_and_ambiguous_policy(tmp_path):
    data = {
        "policy": POLICY,
        "receipts": [
            {"receipt_id": "R1", "source": "receipts.pdf#p1", "date": "2026-11-03", "merchant": "Bistro", "total": "120.00", "currency": "USD", "ocr_confidence": "0.97"},
            {"receipt_id": "R2", "source": "receipts.pdf#p2", "date": "2026-11-04", "merchant": "Cab Co", "total": "30.00", "currency": "USD", "ocr_confidence": "0.95"},
            {"receipt_id": "R3", "source": "receipts.pdf#p3", "date": "2026-11-05", "merchant": "Hotel", "total": "48.00", "currency": "USD", "ocr_confidence": "0.41"},
            {"receipt_id": "R4", "source": "receipts.pdf#p4", "date": "2026-11-06", "merchant": "Gift Shop", "total": "40.00", "currency": "USD", "ocr_confidence": "0.99"},
        ],
        "transactions": [
            {"txn_id": "T1", "date": "2026-11-04", "merchant": "Cab Co", "amount": "30.00", "card": "4111 1111 1111 1234"},
            {"txn_id": "T2", "date": "2026-11-07", "merchant": "Cab Co", "amount": "-30.00", "card": "4111 1111 1111 1234", "refund_of": "T1"},
        ],
        "claims": [
            # One meal receipt split between two people: counted once.
            {"claim_id": "C1", "owner": "dana", "date": "2026-11-03", "category": "meals", "amount": "60.00", "currency": "USD", "receipt_ref": "R1", "attendees": 1},
            {"claim_id": "C2", "owner": "lee", "date": "2026-11-03", "category": "meals", "amount": "60.00", "currency": "USD", "receipt_ref": "R1", "attendees": 1},
            {"claim_id": "C3", "owner": "dana", "date": "2026-11-04", "category": "transport", "amount": "30.00", "currency": "USD", "receipt_ref": "R2", "txn_ref": "T1"},
            {"claim_id": "C4", "owner": "lee", "date": "2026-11-05", "category": "lodging", "amount": "48.00", "currency": "USD", "receipt_ref": "R3"},
            {"claim_id": "C5", "owner": "lee", "date": "2026-11-06", "category": "gifts", "amount": "40.00", "currency": "USD", "receipt_ref": "R4"},
            {"claim_id": "C6", "owner": "dana", "date": "2026-11-08", "category": "supplies", "amount": "55.00", "currency": "USD", "receipt_ref": ""},
        ],
    }
    summary = _run("audit_expenses.py", data, tmp_path)
    out = summary["_out"]
    status = {r["claim_id"]: r["status"] for r in _rows(out / "claims.csv")}
    codes = {}
    for row in _rows(out / "exceptions.csv"):
        codes.setdefault(row["claim_id"], set()).add(row["code"])
        assert row["source"] or row["code"] == "MISSING_RECEIPT"
        assert row["rule_citation"] or row["code"] in {"REFUNDED", "LOW_OCR_CONFIDENCE"}

    assert status["C1"] == status["C2"] == "compliant"
    assert "C1" not in codes and "C2" not in codes
    assert codes["C3"] == {"REFUNDED"}
    assert status["C4"] == "needs-inspection" and codes["C4"] == {"LOW_OCR_CONFIDENCE"}
    assert status["C5"] == "unresolved" and codes["C5"] == {"POLICY_AMBIGUOUS"}
    assert codes["C6"] == {"MISSING_RECEIPT"}
    # The split receipt is counted once; the refunded charge nets to zero.
    assert summary["totals"]["receipts_counted"] == "238.00"
    assert summary["totals"]["net_card_spend"] == "0.00"
    assert summary["reimbursement_submitted"] is False
    assert not {"approved", "reimbursed", "paid"} & set(status.values())


def test_expense_double_claim_and_redacted_owner_drafts(tmp_path):
    data = {
        "policy": POLICY,
        "receipts": [
            {"receipt_id": "R1", "source": "receipts.pdf#p1", "date": "2026-11-03", "merchant": "Bistro", "total": "80.00", "currency": "USD", "ocr_confidence": "0.97", "card": "5500-0000-0000-9876"},
        ],
        "claims": [
            {"claim_id": "C1", "owner": "dana", "date": "2026-11-03", "category": "meals", "amount": "50.00", "currency": "USD", "receipt_ref": "R1", "notes": "card 5500-0000-0000-9876 acct 123456789"},
            {"claim_id": "C2", "owner": "lee", "date": "2026-11-03", "category": "meals", "amount": "50.00", "currency": "USD", "receipt_ref": "R1"},
        ],
    }
    summary = _run("audit_expenses.py", data, tmp_path)
    codes = {r["claim_id"]: r["code"] for r in _rows(summary["_out"] / "exceptions.csv")}
    assert codes == {"C1": "OVER_CLAIMED", "C2": "OVER_CLAIMED"}
    drafts = {p.stem: p.read_text(encoding="utf-8") for p in (summary["_out"] / "drafts").glob("*.md")}
    assert set(drafts) == {"dana", "lee"}
    for text in drafts.values():
        assert text.startswith("DRAFT") and "not sent" in text.lower()
        assert "5500-0000-0000-9876" not in text and "123456789" not in text
    assert "9876" in drafts["dana"]


@pytest.mark.parametrize("script", ["reconcile_invoices.py", "audit_expenses.py"])
def test_xlsx_workbook_or_nothing_written(tmp_path, script):
    """--xlsx writes the workbook, or (without openpyxl) refuses before writing anything."""
    data = (
        {"purchase_orders": [PO], "invoices": [_invoice("INV-001", 4)]}
        if script == "reconcile_invoices.py"
        else {"policy": POLICY, "receipts": [], "claims": [{"claim_id": "C1", "owner": "dana", "date": "2026-11-08", "category": "supplies", "amount": "55.00", "currency": "USD"}]}
    )
    try:
        import openpyxl
    except ImportError:
        src = tmp_path / "input.json"
        src.write_text(json.dumps(data), encoding="utf-8")
        out = tmp_path / "out"
        proc = subprocess.run(
            [sys.executable, "-I", str(SCRIPTS / script), str(src), "--out-dir", str(out), "--xlsx"],
            capture_output=True, text=True, encoding="utf-8", check=False,
        )
        assert proc.returncode != 0 and "openpyxl" in proc.stderr
        assert not out.exists()
        return
    summary = _run(script, data, tmp_path, "--xlsx")
    book = openpyxl.load_workbook(summary["_out"] / "exceptions.xlsx")
    assert "Exceptions" in book.sheetnames and "Summary" in book.sheetnames
