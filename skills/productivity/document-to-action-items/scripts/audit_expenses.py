#!/usr/bin/env python3
"""Audit expense claims against receipts, card transactions and a written policy (read-only).

Input is one UTF-8 JSON file the agent builds from OCR'd receipts, the claim
sheet, the card statement and the policy text:

    {
      "policy": {"rules": [{"id", "category" ("*" = every category), "citation",
                            "max_per_person"?, "max_per_claim"?,
                            "receipt_required_over"?, "ambiguous"?: true}]},
      "receipts":     [{"receipt_id", "source", "date", "merchant", "total",
                        "currency", "ocr_confidence", "card"?}],
      "transactions": [{"txn_id", "date", "merchant", "amount", "card"?, "refund_of"?}],
      "claims":       [{"claim_id", "owner", "date", "category", "amount", "currency",
                        "receipt_ref"?, "txn_ref"?, "attendees"?, "notes"?}]
    }

A receipt shared by several claims (a split meal) is counted once and the
claims may not add up to more than it. A refund nets its charge to zero and a
claim on a refunded charge is flagged. Low OCR confidence sends the claim to a
human (`needs-inspection`) before any amount rule runs, and a rule marked
`ambiguous` leaves the claim `unresolved` instead of guessing. Nothing is
approved, reimbursed or submitted.

Writes claims.csv, receipts.csv, exceptions.csv, drafts/<owner>.md (unsent,
card/account numbers masked) and, with --xlsx, exceptions.xlsx; prints a JSON
summary.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import date
from decimal import Decimal
from pathlib import Path

# Agents run these with ``python -I`` over untrusted documents; isolated mode
# drops the script directory from sys.path, so add it back for the sibling helper.
sys.path.insert(0, str(Path(__file__).resolve().parent))

from _worksheet import fmt2, load_input, money, redact, require_openpyxl, write_csv, write_drafts, write_xlsx

CLAIM_COLS = [
    "claim_id", "owner", "date", "category", "amount", "currency", "receipt_ref",
    "receipt_date", "receipt_total", "status", "codes", "source",
]
RECEIPT_COLS = ["receipt_id", "date", "merchant", "total", "currency", "ocr_confidence", "claimed_total", "claims", "source"]
EXCEPTION_COLS = ["claim_id", "owner", "code", "detail", "source", "rule_id", "rule_citation"]

# Most cautious status wins: a human look beats a policy question beats a finding.
STATUS_RANK = {"needs-inspection": 3, "unresolved": 2, "exception": 1, "compliant": 0}
CODE_STATUS = {"LOW_OCR_CONFIDENCE": "needs-inspection", "POLICY_AMBIGUOUS": "unresolved"}


class Books:
    """Receipts, card transactions, refunds and policy rules for one audit."""

    def __init__(self, data: dict, opts: dict):
        self.opts = opts
        self.receipts = {r["receipt_id"]: r for r in data.get("receipts", [])}
        self.txns = {t["txn_id"]: t for t in data.get("transactions", [])}
        self.refunded: dict[str, Decimal] = {}
        for txn in self.txns.values():
            if txn.get("refund_of"):
                self.refunded[txn["refund_of"]] = self.refunded.get(txn["refund_of"], Decimal(0)) - money(txn["amount"])
        self.rules = data.get("policy", {}).get("rules", [])
        self.claimed: dict[str, Decimal] = {}
        self.claims_by_receipt: dict[str, list[str]] = {}
        for claim in data.get("claims", []):
            ref = claim.get("receipt_ref") or ""
            if ref in self.receipts:
                self.claimed[ref] = self.claimed.get(ref, Decimal(0)) + money(claim["amount"])
                self.claims_by_receipt.setdefault(ref, []).append(claim["claim_id"])

    def rules_for(self, category: str) -> list[dict]:
        return [r for r in self.rules if r.get("category") in ("*", category)]


def _finding(code: str, detail: str, rule: dict | None = None) -> dict:
    rule = rule or {}
    return {"code": code, "detail": detail, "rule_id": rule.get("id", ""), "rule_citation": rule.get("citation", "")}


def _days_apart(a: str, b: str) -> int:
    return abs((date.fromisoformat(a) - date.fromisoformat(b)).days)


def _receipt_findings(claim: dict, receipt: dict | None, books: Books) -> list[dict]:
    """Documentation checks; low OCR confidence stops every amount rule."""
    amount = money(claim["amount"])
    if receipt is None:
        for rule in books.rules_for(claim.get("category", "")):
            limit = rule.get("receipt_required_over")
            if limit not in (None, "") and amount > money(limit):
                return [_finding("MISSING_RECEIPT", f"{fmt2(amount)} claimed without a receipt (required over {limit})", rule)]
        return []
    conf = Decimal(str(receipt.get("ocr_confidence", "1")))
    if conf < books.opts["ocr_min"]:
        return [_finding("LOW_OCR_CONFIDENCE", f"OCR confidence {conf} < {books.opts['ocr_min']}; inspect the receipt image before judging amounts")]
    findings = []
    if str(receipt.get("currency", "")).upper() != str(claim.get("currency", "")).upper():
        findings.append(_finding("CURRENCY_MISMATCH", f"claim {claim.get('currency')} vs receipt {receipt.get('currency')}; not converted"))
    total, claimed = money(receipt["total"]), books.claimed[receipt["receipt_id"]]
    if claimed > total:
        others = ", ".join(books.claims_by_receipt[receipt["receipt_id"]])
        findings.append(_finding("OVER_CLAIMED", f"claims {others} add up to {fmt2(claimed)} against a {fmt2(total)} receipt"))
    if claim.get("date") and receipt.get("date") and _days_apart(claim["date"], receipt["date"]) > books.opts["date_window"]:
        findings.append(_finding("DATE_MISMATCH", f"claim dated {claim['date']}, receipt dated {receipt['date']}"))
    return findings


def _policy_findings(claim: dict, books: Books) -> list[dict]:
    amount = money(claim["amount"])
    findings = []
    refunded = books.refunded.get(claim.get("txn_ref") or "", Decimal(0))
    if refunded > 0:
        what = "fully" if refunded >= amount else f"partly ({fmt2(refunded)})"
        findings.append(_finding("REFUNDED", f"card charge {claim['txn_ref']} was {what} refunded; claiming it would count the spend twice"))
    for rule in books.rules_for(claim.get("category", "")):
        if rule.get("ambiguous"):
            findings.append(_finding("POLICY_AMBIGUOUS", "policy wording leaves this category open; needs a policy owner's ruling", rule))
            continue
        per_person = amount / Decimal(str(claim.get("attendees") or 1))
        if rule.get("max_per_person") not in (None, "") and per_person > money(rule["max_per_person"]):
            findings.append(_finding("OVER_LIMIT", f"{fmt2(per_person)} per person > {rule['max_per_person']}", rule))
        if rule.get("max_per_claim") not in (None, "") and amount > money(rule["max_per_claim"]):
            findings.append(_finding("OVER_LIMIT", f"{fmt2(amount)} per claim > {rule['max_per_claim']}", rule))
    return findings


def audit(data: dict, opts: dict) -> dict:
    books = Books(data, opts)
    claims, exceptions = [], []
    for claim in data.get("claims", []):
        receipt = books.receipts.get(claim.get("receipt_ref") or "")
        findings = _receipt_findings(claim, receipt, books)
        if not any(f["code"] == "LOW_OCR_CONFIDENCE" for f in findings):
            findings += _policy_findings(claim, books)
        source = (receipt or {}).get("source", "")
        status = max((CODE_STATUS.get(f["code"], "exception") for f in findings), key=lambda s: STATUS_RANK[s], default="compliant")
        for f in findings:
            exceptions.append({"claim_id": claim["claim_id"], "owner": claim.get("owner", "unknown"), "source": source, **f})
        claims.append({
            **{k: claim.get(k, "") for k in ("claim_id", "owner", "date", "category", "currency", "receipt_ref")},
            "amount": fmt2(money(claim["amount"])), "receipt_date": (receipt or {}).get("date", ""),
            "receipt_total": (receipt or {}).get("total", ""), "status": status,
            "codes": ";".join(sorted({f["code"] for f in findings})), "source": source,
            "_notes": claim.get("notes", ""), "_card": (receipt or {}).get("card", ""),
        })
    receipts = [
        {
            **{k: r.get(k, "") for k in ("receipt_id", "date", "merchant", "currency", "ocr_confidence", "source")},
            "total": fmt2(money(r["total"])), "claimed_total": fmt2(books.claimed.get(rid, Decimal(0))),
            "claims": ";".join(books.claims_by_receipt.get(rid, [])),
        }
        for rid, r in books.receipts.items()
    ]
    totals = {
        "claimed": fmt2(sum((money(c["amount"]) for c in claims), Decimal(0))),
        "receipts_counted": fmt2(sum((money(books.receipts[rid]["total"]) for rid in books.claims_by_receipt), Decimal(0))),
        "net_card_spend": fmt2(sum((money(t["amount"]) for t in books.txns.values()), Decimal(0))),
    }
    return {"claims": claims, "receipts": receipts, "exceptions": exceptions, "totals": totals}


def _drafts(claims: list[dict], exceptions: list[dict]) -> dict[str, list[str]]:
    by_claim = {c["claim_id"]: c for c in claims}
    groups: dict[str, list[str]] = {}
    for row in exceptions:
        claim = by_claim[row["claim_id"]]
        cite = f" Policy: {row['rule_citation']}." if row["rule_citation"] else ""
        paid = f" Paid with card {redact(claim['_card'])}." if claim["_card"] else ""
        note = f" Your note: {claim['_notes']}." if claim["_notes"] else ""
        groups.setdefault(row["owner"], []).append(
            f"- Claim {row['claim_id']} ({claim['date']}, {claim['category']}, {claim['amount']} {claim['currency']}):"
            f" {row['code']} - {row['detail']}. Receipt: {row['source'] or 'none on file'}.{cite}{paid}{note}"
        )
    return groups


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("input", help="UTF-8 JSON with policy, receipts, transactions, claims")
    ap.add_argument("--out-dir", required=True, help="directory for the worksheet and drafts")
    ap.add_argument("--ocr-min-confidence", default="0.85", help="below this a receipt needs human inspection (default 0.85)")
    ap.add_argument("--date-window-days", type=int, default=3, help="allowed claim/receipt date gap (default 3)")
    ap.add_argument("--xlsx", action="store_true", help="also write exceptions.xlsx (needs openpyxl)")
    args = ap.parse_args(argv)
    if args.xlsx:
        require_openpyxl()

    opts = {"ocr_min": Decimal(args.ocr_min_confidence), "date_window": args.date_window_days}
    result = audit(load_input(args.input), opts)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    tables = [
        ("Exceptions", EXCEPTION_COLS, result["exceptions"], "exceptions.csv"),
        ("Claims", CLAIM_COLS, result["claims"], "claims.csv"),
        ("Receipts", RECEIPT_COLS, result["receipts"], "receipts.csv"),
    ]
    for _, cols, rows, name in tables:
        write_csv(out / name, cols, rows)
    statuses = [c["status"] for c in result["claims"]]
    summary = {
        "claims": len(statuses),
        "by_status": {s: statuses.count(s) for s in STATUS_RANK if s in statuses},
        "exception_codes": sorted({r["code"] for r in result["exceptions"]}),
        "totals": result["totals"],
        "thresholds": {"ocr_min_confidence": args.ocr_min_confidence, "date_window_days": args.date_window_days},
        "reimbursement_submitted": False,
        "note": "compliant = no exception found; nothing was approved, reimbursed or sent",
        "out_dir": str(out),
    }
    if args.xlsx:
        write_xlsx(out / "exceptions.xlsx", [t[:3] for t in tables], summary)
    summary["drafts"] = write_drafts(out, _drafts(result["claims"], result["exceptions"]), "Expense claims needing your follow-up")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
