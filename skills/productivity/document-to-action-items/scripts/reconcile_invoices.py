#!/usr/bin/env python3
"""Match extracted invoices to purchase orders and prior billing (read-only).

Input is one UTF-8 JSON file the agent builds from the extracted documents:

    {
      "purchase_orders": [{"po", "vendor", "currency", "owner"?, "source",
                           "lines": [{"line", "description"?, "qty", "unit_price"}]}],
      "prior_billing":   [{"po", "line", "qty", "invoice_id", "source"}],
      "invoices":        [{"invoice_id", "vendor", "po", "currency", "date", "source",
                           "total"?, "tax"?,
                           "lines": [{"po_line", "qty", "unit_price", "amount"?}]}]
    }

Money and quantities are strings (exact decimals). Every row keeps its
`source` citation (file#page, sheet!cell). An invoice is `matched` only when it
names a PO that exists, the vendor and currency agree, every line is within the
explicit tolerances and the PO line still has quantity left; anything else is
an `exception` with one row per finding. Nothing is approved for payment.

Writes invoices.csv, matches.csv, exceptions.csv, po_balance.csv, drafts/*.md
(unsent) and, with --xlsx, exceptions.xlsx; prints a JSON summary.
"""

from __future__ import annotations

import argparse
import json
import sys
from decimal import Decimal
from pathlib import Path

# Agents run these with ``python -I`` over untrusted documents; isolated mode
# drops the script directory from sys.path, so add it back for the sibling helper.
sys.path.insert(0, str(Path(__file__).resolve().parent))

from _worksheet import (
    fmt,
    fmt2,
    load_input,
    money,
    norm_id,
    norm_vendor,
    require_openpyxl,
    write_csv,
    write_drafts,
    write_xlsx,
)

INVOICE_COLS = ["invoice_id", "vendor", "po", "currency", "date", "total", "status", "codes", "source"]
MATCH_COLS = ["invoice_id", "po", "line", "qty", "unit_price", "po_unit_price", "amount", "source", "po_source"]
EXCEPTION_COLS = ["invoice_id", "vendor", "po", "line", "code", "detail", "source", "po_source"]
BALANCE_COLS = [
    "po", "line", "description", "currency", "unit_price", "ordered_qty",
    "prior_billed_qty", "billed_qty", "remaining_qty", "source",
]


class Ledger:
    """PO lines, what has been billed against them and which invoice numbers exist."""

    def __init__(self, data: dict):
        self.pos = {norm_id(po["po"]): po for po in data.get("purchase_orders", [])}
        self.lines: dict[tuple[str, str], dict] = {}
        for key, po in self.pos.items():
            for line in po.get("lines", []):
                self.lines[(key, str(line["line"]))] = {
                    "po": po, "line": line, "price": money(line["unit_price"], "unit_price"),
                    "ordered": money(line["qty"], "qty"), "prior": Decimal(0), "billed": Decimal(0),
                }
        self.seen: dict[tuple[str, str], str] = {}
        for row in data.get("prior_billing", []):
            key = norm_id(row["po"])
            entry = self.lines.get((key, str(row["line"])))
            if entry is not None:
                entry["prior"] += money(row["qty"], "prior qty")
            vendor = norm_vendor(self.pos[key]["vendor"]) if key in self.pos else ""
            self.seen[(vendor, norm_id(row.get("invoice_id")))] = row.get("source", "prior billing")

    def remaining(self, entry: dict) -> Decimal:
        return entry["ordered"] - entry["prior"] - entry["billed"]

    def open_pos_for(self, vendor: str) -> list[str]:
        return sorted(po["po"] for po in self.pos.values() if norm_vendor(po["vendor"]) == vendor)


def _header_findings(inv: dict, ledger: Ledger, vendor: str) -> list[tuple[str, str, str]]:
    """Invoice-level checks; any finding here stops line matching."""
    dup = ledger.seen.get((vendor, norm_id(inv["invoice_id"])))
    if dup is not None:
        return [("", "DUPLICATE_INVOICE", f"same vendor + invoice number already seen at {dup}")]
    po = ledger.pos.get(norm_id(inv.get("po")))
    if po is None:
        hint = ", ".join(ledger.open_pos_for(vendor)) or "none"
        named = f"PO {inv['po']} not found" if inv.get("po") else "invoice names no PO"
        return [("", "MISSING_PO", f"{named}; vendor-name candidates (NOT matched): {hint}")]
    findings = []
    if norm_vendor(po["vendor"]) != vendor:
        findings.append(("", "VENDOR_MISMATCH", f"invoice vendor {inv.get('vendor')!r} vs PO vendor {po['vendor']!r}"))
    if str(inv.get("currency", "")).upper() != str(po.get("currency", "")).upper():
        findings.append(("", "CURRENCY_MISMATCH", f"invoice {inv.get('currency')} vs PO {po.get('currency')}; not converted"))
    return findings


def _line_findings(inv: dict, ledger: Ledger, tol: dict) -> tuple[list, list]:
    """Per-line price/quantity/amount checks against the PO's remaining balance."""
    key = norm_id(inv["po"])
    findings, matches = [], []
    pending: dict[tuple[str, str], Decimal] = {}
    for line in inv.get("lines", []):
        ref = str(line.get("po_line", ""))
        entry = ledger.lines.get((key, ref))
        if entry is None:
            findings.append((ref, "UNKNOWN_PO_LINE", f"PO {inv['po']} has no line {ref!r}"))
            continue
        qty, price = money(line["qty"], "qty"), money(line["unit_price"], "unit_price")
        allowed = entry["price"] * tol["price_pct"] / 100
        if abs(price - entry["price"]) > allowed:
            findings.append((ref, "PRICE_VARIANCE", f"{fmt2(price)} vs PO {fmt2(entry['price'])} (tolerance {tol['price_pct']}%)"))
        left = ledger.remaining(entry) - pending.get((key, ref), Decimal(0))
        if qty > left:
            findings.append((ref, "OVER_BILLED", f"qty {fmt(qty)} exceeds remaining {fmt(left)} on PO line"))
        amount = money(line["amount"], "amount") if line.get("amount") not in (None, "") else qty * price
        if abs(amount - qty * price) > tol["amount"]:
            findings.append((ref, "LINE_TOTAL_MISMATCH", f"amount {fmt2(amount)} vs qty x price {fmt2(qty * price)}"))
        pending[(key, ref)] = pending.get((key, ref), Decimal(0)) + qty
        matches.append({"line": ref, "qty": qty, "price": price, "amount": amount, "entry": entry})
    if inv.get("total") not in (None, ""):
        expected = sum((m["amount"] for m in matches), Decimal(0)) + money(inv.get("tax") or "0", "tax")
        if abs(money(inv["total"], "total") - expected) > tol["amount"]:
            findings.append(("", "TOTAL_MISMATCH", f"total {inv['total']} vs lines + tax {fmt2(expected)}"))
    return findings, matches


def reconcile(data: dict, tol: dict) -> dict:
    ledger = Ledger(data)
    invoices, matches, exceptions = [], [], []
    for inv in data.get("invoices", []):
        vendor = norm_vendor(inv.get("vendor"))
        findings = _header_findings(inv, ledger, vendor)
        lines = []
        if not findings:
            findings, lines = _line_findings(inv, ledger, tol)
        if not any(code == "DUPLICATE_INVOICE" for _, code, _ in findings):
            ledger.seen[(vendor, norm_id(inv["invoice_id"]))] = inv.get("source", "")
        po = ledger.pos.get(norm_id(inv.get("po")), {})
        for line_ref, code, detail in findings:
            exceptions.append({
                "invoice_id": inv["invoice_id"], "vendor": inv.get("vendor", ""), "po": inv.get("po", ""),
                "line": line_ref, "code": code, "detail": detail, "source": inv.get("source", ""),
                "po_source": po.get("source", ""), "_owner": po.get("owner") or inv.get("vendor") or "unknown",
            })
        if not findings:
            for m in lines:
                m["entry"]["billed"] += m["qty"]
                matches.append({
                    "invoice_id": inv["invoice_id"], "po": inv["po"], "line": m["line"], "qty": fmt(m["qty"]),
                    "unit_price": fmt2(m["price"]), "po_unit_price": fmt2(m["entry"]["price"]),
                    "amount": fmt2(m["amount"]), "source": inv.get("source", ""), "po_source": po.get("source", ""),
                })
        invoices.append({
            **{k: inv.get(k, "") for k in ("invoice_id", "vendor", "po", "currency", "date", "total", "source")},
            "status": "exception" if findings else "matched",
            "codes": ";".join(sorted({code for _, code, _ in findings})),
        })
    balance = [
        {
            "po": e["po"]["po"], "line": ref, "description": e["line"].get("description", ""),
            "currency": e["po"].get("currency", ""), "unit_price": fmt2(e["price"]),
            "ordered_qty": fmt(e["ordered"]), "prior_billed_qty": fmt(e["prior"]),
            "billed_qty": fmt(e["prior"] + e["billed"]), "remaining_qty": fmt(ledger.remaining(e)),
            "source": e["po"].get("source", ""),
        }
        for (_, ref), e in ledger.lines.items()
    ]
    return {"invoices": invoices, "matches": matches, "exceptions": exceptions, "balance": balance}


def _drafts(exceptions: list[dict]) -> dict[str, list[str]]:
    groups: dict[str, list[str]] = {}
    for row in exceptions:
        groups.setdefault(row["_owner"], []).append(
            f"- Invoice {row['invoice_id']} (PO {row['po'] or 'none'}"
            f"{', line ' + row['line'] if row['line'] else ''}): {row['code']} - {row['detail']}."
            f" Source: {row['source']}{'; PO: ' + row['po_source'] if row['po_source'] else ''}"
        )
    return groups


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("input", help="UTF-8 JSON with purchase_orders, invoices, prior_billing")
    ap.add_argument("--out-dir", required=True, help="directory for the worksheet and drafts")
    ap.add_argument("--price-tolerance-pct", default="0", help="allowed unit-price variance, percent of PO price (default 0)")
    ap.add_argument("--amount-tolerance", default="0.00", help="allowed absolute line/total rounding difference (default 0.00)")
    ap.add_argument("--xlsx", action="store_true", help="also write exceptions.xlsx (needs openpyxl)")
    args = ap.parse_args(argv)
    if args.xlsx:
        require_openpyxl()

    tol = {"price_pct": money(args.price_tolerance_pct, "--price-tolerance-pct"),
           "amount": money(args.amount_tolerance, "--amount-tolerance")}
    result = reconcile(load_input(args.input), tol)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    tables = [
        ("Exceptions", EXCEPTION_COLS, result["exceptions"], "exceptions.csv"),
        ("Invoices", INVOICE_COLS, result["invoices"], "invoices.csv"),
        ("Matches", MATCH_COLS, result["matches"], "matches.csv"),
        ("PO balance", BALANCE_COLS, result["balance"], "po_balance.csv"),
    ]
    for _, cols, rows, name in tables:
        write_csv(out / name, cols, rows)
    summary = {
        "invoices": len(result["invoices"]),
        "matched": sum(r["status"] == "matched" for r in result["invoices"]),
        "exceptions": len(result["exceptions"]),
        "exception_codes": sorted({r["code"] for r in result["exceptions"]}),
        "tolerances": {"price_tolerance_pct": args.price_tolerance_pct, "amount_tolerance": args.amount_tolerance},
        "payment_approved": False,
        "note": "matched = ready for human review; no payment was approved and no draft was sent",
        "out_dir": str(out),
    }
    if args.xlsx:
        write_xlsx(out / "exceptions.xlsx", [t[:3] for t in tables], summary)
    summary["drafts"] = write_drafts(out, _drafts(result["exceptions"]), "Invoice exceptions to resolve before review")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
