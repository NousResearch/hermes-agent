#!/usr/bin/env python3
"""Workbook receipt: how far a workbook's numbers were actually checked.

Read-only. Reports, as JSON:
  formulas         count, how many carry a cached result, which lack one
  cached_by        the application that last saved the cached results
  recalculation    "done" (with the engine and version) or "skipped" (why);
                   a skipped recalculation never counts as passing
  stale_cells      formula cells whose cached result differs from a fresh
                   LibreOffice recalculation of a temporary copy
  external_links   linked workbooks, their target and the cells that use
                   them; links are never fetched or refreshed, so those
                   cells stay unverified
  controls         independent control totals: --control RANGE=CELL sums
                   RANGE in Python and compares it with CELL's value
  status           verified | unverified | stale | mismatch, plus reasons

Usage:
  xlsx_receipt.py orders.xlsx
  xlsx_receipt.py orders.xlsx --control "Orders!D2:D4=Orders!D5" --no-recalc
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import tempfile
import zipfile
from pathlib import Path

from openpyxl import load_workbook
from openpyxl.formula import Tokenizer
from openpyxl.formula.tokenizer import TokenizerError
from openpyxl.utils.cell import range_boundaries, get_column_letter

from xlsx_recalc import RecalcError, engine_version, recalc_copy, soffice_path

_EXTERNAL = re.compile(r"\[(\d+)\]")
_TOLERANCE = 1e-9


def _qualify(sheet, ref):
    if "!" in ref:
        sheet, ref = ref.rsplit("!", 1)
        sheet = sheet.strip("'")
    return sheet, ref.replace("$", "")


def _cells(sheet, ref):
    """Expand 'A1:B2' (or 'Sheet!A1') into qualified cell names."""
    sheet, ref = _qualify(sheet, ref)
    if _EXTERNAL.search(sheet):
        return []
    try:
        min_col, min_row, max_col, max_row = range_boundaries(ref)
    except ValueError:
        return []  # defined names, whole rows/columns: not tracked
    if None in (min_col, min_row, max_col, max_row):
        return []
    return [f"{sheet}!{get_column_letter(c)}{r}"
            for r in range(min_row, max_row + 1) for c in range(min_col, max_col + 1)]


def _precedents(sheet, formula):
    try:
        tokens = Tokenizer(formula).items
    except TokenizerError:
        return []
    refs = []
    for tok in tokens:
        if tok.type == "OPERAND" and tok.subtype == "RANGE":
            refs.extend(_cells(sheet, tok.value))
    return refs


def _external_targets(path):
    """Index -> target of each externalLink part, in workbook order."""
    wb = load_workbook(path, read_only=False, keep_links=True)
    return {str(i): getattr(link.file_link, "Target", None)
            for i, link in enumerate(wb._external_links, start=1)}


def _cached_by(path):
    try:
        with zipfile.ZipFile(path) as z:
            app = z.read("docProps/app.xml").decode("utf-8", "replace")
    except KeyError:
        return None
    match = re.search(r"<Application>([^<]*)</Application>", app)
    return match.group(1) if match else None


def _values(path):
    wb = load_workbook(path, data_only=True)
    return {f"{ws.title}!{c.coordinate}": c.value
            for ws in wb.worksheets for row in ws.iter_rows() for c in row}


def _inventory(path):
    wb = load_workbook(path, data_only=False)
    formulas, external = {}, {}
    for ws in wb.worksheets:
        for row in ws.iter_rows():
            for cell in row:
                if isinstance(cell.value, str) and cell.value.startswith("="):
                    name = f"{ws.title}!{cell.coordinate}"
                    formulas[name] = (ws.title, cell.value)
                    for idx in _EXTERNAL.findall(cell.value):
                        external.setdefault(idx, []).append(name)
    return formulas, external


def _external_dependents(formulas, external):
    tainted = {c for cells in external.values() for c in cells}
    changed = True
    while changed:
        changed = False
        for name, (sheet, formula) in formulas.items():
            if name not in tainted and any(p in tainted for p in _precedents(sheet, formula)):
                tainted.add(name)
                changed = True
    return tainted


def _same(a, b):
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return abs(a - b) <= _TOLERANCE * max(1.0, abs(a), abs(b))
    return a == b


def _control(spec, values, tainted):
    rng, _, total_ref = spec.partition("=")
    cells = _cells("", rng.strip())
    total_cells = _cells("", total_ref.strip())
    if not cells or len(total_cells) != 1:
        return {"control": spec, "status": "invalid",
                "reason": "use SHEET!A1:A9=SHEET!A10"}
    total_cell = total_cells[0]
    numbers = [values.get(c) for c in cells]
    result = {"control": spec, "range": rng.strip(), "total_cell": total_cell,
              "total": values.get(total_cell)}
    blocked = sorted((set(cells) | {total_cell}) & tainted)
    if blocked:
        return {**result, "status": "unverified",
                "reason": "depends on an external link", "cells": blocked}
    if not all(isinstance(n, (int, float)) and not isinstance(n, bool)
               for n in numbers if n is not None):
        return {**result, "status": "unverified", "reason": "range holds non-numbers"}
    independent = sum(n for n in numbers if n is not None)
    result["independent_sum"] = independent
    if not isinstance(result["total"], (int, float)):
        return {**result, "status": "unverified", "reason": "total cell has no value"}
    return {**result, "status": "match" if _same(independent, result["total"]) else "mismatch"}


def _status(report):
    reasons = []
    if any(c["status"] == "mismatch" for c in report["controls"]):
        reasons.append("a control total does not match its independent sum")
    if report["stale_cells"]:
        reasons.append(f"{len(report['stale_cells'])} cached result(s) differ from recalculation")
    if report["recalculation"]["status"] != "done":
        reasons.append("not recalculated: cached results are unchecked")
    if report["external_links"]:
        reasons.append("external links were not fetched; dependent cells are unverified")
    if report["formulas"]["missing_cache"] and report["recalculation"]["status"] != "done":
        reasons.append("some formulas have no cached result")
    if any(c["status"] in ("unverified", "invalid") for c in report["controls"]):
        reasons.append("a control total could not be verified")
    if reasons and reasons[0].startswith("a control total does not"):
        status = "mismatch"
    elif report["stale_cells"]:
        status = "stale"
    else:
        status = "unverified" if reasons else "verified"
    return status, reasons


def receipt(path, controls, recalc=True, timeout=180):
    formulas, external = _inventory(path)
    cached = _values(path)
    tainted = _external_dependents(formulas, external)
    targets = _external_targets(path) if external else {}
    report = {
        "file": str(path),
        "formulas": {"count": len(formulas),
                     "with_cached_value": sum(cached.get(c) is not None for c in formulas),
                     "missing_cache": sorted(c for c in formulas if cached.get(c) is None)},
        "cached_by": _cached_by(path),
        "external_links": [{"index": int(i), "target": targets.get(i), "fetched": False,
                            "cells": sorted(cells)} for i, cells in sorted(external.items())],
        "stale_cells": [],
    }
    values = cached
    if not recalc:
        report["recalculation"] = {"status": "skipped", "reason": "--no-recalc"}
    elif not soffice_path():
        report["recalculation"] = {"status": "skipped",
                                   "reason": "LibreOffice (soffice) not found on PATH"}
    else:
        with tempfile.TemporaryDirectory() as tmp:
            try:
                fresh = _values(recalc_copy(path, tmp, timeout))
            except RecalcError as exc:
                fresh = None
                report["recalculation"] = {"status": "failed", "reason": str(exc)}
        if fresh is not None:
            report["recalculation"] = {"status": "done", "engine": engine_version(),
                                       "links_refreshed": False}
            values = fresh
            report["stale_cells"] = [
                {"cell": c, "cached": cached.get(c), "recalculated": fresh.get(c),
                 "depends_on_external": c in tainted}
                for c in formulas
                if cached.get(c) is not None and not _same(cached.get(c), fresh.get(c))]
    report["controls"] = [_control(spec, values, tainted) for spec in controls]
    report["status"], report["reasons"] = _status(report)
    return report


def main(argv=None):
    ap = argparse.ArgumentParser(description="Read-only workbook check receipt.")
    ap.add_argument("file", help="path to .xlsx file")
    ap.add_argument("--control", action="append", default=[], metavar="RANGE=CELL",
                    help="independent control total, e.g. Orders!D2:D9=Orders!D10")
    ap.add_argument("--no-recalc", action="store_true",
                    help="report cached results only (status stays unverified)")
    ap.add_argument("--timeout", type=int, default=180, help="seconds for soffice")
    args = ap.parse_args(argv)
    path = Path(args.file).resolve()
    if not path.exists():
        print(json.dumps({"ok": False, "error": f"no such file: {path}"}), file=sys.stderr)
        return 1
    report = receipt(path, args.control, recalc=not args.no_recalc, timeout=args.timeout)
    print(json.dumps(report, indent=2, ensure_ascii=False, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
