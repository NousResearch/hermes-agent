#!/usr/bin/env python3
"""Check that an edit kept what had to stay unchanged in a Word, PowerPoint or Excel file.

Compares semantic inventories, never bytes, so a repacked or re-zipped file
with the same content passes, while a formula pasted over with its own
current value is still a deviation.

Inventories by format (pick a subset with --protect):
  xlsx  sheet_order, formulas, labels (text cells), tables (name -> range),
        defined_names
  pptx  slide_order, layouts (slide -> layout and master), titles,
        tables (rows x columns)
  docx  headings (level + text, in order), tables (rows x columns),
        sections

Usage:
  office_invariants.py capture original.xlsx --out baseline.json
  office_invariants.py check baseline.json edited.xlsx
  office_invariants.py check original.xlsx edited.xlsx --protect formulas
  office_invariants.py check original.xlsx edited.xlsx --allow Budget!A3

`check` prints {"status": "pass" | "deviations" | "unreadable",
"deviations": [...], "parse_errors": [...]} and exits 0, 1 or 2.
Deviations (content the edit changed) and parse errors (a file that could
not be read at all) are reported separately.
"""
from __future__ import annotations

import argparse
import io
import json
import sys
from pathlib import Path


def _xlsx(path):
    from openpyxl import load_workbook
    wb = load_workbook(path, data_only=False)
    formulas, labels, tables = {}, {}, {}
    for ws in wb.worksheets:
        for row in ws.iter_rows():
            for c in row:
                where = f"{ws.title}!{c.coordinate}"
                if isinstance(c.value, str) and c.value.startswith("="):
                    formulas[where] = c.value
                elif isinstance(c.value, str) and c.value.strip():
                    labels[where] = c.value
        for name, table in ws.tables.items():
            tables[name] = f"{ws.title}!{table.ref}"
    return {"sheet_order": wb.sheetnames, "formulas": formulas, "labels": labels,
            "tables": tables,
            "defined_names": {n: d.attr_text for n, d in wb.defined_names.items()}}


def _pptx(path):
    from pptx import Presentation
    prs = Presentation(path)
    masters = list(prs.slide_masters)
    order, layouts, titles, tables = [], {}, {}, {}
    for number, slide in enumerate(prs.slides, start=1):
        key = f"slide {slide.slide_id}"
        order.append(key)
        master = masters.index(slide.slide_layout.slide_master) + 1
        layouts[key] = f"{slide.slide_layout.name} (master {master})"
        title = slide.shapes.title
        titles[key] = title.text_frame.text if title is not None else None
        shapes = [f"{len(s.table.rows)}x{len(s.table.columns)}"
                  for s in slide.shapes if s.has_table]
        if shapes:
            tables[key] = shapes
    return {"slide_order": order, "layouts": layouts, "titles": titles, "tables": tables}


def _docx(path):
    from docx import Document
    doc = Document(path)
    headings = []
    for p in doc.paragraphs:
        style = p.style.name if p.style is not None else ""
        if style == "Title" or style.startswith("Heading"):
            headings.append(f"{style}: {p.text}")
    tables = [f"{len(t.rows)}x{len(t.columns)}" for t in doc.tables]
    return {"headings": headings, "tables": tables, "sections": len(doc.sections)}


READERS = {".xlsx": ("xlsx", _xlsx), ".xlsm": ("xlsx", _xlsx),
           ".pptx": ("pptx", _pptx), ".docx": ("docx", _docx)}


def inventory(path):
    fmt, reader = READERS[Path(path).suffix.lower()]
    return {"format": fmt, "file": str(path), "inventory": reader(path)}


def _diff_mapping(kind, before, after, allow):
    out = []
    for where in sorted(set(before) | set(after)):
        if where in allow:
            continue
        b, a = before.get(where), after.get(where)
        if b != a:
            out.append({"kind": kind, "where": where, "before": b, "after": a})
    return out


def _after_value(path, where):
    """What now sits where a protected formula was (a pasted value, or nothing)."""
    from openpyxl import load_workbook
    sheet, ref = where.rsplit("!", 1)
    wb = load_workbook(path, data_only=False)
    return wb[sheet][ref].value if sheet in wb.sheetnames else None


def compare(base, edited_path, edited, protect, allow):
    deviations = []
    for kind in protect:
        before, after = base["inventory"].get(kind), edited["inventory"].get(kind)
        if isinstance(before, dict):
            found = _diff_mapping(kind, before, after or {}, allow)
            if base["format"] == "xlsx" and kind == "formulas":
                for d in found:
                    if d["after"] is None:
                        d["after"] = _after_value(edited_path, d["where"])
                        d["detail"] = ("formula replaced by a constant"
                                       if d["after"] is not None else "formula removed")
            deviations.extend(found)
        elif before != after:
            deviations.append({"kind": kind, "where": kind, "before": before, "after": after})
    return deviations


def _load_baseline(arg):
    path = Path(arg)
    if path.suffix.lower() == ".json":
        return json.loads(path.read_text(encoding="utf-8"))
    return inventory(path)


def _read(role, arg, reader, errors):
    try:
        return reader(arg)
    except Exception as exc:  # health: allow BLE001 -- any reader failure is reported as a parse error, never a deviation
        errors.append({"file": arg, "role": role, "error": f"{type(exc).__name__}: {exc}"})
        return {}


def cmd_capture(args):
    errors = []
    data = _read("original", args.file, inventory, errors)
    if errors:
        print(json.dumps({"status": "unreadable", "parse_errors": errors}))
        return 2
    text = json.dumps(data, indent=2, ensure_ascii=False, default=str)
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
        counts = {k: len(v) if hasattr(v, "__len__") else v
                  for k, v in data["inventory"].items()}
        print(json.dumps({"ok": True, "format": data["format"], "out": args.out,
                          "counts": counts}))
    else:
        print(text)
    return 0


def cmd_check(args):
    errors = []
    base = _read("baseline", args.baseline, _load_baseline, errors)
    edited = _read("edited", args.edited, inventory, errors)
    if errors:
        print(json.dumps({"status": "unreadable", "deviations": [], "parse_errors": errors},
                         indent=2, ensure_ascii=False))
        return 2
    if base["format"] != edited["format"]:
        print(json.dumps({"status": "unreadable", "deviations": [], "parse_errors": [
            {"file": args.edited, "role": "edited",
             "error": f"format {edited['format']} differs from baseline {base['format']}"}]}))
        return 2
    kinds = list(base["inventory"])
    protect = [k.strip() for k in args.protect.split(",")] if args.protect else kinds
    unknown = [k for k in protect if k not in kinds]
    if unknown:
        print(json.dumps({"ok": False, "error": f"unknown kinds {unknown}; "
                          f"{base['format']} has {kinds}"}), file=sys.stderr)
        return 2
    deviations = compare(base, args.edited, edited, protect, set(args.allow))
    print(json.dumps({"status": "deviations" if deviations else "pass",
                      "format": base["format"], "checked": protect,
                      "allowed": sorted(args.allow), "deviations": deviations,
                      "parse_errors": []}, indent=2, ensure_ascii=False, default=str))
    return 1 if deviations else 0


def main(argv=None):
    if isinstance(sys.stdout, io.TextIOWrapper):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0],
                                 epilog=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    cap = sub.add_parser("capture", help="write the original's inventory")
    cap.add_argument("file")
    cap.add_argument("--out", help="baseline JSON path (default: stdout)")
    chk = sub.add_parser("check", help="compare an edited copy to a baseline")
    chk.add_argument("baseline", help="baseline JSON from capture, or the original file")
    chk.add_argument("edited")
    chk.add_argument("--protect", help="comma-separated kinds (default: all)")
    chk.add_argument("--allow", action="append", default=[], metavar="WHERE",
                     help="a location the user meant to change, e.g. Budget!A3")
    args = ap.parse_args(argv)
    return cmd_capture(args) if args.cmd == "capture" else cmd_check(args)


if __name__ == "__main__":
    sys.exit(main())
