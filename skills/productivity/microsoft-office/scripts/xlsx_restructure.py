#!/usr/bin/env python3
"""Reference-aware row/column insert and delete for .xlsx workbooks.

Unlike plain openpyxl insert_rows/delete_cols (and xlsx_edit.py's thin
wrappers), this script also rewrites everything that points at the moved
cells:

  * formula references in ALL sheets, including absolute refs ($B$2),
    ranges (B2:B9), and cross-sheet refs ('My Sheet'!A1 / Data!$B$8).
    References into a deleted region become #REF!.
  * merged-cell ranges (shifted; expanded when they span the insertion
    point; removed when fully deleted)
  * autofilter range, freeze panes, data-validation ranges,
    conditional-formatting applied ranges (sqref)
  * native table (ListObject) refs on the edited sheet
  * workbook-scope defined names that point at the edited sheet
  * row heights / column widths

It prints a JSON report of every rewrite it made and lists what it
could NOT shift (chart anchors, images, conditional-format RULE
formulas). Full rules and limits: references/restructuring.md.

One structural operation per invocation:

Usage:
  xlsx_restructure.py book.xlsx --sheet Data --insert-rows 3:2
  xlsx_restructure.py book.xlsx --sheet Data --delete-rows 5
  xlsx_restructure.py book.xlsx --sheet Data --insert-cols B:1 --out new.xlsx
  xlsx_restructure.py book.xlsx --sheet Data --delete-cols 4:2
"""
from __future__ import annotations

import argparse
import json
import re
import sys

from openpyxl import load_workbook
from openpyxl.formatting.formatting import ConditionalFormattingList
from openpyxl.utils import (column_index_from_string, get_column_letter,
                            range_boundaries)

# Excel worksheet limits. Read tokens once so qualifiers and literals cannot
# be split into apparent cell or whole-row/column references.
LAST = {"rows": 1048576, "cols": 16384}
CELL = r"\$?[A-Za-z]{1,3}\$?[0-9]{1,7}"
NAME = r"[^\W\d][\w.]*"
TOKEN_RE = re.compile(rf"""
    "(?:[^"]|"")*"
  | (?: '(?:[^']|'')*[\[\]:](?:[^']|'')*'
      | \[[^\[\]]*\](?:{NAME}(?::{NAME})?)?
      | (?<![\w$.!])(?!{CELL}:){NAME}:{NAME}
    )![$\w.:]*
  | \[[^\[\]]*\]
  | (?<![\w$.!])
    (?P<sheet>(?:'(?:[^']|'')+'|{NAME})!)?
    (?: (?P<start>{CELL})(?::(?P<end>{CELL}))?
      | (?P<col1>\$?[A-Za-z]{{1,3}}):(?P<col2>\$?[A-Za-z]{{1,3}})
      | (?P<row1>\$?[0-9]{{1,7}}):(?P<row2>\$?[0-9]{{1,7}})
    )(?![\w(!])
  | '(?:[^']|'')+'
""", re.VERBOSE)
COORD_RE = re.compile(r"^(\$?)([A-Za-z]{1,3})(\$?)([0-9]+)$")


def shift_point(v, idx, n, delete, last):
    """New 1-based index for a single row/col, or None if deleted."""
    if delete:
        if v < idx:
            return v
        if v >= idx + n:
            return v - n
        return None
    new = v + n if v >= idx else v
    return new if new <= last else None


def shift_span(a, b, idx, n, delete, last):
    """New (start, end) for an inclusive span, or None if fully deleted."""
    if (a, b) == (1, last):
        return a, b
    if delete:
        na = a if a < idx else (a - n if a >= idx + n else idx)
        nb = b if b < idx else (b - n if b >= idx + n else idx - 1)
        return None if na > nb else (na, nb)
    a, b = a + n if a >= idx else a, b + n if b >= idx else b
    return None if a > last else (a, min(b, last))


def shift_range(rng, axis, idx, n, delete):
    """Shift an A1 range string (no sheet prefix). None = fully deleted."""
    min_col, min_row, max_col, max_row = range_boundaries(rng)
    if axis == "rows":
        span = shift_span(min_row, max_row, idx, n, delete, LAST[axis])
        if span is None:
            return None
        min_row, max_row = span
    else:
        span = shift_span(min_col, max_col, idx, n, delete, LAST[axis])
        if span is None:
            return None
        min_col, max_col = span
    start = f"{get_column_letter(min_col)}{min_row}"
    end = f"{get_column_letter(max_col)}{max_row}"
    return start if start == end and ":" not in rng else f"{start}:{end}"


class RefRewriter:
    """Rewrite A1 references in formula-like text for one shift op."""

    def __init__(self, target_sheet, axis, idx, n, delete):
        self.target = target_sheet.lower()
        self.axis, self.idx, self.n, self.delete = axis, idx, n, delete

    def _shift_coord(self, coord):
        m = COORD_RE.match(coord)
        col_abs, col, row_abs, row = m.groups()
        ci, ri = column_index_from_string(col.upper()), int(row)
        if self.axis == "rows":
            ri = shift_point(ri, self.idx, self.n, self.delete, LAST[self.axis])
            if ri is None:
                return None
        else:
            ci = shift_point(ci, self.idx, self.n, self.delete, LAST[self.axis])
            if ci is None:
                return None
        return f"{col_abs}{get_column_letter(ci)}{row_abs}{ri}"

    def _shift_pair(self, start, end):
        """Shift a range preserving $ flags; None = collapsed to #REF!."""
        new_start = self._shift_coord(start)
        new_end = self._shift_coord(end)
        if new_start is None or new_end is None:
            # spans may survive partial deletion: clamp via span math
            s, e = COORD_RE.match(start), COORD_RE.match(end)
            if self.axis == "rows":
                span = shift_span(int(s.group(4)), int(e.group(4)),
                                  self.idx, self.n, self.delete, LAST[self.axis])
                if span is None:
                    return None
                new_start = f"{s.group(1)}{s.group(2)}{s.group(3)}{span[0]}"
                new_end = f"{e.group(1)}{e.group(2)}{e.group(3)}{span[1]}"
            else:
                span = shift_span(column_index_from_string(s.group(2).upper()),
                                  column_index_from_string(e.group(2).upper()),
                                  self.idx, self.n, self.delete, LAST[self.axis])
                if span is None:
                    return None
                new_start = (f"{s.group(1)}{get_column_letter(span[0])}"
                             f"{s.group(3)}{s.group(4)}")
                new_end = (f"{e.group(1)}{get_column_letter(span[1])}"
                           f"{e.group(3)}{e.group(4)}")
        return new_start, new_end

    def _targets_sheet(self, prefix, home_sheet):
        if prefix:
            name = prefix[:-1]
            if name.startswith("'"):
                name = name[1:-1].replace("''", "'")
            if "[" in name or ":" in name:
                return False
            ref_sheet = name
        else:
            ref_sheet = home_sheet
        return ref_sheet.lower() == self.target

    def _sub(self, match, home_sheet):
        prefix = match.group("sheet") or ""
        if not self._targets_sheet(prefix, home_sheet):
            return match.group(0)
        start, end = match.group("start"), match.group("end")
        if end is None:
            new = self._shift_coord(start)
            return prefix + ("#REF!" if new is None else new)
        pair = self._shift_pair(start, end)
        return (prefix + "#REF!" if pair is None
                else f"{prefix}{pair[0]}:{pair[1]}")

    def _sub_whole(self, match, home_sheet, axis):
        prefix = match.group("sheet") or ""
        if axis != self.axis or not self._targets_sheet(prefix, home_sheet):
            return match.group(0)
        start, end = match.group(axis[:-1] + "1"), match.group(axis[:-1] + "2")
        start_abs, end_abs = start.startswith("$"), end.startswith("$")
        if axis == "cols":
            a = column_index_from_string(start.lstrip("$").upper())
            b = column_index_from_string(end.lstrip("$").upper())
        else:
            a, b = int(start.lstrip("$")), int(end.lstrip("$"))
        span = shift_span(a, b, self.idx, self.n, self.delete, LAST[axis])
        if span is None:
            return prefix + "#REF!"
        if axis == "cols":
            new_start, new_end = map(get_column_letter, span)
        else:
            new_start, new_end = map(str, span)
        return (f"{prefix}{'$' if start_abs else ''}{new_start}:"
                f"{'$' if end_abs else ''}{new_end}")

    def rewrite(self, text, home_sheet):
        """Rewrite references in formula-like text, preserving other tokens."""
        def one(match):
            for axis in ("cols", "rows"):
                if match[axis[:-1] + "1"]:
                    return self._sub_whole(match, home_sheet, axis)
            return self._sub(match, home_sheet) if match["start"] else match[0]
        return TOKEN_RE.sub(one, text)


def shift_dimensions(dims, idx, n, delete, is_row):
    """Rebuild a row/column dimensions map with shifted keys."""
    saved = []
    last = LAST["rows" if is_row else "cols"]
    for key, dim in list(dims.items()):
        first = key if is_row else dim.min or column_index_from_string(key)
        end = first if is_row else dim.max or first
        span = shift_span(first, end, idx, n, delete, last)
        if span != (first, end):
            del dims[key]
            if span:
                saved.append((span, dim))
    for (first, end), dim in saved:
        key = first if is_row else get_column_letter(first)
        dim.index = key
        if not is_row:
            dim.min, dim.max = first, end
        dims[key] = dim
    return len(saved)


def _rewrite_formulas(wb, rewriter, report):
    for sheet in wb.worksheets:
        for cell in sheet._cells.values():
            if isinstance(cell.value, str) and cell.value.startswith("="):
                new = rewriter.rewrite(cell.value, sheet.title)
                if new != cell.value:
                    report["formulas"].append(
                        {"sheet": sheet.title, "cell": cell.coordinate,
                         "from": cell.value, "to": new})
                    cell.value = new


def _rewrite_defined_names(wb, rewriter, sheet, report):
    for name, dn in wb.defined_names.items():
        if dn.attr_text and "!" in dn.attr_text:
            new = rewriter.rewrite(dn.attr_text, sheet)
            if new != dn.attr_text:
                report["defined_names"][name] = {"from": dn.attr_text, "to": new}
                dn.attr_text = new


def _check_insert_grid(ws, axis, idx, n):
    """Reject before unmerging or saving if any physical cell would overflow."""
    coordinate = 0 if axis == "rows" else 1
    last = LAST[axis]
    if any(pos[coordinate] >= idx and pos[coordinate] + n > last
           for pos in ws._cells):
        raise ValueError(f"Insertion would move cells beyond the Excel {axis} limit ({last})")


def _insert_sparse(ws, axis, idx, n):
    """Move existing cells only, avoiding expansion of sparse full-grid sheets."""
    coordinate = 0 if axis == "rows" else 1
    for row, col in sorted(ws._cells, key=lambda pos: pos[coordinate], reverse=True):
        if (row, col)[coordinate] >= idx:
            ws._move_cell(row, col, n if axis == "rows" else 0,
                          n if axis == "cols" else 0)


def _shift_freeze_panes(ws, axis, idx, n, delete, report):
    m = COORD_RE.match(ws.freeze_panes)
    ci = column_index_from_string(m.group(2).upper())
    ri = int(m.group(4))
    if axis == "rows":
        ri = shift_point(ri, idx, n, delete, LAST[axis]) or max(idx, 2)
    else:
        ci = shift_point(ci, idx, n, delete, LAST[axis]) or max(idx, 2)
    new = f"{get_column_letter(ci)}{ri}"
    if new != ws.freeze_panes:
        report["freeze_panes"] = {"from": ws.freeze_panes, "to": new}
        ws.freeze_panes = new


def _parse_operation(args):
    raw = (args.insert_rows or args.delete_rows
           or args.insert_cols or args.delete_cols)
    idx_s, _, n_s = raw.partition(":")
    n = int(n_s) if n_s else 1
    axis = "rows" if (args.insert_rows or args.delete_rows) else "cols"
    delete = bool(args.delete_rows or args.delete_cols)
    idx = (column_index_from_string(idx_s.upper())
           if axis == "cols" and idx_s.isalpha() else int(idx_s))
    if n < 1 or idx < 1 or idx + n - 1 > LAST[axis]:
        raise ValueError(f"Operation must fall within Excel {axis} limits")
    return axis, idx, n, delete


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="Insert/delete rows or columns AND rewrite formula "
                    "references, merges, filters, validations, tables, and "
                    "defined names to match.",
        epilog="Cannot shift: chart anchors, images, conditional-format "
               "rule formulas. See references/restructuring.md.")
    ap.add_argument("file", help="path to .xlsx file")
    ap.add_argument("--sheet", help="target sheet (default: active)")
    ap.add_argument("--out", help="output path (default: edit in place)")
    op = ap.add_mutually_exclusive_group(required=True)
    op.add_argument("--insert-rows", metavar="IDX[:N]")
    op.add_argument("--delete-rows", metavar="IDX[:N]")
    op.add_argument("--insert-cols", metavar="COL[:N]",
                    help="COL is a letter (B) or 1-based number")
    op.add_argument("--delete-cols", metavar="COL[:N]")
    args = ap.parse_args(argv)

    axis, idx, n, delete = _parse_operation(args)
    wb = load_workbook(args.file)
    ws = wb[args.sheet] if args.sheet else wb.active
    if not delete:
        _check_insert_grid(ws, axis, idx, n)
    rewriter = RefRewriter(ws.title, axis, idx, n, delete)
    report = {"ok": True, "sheet": ws.title, "axis": axis,
              "op": "delete" if delete else "insert", "index": idx, "count": n,
              "formulas": [], "merges": [], "tables": {}, "defined_names": {},
              "validations": [], "conditional_formats": [],
              "not_shifted": ["chart anchors", "images",
                              "conditional-format rule formulas"]}

    # 1. capture merge ranges (openpyxl does not move them), then unmerge
    old_merges = [str(r) for r in list(ws.merged_cells.ranges)]
    for rng in old_merges:
        ws.unmerge_cells(rng)

    # 2. structural move of cell values/styles/comments
    if delete:
        getattr(ws, f"delete_{axis}")(idx, n)
    else:
        _insert_sparse(ws, axis, idx, n)

    # 3. formulas everywhere
    _rewrite_formulas(wb, rewriter, report)

    # 4. merges back, shifted
    for rng in old_merges:
        new = shift_range(rng, axis, idx, n, delete)
        if new is None:
            report["merges"].append({"from": rng, "to": None})
        else:
            ws.merge_cells(new)
            if new != rng:
                report["merges"].append({"from": rng, "to": new})

    # 5. autofilter + freeze panes
    if ws.auto_filter.ref:
        new = shift_range(ws.auto_filter.ref, axis, idx, n, delete)
        if new != ws.auto_filter.ref:
            report["autofilter"] = {"from": ws.auto_filter.ref, "to": new}
            ws.auto_filter.ref = new
    if ws.freeze_panes:
        _shift_freeze_panes(ws, axis, idx, n, delete, report)

    # 6. data validations + conditional formatting applied ranges
    for dv in list(ws.data_validations.dataValidation):
        old = str(dv.sqref)
        parts = [shift_range(p, axis, idx, n, delete) for p in old.split()]
        parts = [p for p in parts if p]
        new = " ".join(parts) if parts else None
        if new != old:
            if new is None:
                ws.data_validations.dataValidation.remove(dv)
            else:
                dv.sqref = new
            report["validations"].append({"from": old, "to": new})
    new_cf = ConditionalFormattingList()
    for cf in ws.conditional_formatting:
        old = str(cf.sqref)
        parts = [shift_range(p, axis, idx, n, delete) for p in old.split()]
        parts = [p for p in parts if p]
        if not parts:
            report["conditional_formats"].append({"from": old, "to": None})
            continue
        new = " ".join(parts)
        for rule in cf.rules:
            new_cf.add(new, rule)
        if new != old:
            report["conditional_formats"].append({"from": old, "to": new})
    ws.conditional_formatting = new_cf

    # 7. native tables on the edited sheet
    for table in list(ws.tables.values()):
        old = table.ref
        new = shift_range(old, axis, idx, n, delete)
        if new != old:
            report["tables"][table.displayName] = {"from": old, "to": new}
            if new is None:
                del ws.tables[table.displayName]
            else:
                table.ref = new

    # 8. workbook-scope defined names
    _rewrite_defined_names(wb, rewriter, ws.title, report)

    # 9. row heights / column widths
    if axis == "rows":
        shift_dimensions(ws.row_dimensions, idx, n, delete, is_row=True)
    else:
        shift_dimensions(ws.column_dimensions, idx, n, delete, is_row=False)

    out = args.out or args.file
    wb.save(out)
    report["output"] = out
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:
        print(json.dumps({"ok": False, "error": str(exc)}), file=sys.stderr)
        sys.exit(1)
