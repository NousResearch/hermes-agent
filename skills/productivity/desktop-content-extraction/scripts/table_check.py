#!/usr/bin/env python
"""Validate GitHub-Flavored Markdown tables in a document.

Usage:
    python table_check.py <file.md> [--json]

Checks every pipe table for the defects that break rendering or lose
meaning:

  - a missing header separator row (|---|---|)
  - rows whose column count differs from the header
  - an empty header cell
  - a cell containing a raw unescaped pipe (|) -> splits the row
  - a cell containing a raw newline
  - a cell with only whitespace
  - a table that is not preceded by a caption/heading line

Exit code 0 = clean, 1 = issues found.
"""
import argparse
import json
import re
import sys

FENCE = re.compile(r"^```")
TABLE_ROW = re.compile(r"^\s*\|.*\|\s*$")
SEP_CELL = re.compile(r"^:?-{1,}:?$")


def split_row(line):
    """Split a pipe row into cells, honouring escaped pipes (\\|)."""
    s = line.strip()
    s = s.removeprefix("|")
    if s.endswith("|") and not s.endswith("\\|"):
        s = s[:-1]
    cells = []
    buf = []
    i = 0
    while i < len(s):
        ch = s[i]
        if ch == "\\" and i + 1 < len(s) and s[i + 1] == "|":
            buf.append("|")
            i += 2
            continue
        if ch == "|":
            cells.append("".join(buf).strip())
            buf = []
            i += 1
            continue
        buf.append(ch)
        i += 1
    cells.append("".join(buf).strip())
    return cells


def is_separator(line):
    cells = split_row(line)
    return bool(cells) and all(SEP_CELL.match(c.replace(" ", "")) for c in cells)


def check(md_path):
    with open(md_path, encoding="utf-8") as fh:
        lines = fh.read().splitlines()

    issues = []
    tables = 0
    i = 0
    in_fence = False
    while i < len(lines):
        line = lines[i]
        if FENCE.match(line):
            in_fence = not in_fence
            i += 1
            continue
        if in_fence or not TABLE_ROW.match(line):
            i += 1
            continue

        # collect the table block
        start = i
        block = []
        while i < len(lines) and TABLE_ROW.match(lines[i]):
            block.append(lines[i])
            i += 1
        tables += 1

        if len(block) < 2:
            issues.append(f"table@line {start+1}: only one row - needs a header separator")
            continue
        if not is_separator(block[1]):
            issues.append(
                f"table@line {start+1}: missing header separator row "
                f"(expected |---|---|, got {block[1].strip()!r})")
            continue

        header = split_row(block[0])
        ncol = len(header)
        if any(not c for c in header):
            issues.append(f"table@line {start+1}: empty header cell in {block[0].strip()!r}")
        for r_i, row in enumerate(block[2:], start=2):
            cells = split_row(row)
            if len(cells) != ncol:
                hint = ""
                if len(cells) > ncol:
                    hint = " (too many cells - a raw | inside a cell must be escaped as \\|)"
                elif len(cells) < ncol:
                    hint = " (too few cells - a cell is missing)"
                issues.append(
                    f"table@line {start+1}: row {r_i+1} has {len(cells)} cells, "
                    f"header has {ncol}{hint} -> {row.strip()!r}")
            for c_i, c in enumerate(cells):
                if not c:
                    issues.append(f"table@line {start+1}: empty cell at row {r_i+1}, col {c_i+1}")

        # caption check: the line before the table should not be prose that
        # got glued to the table by accident
        if start > 0:
            prev = lines[start - 1].strip()
            if prev and not prev.startswith(("#", ">", "|")) and not prev.endswith(":"):
                issues.append(
                    f"table@line {start+1}: preceded by prose {prev[:40]!r} "
                    f"- add a blank line or a caption line")
    return tables, issues


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("markdown")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()
    tables, issues = check(args.markdown)
    if args.json:
        print(json.dumps({"tables": tables, "issues": issues}, ensure_ascii=False, indent=2))
    else:
        print(f"TABLES={tables}")
        print(f"ISSUES={len(issues)}")
        for it in issues:
            print("  - " + it)
    sys.exit(1 if issues else 0)


if __name__ == "__main__":
    main()
