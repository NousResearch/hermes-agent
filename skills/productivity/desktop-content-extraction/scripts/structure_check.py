#!/usr/bin/env python
"""Structural similarity check between the captured source and the
deliverable.

Usage:
    python structure_check.py <final.md> --source <pages_dir>
                              [--max-table-cell-hit 0.6] [--max-heading-hit 0.5]
                              [--json]

`verbatim_check.py` looks at PROSE. This one looks at the other three
things a document is made of, and they are protected in different ways:

  * HEADINGS  - the book's own section titles are its most protected
                expression. Copying "2.4 지금 AI 에이전트가 실용화된 이유"
                verbatim is a giveaway of copying.
  * TABLES    - the cell VALUES are facts (safe to keep), but the
                selection, order and labelling of rows and columns is the
                author's own arrangement. A table reproduced cell for cell
                reproduces that arrangement.
  * CODE      - functional content, usually fine, but a long copied
                listing can still be the author's original code.

It reports:
  HEADING_HITS   - headings whose text matches a source heading
  TABLE_HITS     - tables whose cell set overlaps a source table
  CODE_HITS      - code blocks matching a source block
  LIST_HITS      - bullet lines matching a source bullet

Exit code 0 = clean, 1 = findings above threshold.
"""
import argparse
import json
import os
import re
import sys

FENCE = re.compile(r"^```")
TABLE_ROW = re.compile(r"^\s*\|.*\|\s*$")
TABLE_SEP = re.compile(r"^\s*\|[\s:|-]+\|\s*$")
HEADING = re.compile(r"^(#{1,6})\s+(.*)$")
BULLET = re.compile(r"^\s*[-*]\s+(.*)$")
PAGE_FILE = re.compile(r"^page_(\d+)\.md$", re.IGNORECASE)

KEEP = re.compile(r"[^0-9a-z가-힣]")


def norm(text):
    return KEEP.sub("", text.lower())


def parse(text):
    """Split a markdown file into headings / tables / code / bullets."""
    lines = text.splitlines()
    headings, tables, codes, bullets = [], [], [], []
    code = None
    table = None
    for raw in lines:
        line = raw.rstrip()
        if FENCE.match(line):
            if code is not None:
                codes.append("\n".join(code))
                code = None
            else:
                code = []
            continue
        if code is not None:
            code.append(line)
            continue
        if TABLE_ROW.match(line):
            if not TABLE_SEP.match(line):
                if table is None:
                    table = []
                table.append(line)
            continue
        if table is not None:
            tables.append(table)
            table = None
        m = HEADING.match(line)
        if m:
            headings.append((len(m.group(1)), m.group(2).strip()))
            continue
        m = BULLET.match(line)
        if m:
            bullets.append(m.group(1).strip())
    if code is not None:
        codes.append("\n".join(code))
    if table is not None:
        tables.append(table)
    return headings, tables, codes, bullets


# A cell shorter than this (normalized) is treated as a FACT - a term, a
# number, a unit - and is free to reuse. Longer cells carry the author's
# own descriptive wording and must be rewritten.
FACT_CELL_MAX = 4


def table_cells(rows, expression_only=False):
    cells = set()
    for r in rows:
        for c in r.strip().strip("|").split("|"):
            c = norm(c)
            if not c:
                continue
            if expression_only and len(c) <= FACT_CELL_MAX:
                continue
            cells.add(c)
    return cells


def table_row_labels(rows):
    """First column of each BODY row (header excluded) - the row sequence.

    The header is excluded because a rewritten table may rename its
    header; the data-row order is the author's arrangement and must be
    compared on its own.
    """
    labels = []
    for r in rows:
        cells = [c.strip() for c in r.strip().strip("|").split("|")]
        if cells:
            labels.append(norm(cells[0]))
    return labels[1:] if len(labels) > 1 else labels


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("final")
    ap.add_argument("--source", required=True)
    ap.add_argument("--max-table-cell-hit", type=float, default=0.6)
    ap.add_argument("--max-heading-hit", type=float, default=0.5)
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    if not os.path.isdir(args.source):
        sys.exit(f"source dir not found: {args.source}")

    # --- source side ---
    src_headings, src_tables, src_codes, src_bullets = [], [], [], []
    for name in sorted(os.listdir(args.source)):
        if not PAGE_FILE.match(name):
            continue
        text = open(os.path.join(args.source, name), encoding="utf-8").read()
        h, t, c, b = parse(text)
        src_headings += h
        src_tables += t
        src_codes += c
        src_bullets += b

    src_head_norms = {}
    for _lvl, txt in src_headings:
        n = norm(txt)
        if len(n) >= 4:
            src_head_norms.setdefault(n, txt)
    src_code_norms = {norm(c) for c in src_codes if len(norm(c)) >= 20}
    src_bullet_norms = {norm(b) for b in src_bullets if len(norm(b)) >= 12}
    src_table_cells = [table_cells(t, expression_only=True) for t in src_tables]
    src_table_labels = [table_row_labels(t) for t in src_tables]

    # --- deliverable side ---
    text = open(args.final, encoding="utf-8").read()
    d_headings, d_tables, d_codes, d_bullets = parse(text)

    findings = []

    # headings
    head_hits = 0
    for lvl, txt in d_headings:
        n = norm(txt)
        if len(n) < 4:
            continue
        if n in src_head_norms:
            head_hits += 1
            findings.append({
                "kind": "HEADING_HIT",
                "text": txt,
                "source": src_head_norms[n],
            })
    head_ratio = head_hits / max(1, len([h for h in d_headings if len(norm(h[1])) >= 4]))

    # tables
    table_hits = 0
    table_hit_tables = 0
    order_hits = 0
    for rows in d_tables:
        cells = table_cells(rows, expression_only=True)
        if not cells:
            continue
        best = 0.0
        best_src = None
        for sc in src_table_cells:
            if not sc:
                continue
            inter = len(cells & sc)
            ratio = inter / len(cells)
            if ratio > best:
                best, best_src = ratio, sc
        if best >= args.max_table_cell_hit:
            table_hit_tables += 1
            findings.append({
                "kind": "TABLE_HIT",
                "cells": len(cells),
                "overlap": round(best, 2),
                "missing": sorted(cells - (best_src or set()))[:8],
            })
        # the ARRANGEMENT - row order - is the author's own. Same rows in
        # the same order is the strongest signal of a copied table.
        labels = table_row_labels(rows)
        if len(labels) >= 3:
            for sl in src_table_labels:
                if len(sl) != len(labels):
                    continue
                if labels == sl:
                    order_hits += 1
                    findings.append({
                        "kind": "TABLE_ORDER_HIT",
                        "rows": labels,
                    })
                    break
    table_hits = table_hit_tables
    table_ratio = table_hit_tables / max(1, len(d_tables))

    # code
    code_hits = 0
    for c in d_codes:
        n = norm(c)
        if len(n) >= 20 and n in src_code_norms:
            code_hits += 1
            findings.append({"kind": "CODE_HIT", "chars": len(n)})

    # bullets
    bullet_hits = 0
    for b in d_bullets:
        n = norm(b)
        if len(n) >= 12 and n in src_bullet_norms:
            bullet_hits += 1
            findings.append({"kind": "LIST_HIT", "text": b[:80]})

    result = {
        "headings": {"total": len(d_headings), "hits": head_hits, "ratio": round(head_ratio, 2)},
        "tables": {"total": len(d_tables), "hits": table_hits, "ratio": round(table_ratio, 2)},
        "code": {"total": len(d_codes), "hits": code_hits},
        "lists": {"total": len(d_bullets), "hits": bullet_hits},
        "table_order": {"hits": order_hits},
        "findings": findings,
    }
    result["verdict"] = "FAIL" if (head_ratio > args.max_heading_hit or
                                   table_ratio > args.max_table_cell_hit) else "PASS"

    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        print(f"VERDICT={result['verdict']}")
        print(f"HEADINGS hits={head_hits}/{len(d_headings)} ratio={head_ratio:.2f} "
              f"(limit {args.max_heading_hit})")
        print(f"TABLES   hits={table_hits}/{len(d_tables)} ratio={table_ratio:.2f} "
              f"(limit {args.max_table_cell_hit})")
        print(f"CODE     hits={code_hits}/{len(d_codes)}")
        print(f"LISTS    hits={bullet_hits}/{len(d_bullets)}")
        print(f"ORDER    hits={order_hits} (advisory - natural concept order is "
              f"not by itself copying)")
        for f in findings:
            if f["kind"] == "HEADING_HIT":
                print(f"  [HEADING] {f['text']!r}")
            elif f["kind"] == "TABLE_HIT":
                print(f"  [TABLE] {f['overlap']} overlap, uncopied cells: {f['missing']}")
            elif f["kind"] == "CODE_HIT":
                print(f"  [CODE] {f['chars']} chars identical")
            elif f["kind"] == "LIST_HIT":
                print(f"  [LIST] {f['text']!r}")

    sys.exit(1 if result["verdict"] == "FAIL" else 0)


if __name__ == "__main__":
    main()
