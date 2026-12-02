#!/usr/bin/env python
"""Classify the blocks of a captured page into Markdown-ready roles.

Usage:
    python ax_content_map.py <elements.json> [--page 42]

The AX tree of a book page gives each text block a bounding box. The box
height is a reliable proxy for the role:

    h >= 55   -> heading      (h ~64 for section headings, ~54 for sub)
    h ~ 44    -> caption      ("\u25bc \ud45c 2-5", "\u25bc \uadf8\ub9bc 3-1", figure captions)
    h <  55 and starts with "\u2022" -> bullet
    otherwise -> paragraph

Columns are separated by x; a book spread renders several pages at once,
some at negative x. Output is one entry per block, in reading order,
with the role, the page it belongs to, and the text.

Use it to answer: which blocks are table captions (so you know a table is
coming and where its source page is), which are figure captions, and
which are headings (so the integrated Markdown gets the right hierarchy).
"""
import argparse
import json
import os
import re
import sys

CAPTION_RE = re.compile(r"^\s*(\u25bc|\u25b2|\u25bc\ufe0e)?\s*(\ud45c|\uadf8\ub9bc|\ubb38\uc9c0|\ucd08\uc9c0)\s*([0-9]+(?:[-.][0-9]+)*)")
BULLET = "\u2022"


def load(path):
    with open(path, encoding="utf-8") as fh:
        data = json.load(fh)
    if isinstance(data, list):
        return data
    for key in ("elements", "nodes", "items"):
        if isinstance(data.get(key), list):
            return data[key]
    raise SystemExit("no element list found")


def role_of(text, h):
    """Role from caption markers first, then from box height + text length.

    Box height alone is unreliable: a long paragraph spanning three lines
    is taller than a single-line heading. Headings in this reader are
    short (a heading never wraps past ~60 chars) and sit in the 50-70px
    band, while body copy in the same band is a wrapped paragraph.
    """
    t = text.strip()
    if CAPTION_RE.match(t):
        return "caption"
    if t.startswith(BULLET):
        return "bullet"
    short = len(t) <= 60 and not t.endswith(("다.", ".", "요."))
    if 48 <= h <= 72 and short:
        return "heading"
    if h < 48 and short and t and not t.endswith(("다.", ".", "요.")):
        return "caption-continuation"
    return "paragraph"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("elements")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    els = load(args.elements)
    blocks = []
    for e in els:
        if e.get("role") != "Text":
            continue
        label = (e.get("label") or "").strip()
        if not label:
            continue
        b = e.get("bounds")
        if not b or b[3] == 0:
            continue
        # bounds are [x, y, width, height] in native desktop pixels
        h = b[3]
        blocks.append({
            "x": b[0], "y": b[1], "h": h,
            "role": role_of(label, h),
            "text": label,
        })

    if not blocks:
        print("NO_BLOCKS")
        return

    # group into columns (pages), ordered left to right
    xs = sorted({b["x"] for b in blocks})
    cols = []
    for x in xs:
        if cols and x - cols[-1][0] < 200:
            cols[-1].append(x)
        else:
            cols.append([x])
    pages = []
    for group in cols:
        items = sorted((b for b in blocks if b["x"] in group), key=lambda b: b["y"])
        pages.append(items)

    if args.json:
        print(json.dumps(pages, ensure_ascii=False, indent=2))
        return

    for pi, page in enumerate(pages, 1):
        print(f"===== PAGE-COLUMN {pi} ({len(page)} blocks) =====")
        for b in page:
            flag = {"caption": "CAP", "caption-continuation": "CAP+",
                    "heading": "H2 ", "bullet": "BUL"}.get(b["role"], "   ")
            print(f"[{flag}] {b['text']}")
            print()


if __name__ == "__main__":
    main()
