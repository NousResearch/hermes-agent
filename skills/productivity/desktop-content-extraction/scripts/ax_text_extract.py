#!/usr/bin/env python
"""Extract ordered text from a computer_use AX tree JSON dump.

Usage:
    python ax_text_extract.py <elements.json> [--json] [--min-len N]

The JSON is the file whose path `computer_use(action="capture", mode="ax")`
reports in `elements_file`. It contains the FULL element labels (the inline
summary in the tool response truncates them).

Layout: elements carry `bounds` in native desktop coordinates, and a reader
window usually renders several pages side by side, off-screen pages at
negative x. Output is grouped by x-column, ordered top-to-bottom within a
column, so pages come out in reading order.
"""
import json
import sys


def load(path):
    with open(path, encoding="utf-8") as fh:
        data = json.load(fh)
    if isinstance(data, list):
        return data
    for key in ("elements", "nodes", "items"):
        if isinstance(data.get(key), list):
            return data[key]
    raise SystemExit("no element list found in JSON")


def col_of(el):
    b = el.get("bounds")
    return b[0] if b else 0


def row_of(el):
    b = el.get("bounds")
    return b[1] if b else 0


def main():
    args = sys.argv[1:]
    if not args:
        raise SystemExit(__doc__)
    as_json = "--json" in args
    min_len = 1
    if "--min-len" in args:
        min_len = int(args[args.index("--min-len") + 1])
    path = args[0]

    els = load(path)
    texts = [
        e for e in els
        if e.get("role") == "Text" and e.get("label", "").strip()
        and len(e.get("label", "").strip()) >= min_len
    ]
    if not texts:
        print("NO_TEXT_ELEMENTS")
        return

    # Group into columns by x, then order each column top-to-bottom.
    xs = sorted({col_of(e) for e in texts})
    cols = []
    for x in xs:
        if cols and x - cols[-1][0] < 200:
            cols[-1][1].append(x)
        else:
            cols.append([x, [x]])

    out_pages = []
    for base, members in cols:
        members.sort()
        items = sorted(
            (e for e in texts if col_of(e) in members),
            key=lambda e: row_of(e),
        )
        out_pages.append([e["label"].strip() for e in items])

    if as_json:
        print(json.dumps(out_pages, ensure_ascii=False, indent=2))
        return

    for i, page in enumerate(out_pages, 1):
        print(f"===== COLUMN {i} ({len(page)} blocks) =====")
        for block in page:
            print(block)
            print()


if __name__ == "__main__":
    main()