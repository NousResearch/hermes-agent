#!/usr/bin/env python
"""Verify the assembled document is in sync with its section files.

A repair pass edits the section files; the assembled document is a
separate artifact. If a repair lands in a section but the document was
not re-assembled, the deliverable still carries the old wording and the
release gate keeps failing on text nobody can find in sections/.

This checks the other direction too: it reports sections whose current
body is absent from the document.

Usage:
    python3 check_sync.py <final.md> --sections <sections_dir>

Exit 0 = in sync, 1 = drift detected.
"""
import argparse
import os
import re
import sys

HEADING = re.compile(r"^(#{1,5})\s+(.*)$")


def demote(text):
    """Shift every heading level down by one, the way the assembler does."""
    out = []
    for line in text.splitlines():
        m = HEADING.match(line)
        if m:
            out.append("#" * (len(m.group(1)) + 1) + " " + m.group(2).strip())
        else:
            out.append(line)
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("final")
    ap.add_argument("--sections", required=True)
    args = ap.parse_args()

    if not os.path.isdir(args.sections):
        sys.exit(f"sections dir not found: {args.sections}")

    doc = open(args.final, encoding="utf-8").read()
    names = sorted(f for f in os.listdir(args.sections)
                   if f.endswith(".md"))

    missing = []
    empty = []
    for name in names:
        path = os.path.join(args.sections, name)
        raw = open(path, encoding="utf-8").read().strip()
        if not raw:
            empty.append(name)
            continue
        body = demote(raw)
        if body not in doc:
            missing.append(name)

    print(f"SECTIONS={len(names)}")
    if empty:
        print(f"EMPTY={len(empty)}")
        for n in empty:
            print(f"  - {n} (empty)")
    if missing:
        print(f"OUT_OF_SYNC={len(missing)}")
        for n in missing:
            print(f"  - {n} (section body not present in the document)")

    if missing or empty:
        print("DRIFT: re-assemble the document from sections/ and re-run the gates")
        sys.exit(1)
    print("IN_SYNC: every section body is present in the document")


if __name__ == "__main__":
    main()
