#!/usr/bin/env python3
"""Merge multiple PDFs into one, optionally adding a bookmark per source file."""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8")
        except Exception:
            pass
    parser = argparse.ArgumentParser(description="Merge PDFs (pypdf).")
    parser.add_argument("inputs", nargs="+", help="Input PDF paths, in order")
    parser.add_argument("-o", "--output", required=True, help="Output PDF path")
    parser.add_argument("--bookmarks", action="store_true",
                        help="Add a top-level bookmark per input file (its basename)")
    args = parser.parse_args()

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import _pdfc

    cmd_args = [*args.inputs, "-o", args.output]
    if args.bookmarks:
        cmd_args.append("--bookmarks")
    rc = _pdfc.try_run("merge", cmd_args)
    if rc is not None:
        return rc

    try:
        from pypdf import PdfReader, PdfWriter
    except ImportError:
        print("Missing dependency: 'pypdf' is not importable here; rerun with the documents interpreter $PY from the pdf skill's Prerequisites setup block", file=sys.stderr)
        return 2

    writer = PdfWriter()
    total = 0
    for path in args.inputs:
        reader = PdfReader(path)
        if reader.is_encrypted:
            print(f"Error: {path} is encrypted; decrypt it first with pdf_secure.py --decrypt", file=sys.stderr)
            return 3
        start = total
        for page in reader.pages:
            writer.add_page(page)
            total += 1
        if args.bookmarks:
            writer.add_outline_item(title=os.path.splitext(os.path.basename(path))[0], page_number=start)
    with open(args.output, "wb") as fh:
        writer.write(fh)
    print(json.dumps({"output": args.output, "inputs": len(args.inputs), "page_count": total}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
