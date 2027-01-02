#!/usr/bin/env python3
"""Verify a chunked Markdown set reconstructs its source byte-for-byte.

Usage:
    python verify-chunk-reconstruction.py --chunks <dir> --source <file>
                                           [--pattern 'llms-txt-*.md']

Each chunk file must begin with a provenance header:

    <!-- Unsloth docs chunk 3 of 13 - from llms-txt.md (lines 100-200). Pages: ... -->

The header is NEW content and is not part of the source. A chunk file is
header + "\n" + "\n" + body: the header sits on its own line, then a BLANK
line, then source content. Exactly ONE newline is therefore stripped after the
header line before the body is compared -- stripping the header's own newline
too removes a byte from every chunk and makes the reconstruction short by
exactly the chunk count.

The source may be the PRISTINE source or a TRANSFORMED baseline (the pristine
source with an intentional title/anchor map applied); the script is agnostic
and only checks that the chunks rebuild whatever source it is given.

Exit 0 = byte-exact reconstruction. Exit 1 = not byte-exact, or the inputs
could not be parsed (an empty glob is a FAILURE, never a silent pass).
"""

import argparse
import glob
import os
import re
import sys

HEADER_RE = re.compile(
    r"^<!--\s*.*?\bchunk\s+(?P<n>\d+)\s+of\s+(?P<total>\d+)\b"
    r".*?\bfrom\s+(?P<src>\S+)\s+\(lines\s+(?P<a>\d+)-(?P<b>\d+)\)"
    r".*?-->\s*$"
)


def fail(msg):
    print(f"FAIL: {msg}")
    return 1


def parse_chunk(path):
    """Return (chunk_no, total, src_name, a, b, header, body) or raise ValueError."""
    with open(path, encoding="utf-8", newline="") as fh:
        raw = fh.read()
    if "\n" not in raw:
        raise ValueError(f"{path}: no newline -- file is not 'header\\n\\nbody'")
    head, rest = raw.split("\n", 1)
    m = HEADER_RE.match(head)
    if not m:
        raise ValueError(f"{path}: unparseable provenance header: {head[:120]!r}")
    # Strip exactly ONE separator newline after the header line.
    body = rest.removeprefix("\n")
    return (int(m.group("n")), int(m.group("total")), m.group("src"),
            int(m.group("a")), int(m.group("b")), head, body)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--chunks", required=True, help="directory holding the chunk files")
    ap.add_argument("--source", required=True, help="the source file the chunks were cut from")
    ap.add_argument("--pattern", default="*.md", help="glob within --chunks (default: *.md)")
    args = ap.parse_args()

    files = sorted(glob.glob(os.path.join(args.chunks, args.pattern)))
    if not files:
        return fail(f"no chunk files matched {args.pattern!r} in {args.chunks} -- nothing was verified")

    chunks = []
    for path in files:
        try:
            chunks.append(parse_chunk(path))
        except ValueError as exc:
            return fail(str(exc))
    chunks.sort(key=lambda c: c[0])

    with open(args.source, encoding="utf-8", newline="") as fh:
        source = fh.read()
    src_lines = source.split("\n")
    src_base = os.path.basename(args.source)

    # --- structural checks -------------------------------------------------
    expected = list(range(1, len(chunks) + 1))
    actual = [c[0] for c in chunks]
    if actual != expected:
        return fail(f"chunk numbering is not contiguous 1..{len(chunks):d} (got {actual})")
    totals = set(c[1] for c in chunks)
    if len(totals) != 1:
        return fail(f"chunks disagree on the total count: {sorted(totals)}")
    if totals.pop() != len(chunks):
        return fail("header says a different total than the number of chunk files")
    for c in chunks:
        if c[2] != src_base:
            return fail(f"chunk {c[0]:d} claims source {c[2]!r} but --source is {src_base!r}")
        if not (1 <= c[3] <= c[4] <= len(src_lines)):
            return fail(f"chunk {c[0]:d} line range {c[3]:d}-{c[4]:d} is outside the source ({len(src_lines):d} lines)")

    # --- per-chunk comparison ---------------------------------------------
    print(f"chunks: {len(chunks):d}   source: {src_base} ({len(source):d} chars, {len(src_lines):d} lines)")
    for i, (n, _tot, _src, a, b, _h, body) in enumerate(chunks):
        core = "\n".join(src_lines[a - 1:b])
        want = core + ("" if i == len(chunks) - 1 else "\n")
        if body == want:
            print(f"  chunk {n:<3} lines {a:d}-{b:<9d} MATCH ({len(body)} chars)")
        else:
            delta = len(body) - len(want)
            print(f"  chunk {n:<3} lines {a:d}-{b:<9d} MISMATCH (delta {delta:+d})")

    # --- global reconstruction --------------------------------------------
    reconstructed = "".join(c[6] for c in chunks)
    delta = len(reconstructed) - len(source)
    print(f"reconstruction: {len(reconstructed):d} chars vs source {len(source):d} chars (delta {delta:+d})")
    if delta == 0 and reconstructed == source:
        print("RESULT: PASS -- chunks reconstruct the source byte-for-byte")
        return 0

    n = len(chunks)
    if delta == -n:
        print("DIAGNOSIS: short by exactly one byte per chunk -- the blank separator "
              "line after each header is being stripped along with the header's own "
              "newline. Strip one newline FEWER after the header.")
    elif delta == n:
        print("DIAGNOSIS: long by exactly one byte per chunk -- each chunk is missing "
              "the trailing newline that separates it from the next chunk's slice.")
    else:
        print("DIAGNOSIS: delta is not a multiple of the chunk count -- the line ranges "
              "and the chunk bodies disagree somewhere; inspect the per-chunk table above.")
    return 1


if __name__ == "__main__":
    sys.exit(main())
