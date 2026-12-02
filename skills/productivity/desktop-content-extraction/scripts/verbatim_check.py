#!/usr/bin/env python
"""Detect verbatim copying between the captured source text and the
deliverable.

Usage:
    python verbatim_check.py <final.md> --source <pages_dir> [--min-run 40]
                             [--review-run 30] [--json]

The deliverable is meant to be a derived work - study notes, teaching
material - not a reproduction. This checker finds the places where the
draft still reproduces the source too literally, so they can be rewritten
before release.

How it works:

  * The source pages (page_NNNN.md) and the deliverable are normalized:
    lowercase, all whitespace and punctuation removed, only letters,
    digits and Hangul kept.
  * Every K-character shingle of the source is indexed.
  * The deliverable's prose paragraphs are scanned shingle by shingle; a
    consecutive run of shingles that all occur in the source is a
    verbatim span.
  * Runs at or above --min-run characters are reported as VERBATIM,
    shorter ones as REVIEW.

Scope: prose paragraphs only. Tables, code blocks, Mermaid blocks,
captions and short quoted terms are skipped - a table cell value or a
technical term is a fact, not protected expression, and flagging them
would bury the real findings.

Exit code 0 = clean, 1 = verbatim spans found.
"""
import argparse
import json
import os
import re
import sys

KEEP = re.compile(r"[^0-9a-z가-힣]")
FENCE = re.compile(r"^```")
TABLE_ROW = re.compile(r"^\s*\|.*\|\s*$")
PAGE_FILE = re.compile(r"^page_(\d+)\.md$", re.IGNORECASE)


def norm(text):
    return KEEP.sub("", text.lower())


def prose_paragraphs(md_text):
    """Yield (line_no, text) for prose paragraphs, skipping structural blocks."""
    lines = md_text.splitlines()
    in_fence = False
    buf = []
    start = 0
    for i, raw in enumerate(lines, 1):
        line = raw.strip()
        if FENCE.match(line):
            if buf:
                yield start, " ".join(buf)
                buf = []
            in_fence = not in_fence
            continue
        if in_fence:
            continue
        if not line or TABLE_ROW.match(line):
            if buf:
                yield start, " ".join(buf)
                buf = []
            continue
        if line.startswith("#"):
            if buf:
                yield start, " ".join(buf)
                buf = []
            continue
        if line.startswith(">"):
            # captions / quotes: short, but still worth checking lightly
            if buf:
                yield start, " ".join(buf)
                buf = []
            continue
        if line.startswith("<!--"):
            continue
        if not buf:
            start = i
        buf.append(line)
    if buf:
        yield start, " ".join(buf)


def build_index(pages_dir, k):
    """shingle -> set of page numbers"""
    index = {}
    for name in sorted(os.listdir(pages_dir)):
        m = PAGE_FILE.match(name)
        if not m:
            continue
        page = int(m.group(1))
        text = open(os.path.join(pages_dir, name), encoding="utf-8").read()
        # strip the type markers and headings so they do not inflate matches
        text = re.sub(r"<!--.*?-->", " ", text)
        text = re.sub(r"^#.*$", " ", text, flags=re.MULTILINE)
        n = norm(text)
        for i in range(max(0, len(n) - k + 1)):
            index.setdefault(n[i:i + k], set()).add(page)
    return index


def find_runs(norm_text, index, k):
    """Return list of (covered_chars, pages) for consecutive shingle runs.

    Shingles advance one character at a time, so a run of N shingles
    covers N + k - 1 characters, not N * k.
    """
    runs = []
    cur = 0
    cur_pages = set()
    for i in range(max(0, len(norm_text) - k + 1)):
        sh = norm_text[i:i + k]
        pages = index.get(sh)
        if pages:
            if cur == 0:
                cur_pages = set(pages)
            else:
                cur_pages |= pages
            cur += 1
        else:
            if cur:
                runs.append((cur + k - 1, sorted(cur_pages)))
            cur = 0
            cur_pages = set()
    if cur:
        runs.append((cur + k - 1, sorted(cur_pages)))
    # merge overlapping runs
    merged = []
    for length, pages in runs:
        if merged and length >= merged[-1][0]:
            merged[-1] = (length, sorted(set(merged[-1][1]) | set(pages)))
        else:
            merged.append((length, pages))
    return merged


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("final")
    ap.add_argument("--source", required=True, help="directory of page_NNNN.md files")
    ap.add_argument("--min-run", type=int, default=40)
    ap.add_argument("--review-run", type=int, default=30)
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    if not os.path.isdir(args.source):
        sys.exit(f"source dir not found: {args.source}")

    k = max(8, args.review_run)
    index = build_index(args.source, k)
    if not index:
        print("SOURCE_EMPTY (no page_NNNN.md files found)")
        return

    md = open(args.final, encoding="utf-8").read()
    findings = []
    for line_no, text in prose_paragraphs(md):
        n = norm(text)
        if len(n) < args.review_run:
            continue
        for length, pages in find_runs(n, index, k):
            if length < args.review_run:
                continue
            level = "VERBATIM" if length >= args.min_run else "REVIEW"
            findings.append({
                "line": line_no, "level": level, "chars": length,
                "pages": pages, "text": text[:160],
            })

    verbatim = [f for f in findings if f["level"] == "VERBATIM"]
    review = [f for f in findings if f["level"] == "REVIEW"]

    if args.json:
        print(json.dumps({"verbatim": verbatim, "review": review}, ensure_ascii=False, indent=2))
    else:
        print(f"SOURCE_SHINGLES={len(index)}")
        print(f"VERBATIM={len(verbatim)}")
        print(f"REVIEW={len(review)}")
        for f in verbatim + review:
            print(f"  [{f['level']}] line {f['line']}: {f['chars']} chars "
                  f"~ source p.{','.join(str(p) for p in f['pages'])}")
            print(f"      {f['text'][:120]}")

    sys.exit(1 if verbatim else 0)


if __name__ == "__main__":
    main()
