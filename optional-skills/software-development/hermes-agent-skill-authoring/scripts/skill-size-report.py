#!/usr/bin/env python3
"""Measure a SKILL.md for trimming: size, fence-aware section sizes, overlap.

Usage:
    python3 scripts/skill-size-report.py <skill-dir> [<skill-dir> ...]

The skill dir is the one that contains SKILL.md. Per skill it prints:
  * total characters vs the 100,000-char write cap, and the headroom left
  * per-section character counts, with code fences EXCLUDED (a '#' line inside
    a fence is not a section boundary, and a naive scan mis-sizes every
    section below it)
  * for each section, how much of it is paragraphs ALREADY carried by a
    references/ file or by another section of the same SKILL.md (duplicated ->
    may be dropped) versus unique (-> must be moved out, not deleted)
  * the sizes of the skill's references/ files, to pick a destination

The numbers are a starting point, not the decision: read the candidate
sections before cutting anything.

Stdlib only; runs on /usr/bin/python3 (macOS CommandLineTools Python 3.9).
"""

import hashlib
import os
import re
import sys

CAP = 100000
HEADING_RE = re.compile(r"^(#{1,6})\s+")
FENCE_RE = re.compile(r"^\s{0,3}(`{3,}|~{3,})(.*)$")


def read_text(path):
    with open(path, "r", encoding="utf-8", errors="replace") as handle:
        return handle.read()


def code_mask(lines):
    """Mark each line that sits inside a fenced code block."""
    mask = []
    inside = False
    fence_char = ""
    for line in lines:
        stripped = line.rstrip("\n")
        match = FENCE_RE.match(stripped)
        if match:
            token = match.group(1)
            info = match.group(2).strip()
            if not inside:
                inside = True
                fence_char = token[0]
                mask.append(True)
                continue
            if token[0] == fence_char and not info:
                inside = False
                fence_char = ""
                mask.append(True)
                continue
            mask.append(True)
            continue
        mask.append(inside)
    return mask


def section_ranges(lines, mask):
    """Return (start_idx, end_idx, level, title) for each heading section."""
    heads = []
    for index, line in enumerate(lines):
        if mask[index]:
            continue
        match = HEADING_RE.match(line)
        if match:
            heads.append((index, len(match.group(1)), line.strip()))
    ranges = []
    for position, (start, level, title) in enumerate(heads):
        end = len(lines)
        for next_start, next_level, _title in heads[position + 1:]:
            if next_level <= level:
                end = next_start
                break
        ranges.append((start, end, level, title))
    return ranges


def paragraph_blocks(text):
    """Return (hash, raw_length) for each substantial paragraph."""
    blocks = []
    for block in re.split(r"\n\s*\n", text):
        normalized = re.sub(r"\s+", " ", block).strip().lower()
        if len(normalized) < 40:
            continue
        digest = hashlib.sha256(normalized.encode("utf-8")).hexdigest()
        blocks.append((digest, len(block)))
    return blocks


def analyze(skill_dir):
    skill_md = os.path.join(skill_dir, "SKILL.md")
    if not os.path.isfile(skill_md):
        print(f"SKIP {skill_dir} (no SKILL.md)")
        return
    text = read_text(skill_md)
    lines = text.splitlines(True)
    mask = code_mask(lines)
    ranges = section_ranges(lines, mask)

    ref_hashes = set()
    ref_files = []
    ref_dir = os.path.join(skill_dir, "references")
    if os.path.isdir(ref_dir):
        for name in sorted(os.listdir(ref_dir)):
            if not name.endswith(".md"):
                continue
            path = os.path.join(ref_dir, name)
            ref_text = read_text(path)
            ref_files.append((name, len(ref_text)))
            for digest, _size in paragraph_blocks(ref_text):
                ref_hashes.add(digest)

    section_paras = []
    for start, end, level, title in ranges:
        chunk = "".join(lines[start:end])
        section_paras.append((start, end, level, title, paragraph_blocks(chunk)))

    owners = {}
    for index, section in enumerate(section_paras):
        for digest, _size in section[4]:
            owners.setdefault(digest, set()).add(index)

    rows = []
    for index, (start, end, level, title, paras) in enumerate(section_paras):
        dup = 0
        unique = 0
        for digest, size in paras:
            if digest in ref_hashes or len(owners.get(digest, ())) > 1:
                dup += size
            else:
                unique += size
        total = sum(size for _digest, size in paras)
        rows.append((start + 1, end, level, title, total, dup, unique))

    headroom = CAP - len(text)
    print(f"== {skill_dir}")
    print(f"   SKILL.md {len(text):d} chars | cap {CAP:d} | headroom {headroom:+d}")
    if headroom < 0:
        print("   OVER CAP: the managed write path cannot write this file")
    print("   sections (largest first):")
    for start, end, level, title, total, dup, unique in sorted(
            rows, key=lambda row: row[4], reverse=True):
        print(f"     L{start:<5d} {title[:46]:<46} total={total:<6d} dup={dup:<6d} unique={unique:d}")
    if ref_files:
        print("   references/ (destination candidates):")
        for name, size in sorted(ref_files, key=lambda item: item[1], reverse=True):
            print(f"     {name[:46]:<46} {size:d}")
    print()


def main(argv):
    if len(argv) < 2:
        print(__doc__)
        return 2
    for target in argv[1:]:
        analyze(target)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
