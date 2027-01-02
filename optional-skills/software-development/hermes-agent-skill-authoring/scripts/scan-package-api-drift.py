#!/usr/bin/env python3
"""Find stale library APIs inside a skill package's reference files.

A package that teaches a library API states the current API in its top-level
SKILL.md and demonstrates it in fenced code blocks under references/. When only
the note was updated, the package contradicts itself.

This scanner reports the candidates and clusters them BY SHAPE, so the rewrite
cost is a shape count rather than a block count. Top-level SKILL.md hits are
reported separately: a top-level hit may be the note DECLARING a removal, which
is correct, so only reference hits are the defect.

Usage:
    scan-package-api-drift.py --package <dir> --pattern <regex> [--pattern <regex>...]
    scan-package-api-drift.py --package <dir> --pattern <regex> --json
    scan-package-api-drift.py --self-test

Exit codes: 0 = ran (findings are reported, not enforced)
            2 = usage error
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections import defaultdict
from typing import Any

FENCE_RE = re.compile(r"^\s*(```|~~~)")
REMOVAL_RE = re.compile(
    r"\b(removed|no longer|not available|does not exist|was removed|"
    r"has been removed|deprecated|superseded|replaced by|renamed)\b",
    re.IGNORECASE,
)
COMMENT_ONLY_RE = re.compile(r"^\s*(#|//)")


def iter_code_blocks(lines):
    """Yield (start_idx, end_idx) for each fenced code block, 0-based, inclusive."""
    fence = None
    start = 0
    for i, line in enumerate(lines):
        m = FENCE_RE.match(line)
        if fence is None:
            if m:
                fence = m.group(1)
                start = i + 1
        else:
            if m and m.group(1) == fence:
                yield (start, i - 1)
                fence = None
    if fence is not None:
        yield (start, len(lines) - 1)


def _strip_trailing_comment(s: str) -> str:
    """Remove a trailing comment, but only when it is genuinely one.

    A '#' or '//' inside a quoted string, or the '//' of a URL scheme, is not a
    comment -- stripping it would mangle the code shape.
    """
    for marker in ("#", "//"):
        start = 0
        while True:
            idx = s.find(marker, start)
            if idx == -1:
                break
            before = s[:idx]
            if before.count('"') % 2 or before.count("'") % 2:
                start = idx + len(marker)
                continue
            if marker == "//" and idx > 0 and s[idx - 1] == ":":
                start = idx + len(marker)
                continue
            return s[:idx].strip()
    return s


def normalize(line: str) -> str:
    """Collapse whitespace and drop comments so similar shapes cluster."""
    if COMMENT_ONLY_RE.match(line):
        return ""
    return " ".join(_strip_trailing_comment(line).split())


def shape_key(block_lines, pattern):
    """The normalised stale lines of a block -- its shape.

    Never empty: a block whose only stale line is a comment still yields a key,
    so a finding is never silently dropped.
    """
    stale = [normalize(l) for l in block_lines if pattern.search(l)]
    stale = [s for s in stale if s]
    return tuple(stale) if stale else ("<comment-only>",)


def scan(package_dir: str, patterns):
    """Return a findings dict for one package directory."""
    pkg = os.path.abspath(package_dir)
    if not os.path.isdir(pkg):
        raise SystemExit(f"not a directory: {pkg}")

    compiled = [re.compile(p) for p in patterns]
    per_pattern = {}

    for idx, pattern in enumerate(compiled):
        ref_hits: list[dict[str, Any]] = []   # stale blocks and prose in references/
        top_hits: list[dict[str, Any]] = []   # hits in the top-level SKILL.md
        shapes = defaultdict(list)

        for root, dirs, names in os.walk(pkg):
            dirs[:] = [d for d in dirs if not d.startswith(".")]
            for name in sorted(names):
                if not name.endswith(".md"):
                    continue
                path = os.path.join(root, name)
                rel = os.path.relpath(path, pkg)
                is_top = rel == "SKILL.md"
                try:
                    with open(path, "r", encoding="utf-8", errors="replace") as fh:
                        lines = fh.read().splitlines()
                except OSError:
                    continue

                blocks = list(iter_code_blocks(lines))

                for b_start, b_end in blocks:
                    if b_end < b_start:
                        continue
                    block = lines[b_start : b_end + 1]
                    if not any(pattern.search(l) for l in block):
                        continue
                    key = shape_key(block, pattern)
                    rec = {
                        "file": rel,
                        "line": b_start + 1,
                        "kind": "code_block",
                        "shape": list(key),
                    }
                    if is_top:
                        top_hits.append(rec)
                    else:
                        ref_hits.append(rec)
                        # shape statistics count REFERENCE hits only -- a top-level
                        # block is the note, not a defect to rewrite
                        shapes[key].append(f"{rel}:{b_start + 1}")

                # prose mentions: stale symbol named outside a code block
                in_block = set()
                for b_start, b_end in blocks:
                    in_block.update(range(b_start, b_end + 1))
                for i, line in enumerate(lines):
                    if i in in_block:
                        continue
                    if not pattern.search(line):
                        continue
                    rec = {
                        "file": rel,
                        "line": i + 1,
                        "kind": "prose",
                        "text": line.strip(),
                        "declared_removal": bool(REMOVAL_RE.search(line)),
                    }
                    (top_hits if is_top else ref_hits).append(rec)

        per_pattern[patterns[idx]] = {
            "reference_hits": ref_hits,
            "top_level_hits": top_hits,
            "distinct_shapes": len(shapes),
            "shape_groups": [
                {"count": len(v), "example": v[0], "shape": list(k)}
                for k, v in sorted(shapes.items(), key=lambda kv: (-len(kv[1]), kv[0]))
            ],
            "files_with_reference_hits": sorted({h["file"] for h in ref_hits}),
        }

    return per_pattern


def render(per_pattern):
    out = []
    for pattern, res in per_pattern.items():
        out.append(f"pattern: {pattern}")
        out.append(
            f"  reference hits: {len(res['reference_hits'])}"
            f"   distinct shapes: {res['distinct_shapes']}"
            f"   files: {len(res['files_with_reference_hits'])}"
        )
        for grp in res["shape_groups"]:
            out.append(f"    x{grp['count']:<4} {grp['example']}")
            for line in grp["shape"]:
                out.append(f"           | {line}")
        if res["top_level_hits"]:
            out.append(f"  top-level SKILL.md hits: {len(res['top_level_hits'])}")
            for h in res["top_level_hits"][:10]:
                mark = " (declared removal)" if h.get("declared_removal") else ""
                if h.get("kind") == "prose":
                    detail = h.get("text", "")
                else:
                    detail = " | ".join(h.get("shape", []))
                out.append(f"    {h['file']}:{h['line']}{mark}: {detail}")
            if len(res["top_level_hits"]) > 10:
                out.append(f"    ... {len(res['top_level_hits']) - 10} more")
        out.append("")
    return "\n".join(out)


def self_test():
    """Verify the scanner on a synthetic package: known shapes in, known counts out."""
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        pkg = os.path.join(tmp, "pkg")
        os.makedirs(os.path.join(pkg, "references"))
        with open(os.path.join(pkg, "SKILL.md"), "w", encoding="utf-8") as fh:
            fh.write(
                "# Demo\n\n"
                "`PPOTrainer` has been removed; use `RLOOTrainer`.\n\n"
                "```python\nfrom trl import PPOTrainer\n```\n"
            )
        with open(os.path.join(pkg, "references", "a.md"), "w", encoding="utf-8") as fh:
            fh.write(
                "```python\nfrom trl import PPOTrainer\ntrainer = PPOTrainer(...)\n```\n\n"
                "```python\nfrom trl import PPOTrainer\ntrainer = PPOTrainer(...)\n```\n\n"
                "```python\nimport guidance\nlm = guidance.models.Anthropic(...)\n```\n"
            )
        with open(os.path.join(pkg, "references", "b.md"), "w", encoding="utf-8") as fh:
            fh.write("```python\nfrom trl import PPOTrainer\ntrainer = PPOTrainer(...)\n```\n")

        res = scan(pkg, ["PPOTrainer", r"models\.Anthropic"])

        ppo = res["PPOTrainer"]
        # 3 reference blocks, all the SAME shape -> 1 shape, count 3.
        # The top-level SKILL.md also holds a stale block, and it must NOT
        # pollute the shape statistics (that is the whole point of the split).
        assert ppo["distinct_shapes"] == 1, f"expected 1 shape, got {ppo['distinct_shapes']}"
        assert ppo["shape_groups"][0]["count"] == 3, f"expected 3, got {ppo['shape_groups'][0]['count']}"
        assert len(ppo["reference_hits"]) == 3, f"expected 3 hits, got {len(ppo['reference_hits'])}"
        assert ppo["files_with_reference_hits"] == ["references/a.md", "references/b.md"]
        assert len(ppo["top_level_hits"]) >= 1, "top-level hit must be reported separately"

        anth = res[r"models\.Anthropic"]
        assert anth["distinct_shapes"] == 1, anth["distinct_shapes"]
        assert len(anth["reference_hits"]) == 1, len(anth["reference_hits"])

        # a URL must survive normalisation intact
        assert normalize('url = "https://api.anthropic.com/v1/"') == 'url = "https://api.anthropic.com/v1/"'
        # a trailing comment must be stripped
        assert normalize("lm = f(x)  # old api") == "lm = f(x)"
        # a pattern matching nothing yields nothing
        empty = scan(pkg, ["ZZZ_no_such_symbol_ZZZ"])
        assert not empty["ZZZ_no_such_symbol_ZZZ"]["reference_hits"]

    print("SELFTEST OK")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--package", help="package directory to scan")
    ap.add_argument("--pattern", action="append", default=[], help="stale-API regex (repeatable)")
    ap.add_argument("--json", action="store_true", help="emit JSON instead of text")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args(argv)

    if args.self_test:
        return self_test()
    if not args.package or not args.pattern:
        ap.print_usage(sys.stderr)
        print("\n--package and --pattern are required (or use --self-test)", file=sys.stderr)
        return 2

    per_pattern = scan(args.package, args.pattern)
    if args.json:
        print(json.dumps(per_pattern, indent=2, sort_keys=True))
    else:
        print(render(per_pattern))
    return 0


if __name__ == "__main__":
    sys.exit(main())
