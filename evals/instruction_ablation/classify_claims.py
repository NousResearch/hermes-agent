#!/usr/bin/env python3
"""Extract and bucket every claim in the always-on instruction files.

Always-on = root AGENTS.md plus every area AGENTS.md (delivered by
agent/subdirectory_hints.py), because those are the bytes a model pays for on
every turn. Skills and developer-guide docs are on-demand and inventoried
separately.

Bucket legend
  restates-code-or-types      sentence states what code/type already states
  enforceable-candidate       imperative that a check could decide
  irreducible-judgment        taste/intent; no mechanical oracle

`check_family` is a guess at the cheapest oracle for an enforceable row, so the
adjudication table can be filled in without re-reading prose.

Usage: python evals/instruction_ablation/classify_claims.py [--out DIR]
"""

from __future__ import annotations

import argparse
import csv
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]

FAMILIES = [
    ("hardcoded-hermes-home", r"~/?\.hermes|hardcode"),
    ("env-var-for-config", r"HERMES_\w+|env var"),
    ("file-size", r"2,?000 lines|300 lines|god file|split along"),
    ("branch-ladder", r"if/elif|elif ladder|4 branches"),
    ("doc-path-drift", r"\.py`|\.ts`|AGENTS\.md|stale|doc file"),
    ("test-shape", r"change.?detector|reads? a? ?`?\.py|snapshot|assert"),
    ("import-boundary", r"import from|compat pointer|re-export|PLUGIN-COMPAT"),
    ("frontmatter", r"frontmatter|YAML|name:|description:"),
    ("size-cap", r"8k chars|32k|truncat"),
    ("process-identity", r"argv|cmdline|substring"),
    ("cache-invariant", r"cache|system prompt|byte-stable|alternation"),
    ("allowlist", r"allowlist|whitelist|exempt"),
]

IMPERATIVE = re.compile(
    r"\b(never|always|must|do not|don't|avoid|prefer|use|require|ensure|"
    r"keep|write|run|check|verify|reject|delete|split|place|move|mark|treat)\b",
    re.I,
)
JUDGMENT = re.compile(
    r"\b(prefer|when unsure|judgment|judgement|taste|consider|aim|balance|"
    r"reasonable|sensible|if it feels|generally|usually|try to|read the balance)\b",
    re.I,
)
BACKTICK = re.compile(r"`([^`\n]{2,120})`")
ROOT = ROOT  # keep name for clarity


def claim_family(sentence: str) -> str:
    for name, pat in FAMILIES:
        if re.search(pat, sentence, re.I):
            return name
    return ""


def bucket(sentence: str) -> str:
    if IMPERATIVE.search(sentence) and not JUDGMENT.search(sentence):
        return "enforceable-candidate"
    if JUDGMENT.search(sentence):
        return "irreducible-judgment"
    if BACKTICK.search(sentence):
        return "restates-code-or-types"
    return "irreducible-judgment"


def iter_claims(text: str):
    for lineno, raw in enumerate(text.splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith(("#", "|", "---", "```", ">")):
            continue
        line = re.sub(r"^[-*+]\s+", "", line)
        line = re.sub(r"^\d+\.\s+", "", line)
        for part in re.split(r"(?<=[.!?])\s+(?=[A-Z`])", line):
            part = part.strip()
            if len(part) >= 30:
                yield lineno, part


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(HERE / "out"))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    docs = [ROOT / "AGENTS.md"] + sorted(p for p in ROOT.glob("*/AGENTS.md"))
    docs += sorted(p for p in ROOT.glob("*/*/AGENTS.md"))
    docs = [p for p in docs if p.exists()
            and not any(part in {"node_modules", "venv", ".venv", "__pycache__", "dist"}
                        for part in p.relative_to(ROOT).parts)]
    rows = []
    for doc in docs:
        if not doc.exists():
            continue
        rel = doc.relative_to(ROOT).as_posix()
        for lineno, sentence in iter_claims(doc.read_text(encoding="utf-8", errors="replace")):
            b = bucket(sentence)
            rows.append({
                "doc": rel,
                "line": lineno,
                "bucket": b,
                "check_family": claim_family(sentence) if b == "enforceable-candidate" else "",
                "sentence": sentence,
            })

    with (out / "claims.tsv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["doc", "line", "bucket", "check_family", "sentence"],
                           delimiter="\t", quoting=csv.QUOTE_MINIMAL)
        w.writeheader()
        w.writerows(rows)

    counts: dict[str, int] = {}
    fam: dict[str, int] = {}
    for r in rows:
        counts[r["bucket"]] = counts.get(r["bucket"], 0) + 1
        if r["check_family"]:
            fam[r["check_family"]] = fam.get(r["check_family"], 0) + 1
    print(f"claims: {len(rows)}")
    for k, v in sorted(counts.items(), key=lambda kv: -kv[1]):
        print(f"  {k:28s} {v}")
    print("check families:")
    for k, v in sorted(fam.items(), key=lambda kv: -kv[1]):
        print(f"  {k:28s} {v}")
    print(f"wrote {out/'claims.tsv'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
