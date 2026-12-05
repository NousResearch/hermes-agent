#!/usr/bin/env python3
"""Inventory every agent-facing text surface in this repo.

Agent-facing = text that can land in a model's context because of where it sits,
not because a human asked for it: AGENTS.md / CLAUDE.md / .cursor rules, skill
files, and architecture/spec docs under website/docs/developer-guide.

Output: a TSV + a markdown summary. Byte sizes are exact; token counts are real
when tiktoken is importable, otherwise bytes/4 and the report says so.

Usage: python evals/instruction_ablation/inventory.py [--root .] [--out DIR]
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path

SKIP_DIRS = {
    "node_modules", "venv", ".venv", "venv-win", ".git", "__pycache__",
    "dist", "build", ".mypy_cache", ".pytest_cache", "site-packages",
    ".hermes", "out",
}

DOC_GLOBS = {
    "agents_md": ["AGENTS.md", "*/AGENTS.md", "**/AGENTS.md"],
    "cursor_rules": [".cursor/rules/**/*.mdc", ".cursorrules", "**/*.mdc"],
    "claude_md": ["CLAUDE.md", "**/CLAUDE.md"],
    "skill": ["skills/**/SKILL.md", "optional-skills/**/SKILL.md"],
    "skill_reference": [
        "skills/**/references/**/*.md",
        "optional-skills/**/references/**/*.md",
        "skills/**/DESCRIPTION.md",
        "optional-skills/**/DESCRIPTION.md",
    ],
    "arch_spec": [
        "website/docs/developer-guide/**/*.md",
        "website/docs/developer-guide/**/*.mdx",
    ],
    "root_readme": ["README.md", "CONTRIBUTING.md", "SECURITY.md", "SOUL.md",
                    "COMPAT_MANIFEST.md"],
}

_TOKENIZER = None
_TOKENIZER_NAME = "bytes/4"
try:  # real tokens when available; never fail the inventory over it
    import tiktoken

    _TOKENIZER = tiktoken.get_encoding("o200k_base")
    _TOKENIZER_NAME = "tiktoken:o200k_base"
except Exception:  # pragma: no cover - environment dependent
    pass


def tokens(text: str) -> int:
    if _TOKENIZER is not None:
        return len(_TOKENIZER.encode(text, disallowed_special=()))
    return (len(text) + 3) // 4


def walk(root: Path, patterns: list[str]) -> list[Path]:
    found: set[Path] = set()
    for pat in patterns:
        for p in root.glob(pat):
            if not p.is_file():
                continue
            if any(part in SKIP_DIRS for part in p.relative_to(root).parts):
                continue
            found.add(p)
    return sorted(found)


IMPERATIVE = re.compile(
    r"\b(never|always|must|do not|don't|avoid|prefer|use|require|ensure|"
    r"keep|write|run|check|verify|reject|delete|split|place|move|mark|treat)\b",
    re.I,
)
JUDGMENT = re.compile(
    r"\b(prefer|when unsure|judgment|judgement|taste|consider|aim|balance|"
    r"reasonable|sensible|if it feels|generally|usually|try to)\b",
    re.I,
)
BACKTICK = re.compile(r"`([^`\n]{2,120})`")
CODEISH = re.compile(r"\.(py|ts|tsx|js|mjs|json|yaml|yml|toml|sh|md)\b|^[a-z_]+$|[A-Za-z_]+\(")


def sentences(text: str) -> list[str]:
    # keep bullet lines whole: they are the unit the reader sees
    out: list[str] = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith(("#", "|", "---", "```")):
            continue
        line = re.sub(r"^[-*+]\s+", "", line)
        line = re.sub(r"^\d+\.\s+", "", line)
        if len(line) < 25:
            continue
        for part in re.split(r"(?<=[.!?])\s+(?=[A-Z`])", line):
            part = part.strip()
            if len(part) >= 25:
                out.append(part)
    return out


def classify(sentence: str) -> str:
    """Coarse, auditable bucket. Manual adjudication happens in CLASSIFICATION.md."""
    has_imperative = bool(IMPERATIVE.search(sentence))
    has_judgment = bool(JUDGMENT.search(sentence))
    refs = BACKTICK.findall(sentence)
    code_refs = [r for r in refs if CODEISH.search(r)]
    if has_judgment:
        return "irreducible-judgment"
    if has_imperative and code_refs:
        return "enforceable-candidate"
    if has_imperative:
        return "enforceable-candidate"
    if code_refs:
        return "restates-code-or-types"
    return "irreducible-judgment"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(Path(__file__).resolve().parents[2]))
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent / "out"))
    args = ap.parse_args()
    root = Path(args.root).resolve()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    rows = []
    for kind, globs in DOC_GLOBS.items():
        for path in walk(root, globs):
            rel = path.relative_to(root).as_posix()
            text = path.read_text(encoding="utf-8", errors="replace")
            sents = sentences(text)
            buckets: dict[str, int] = {}
            for s in sents:
                b = classify(s)
                buckets[b] = buckets.get(b, 0) + 1
            rows.append({
                "kind": kind,
                "path": rel,
                "bytes": len(text.encode("utf-8")),
                "lines": text.count("\n") + 1,
                "tokens": tokens(text),
                "sentences": len(sents),
                **{f"n_{k}": v for k, v in sorted(buckets.items())},
            })

    fieldnames = sorted({k for r in rows for k in r})
    with (out / "inventory.tsv").open("w", encoding="utf-8") as fh:
        fh.write("\t".join(fieldnames) + "\n")
        for r in rows:
            fh.write("\t".join(str(r.get(k, "")) for k in fieldnames) + "\n")

    by_kind: dict[str, dict[str, int]] = {}
    for r in rows:
        k = by_kind.setdefault(r["kind"], {"files": 0, "bytes": 0, "tokens": 0, "sentences": 0})
        k["files"] += 1
        k["bytes"] += r["bytes"]
        k["tokens"] += r["tokens"]
        k["sentences"] += r["sentences"]

    summary = {
        "root": str(root),
        "tokenizer": _TOKENIZER_NAME,
        "totals": {
            "files": len(rows),
            "bytes": sum(r["bytes"] for r in rows),
            "tokens": sum(r["tokens"] for r in rows),
        },
        "by_kind": by_kind,
        "largest": sorted(rows, key=lambda r: -r["tokens"])[:20],
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2))

    lines = [
        "# Agent-facing text inventory",
        "",
        f"Root: `{root}` · tokenizer: `{_TOKENIZER_NAME}`",
        "",
        "| kind | files | bytes | tokens |",
        "|---|---:|---:|---:|",
    ]
    for kind, v in sorted(by_kind.items(), key=lambda kv: -kv[1]["tokens"]):
        lines.append(f"| {kind} | {v['files']} | {v['bytes']:,} | {v['tokens']:,} |")
    lines += ["", "## Largest files", "", "| tokens | bytes | path |", "|---:|---:|---|"]
    for r in summary["largest"]:
        lines.append(f"| {r['tokens']:,} | {r['bytes']:,} | `{r['path']}` |")
    (out / "INVENTORY.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines[:40]))
    print(f"\nwrote {out/'inventory.tsv'} ({len(rows)} files)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
