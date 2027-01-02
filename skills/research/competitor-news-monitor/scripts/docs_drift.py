#!/usr/bin/env python3
"""Join an approved release list to exported help content and report stale passages.

Read-only: help files are opened for reading and nothing is published or edited. The output is a
review report (markdown or JSON) with, per finding, the page, heading path, the current passage,
a proposed passage (released changes only), the release evidence link, a review owner and an
uncertainty note.

Release list (JSON):
  {"releases": [{"id", "status": "released"|"announced"|"planned"|"reverted", "date", "source",
                 "changes": [{"id", "summary", "old", "new", "match": ["alias", ...]}]}]}
  "old" is the obsolete phrase or value the docs may still cite; "match" adds spellings of it.
  "new" is the shipped replacement; omit it when a feature was removed (the owner drafts prose).

Rules
  * released  -> "rewrite" finding with before and proposed after passages;
  * announced / planned -> "watch" finding: the passage is listed, never rewritten;
  * reverted  -> ignored;
  * every page and heading that cites the old phrase is a separate finding;
  * with --state, findings seen on a previous run are suppressed until the passage text, the
    change, or the release status changes; findings that disappeared are counted as resolved.

Usage
  python3 docs_drift.py --releases releases.json --help-dir ./help-export \
      [--owners owners.json] [--state drift-state.json] [--format md|json] [--out report.md]
"""

from __future__ import annotations

import argparse
import fnmatch
import hashlib
import html
import json
import re
import sys
from pathlib import Path

HELP_SUFFIXES = {".md", ".markdown", ".mdx", ".txt", ".html", ".htm"}
KIND_BY_STATUS = {"released": "rewrite", "announced": "watch", "planned": "watch"}
_MD_HEADING = re.compile(r"^(#{1,6})\s+(.*?)\s*#*\s*$")
_HTML_BLOCK = re.compile(r"<(h[1-6]|p|li|td|dd|blockquote|pre)\b[^>]*>(.*?)</\1>", re.IGNORECASE | re.DOTALL)
_TAG = re.compile(r"<[^>]+>")


# ---------------------------------------------------------------------------
# Help export -> (heading path, passage) blocks
# ---------------------------------------------------------------------------


def _push_heading(stack: list[tuple[int, str]], level: int, title: str) -> None:
    while stack and stack[-1][0] >= level:
        stack.pop()
    stack.append((level, title))


def _markdown_blocks(text: str) -> list[tuple[str, str]]:
    blocks: list[tuple[str, str]] = []
    stack: list[tuple[int, str]] = []
    paragraph: list[str] = []

    def flush() -> None:
        if paragraph:
            blocks.append((" > ".join(t for _, t in stack), " ".join(" ".join(paragraph).split())))
            paragraph.clear()

    for line in text.splitlines():
        heading = _MD_HEADING.match(line)
        if heading:
            flush()
            _push_heading(stack, len(heading.group(1)), heading.group(2).strip())
        elif line.strip():
            paragraph.append(line.strip())
        else:
            flush()
    flush()
    return blocks


def _html_blocks(text: str) -> list[tuple[str, str]]:
    blocks: list[tuple[str, str]] = []
    stack: list[tuple[int, str]] = []
    for match in _HTML_BLOCK.finditer(text):
        tag, inner = match.group(1).lower(), " ".join(html.unescape(_TAG.sub(" ", match.group(2))).split())
        if not inner:
            continue
        if tag.startswith("h"):
            _push_heading(stack, int(tag[1]), inner)
        else:
            blocks.append((" > ".join(t for _, t in stack), inner))
    return blocks


def help_blocks(help_dir: Path) -> list[tuple[str, str, str]]:
    """(relative page, heading path, passage) for every passage in the export."""
    found = []
    for path in sorted(p for p in help_dir.rglob("*") if p.is_file() and p.suffix.lower() in HELP_SUFFIXES):
        text = path.read_text(encoding="utf-8", errors="replace")
        parse = _html_blocks if path.suffix.lower() in {".html", ".htm"} else _markdown_blocks
        page = path.relative_to(help_dir).as_posix()
        found += [(page, heading, passage) for heading, passage in parse(text)]
    return found


# ---------------------------------------------------------------------------
# Matching
# ---------------------------------------------------------------------------


def _term_pattern(term: str) -> re.Pattern[str]:
    flexible = r"\s*".join(re.escape(part) for part in term.split())
    return re.compile(rf"(?<![\w.]){flexible}(?![\w])", re.IGNORECASE)


def _owner(page: str, owners: dict[str, str]) -> str:
    return next((owner for pattern, owner in owners.items() if fnmatch.fnmatch(page, pattern)), "unassigned")


def _uncertainty(change: dict, term: str, passage: str, kind: str) -> str:
    notes = []
    if term != change.get("old"):
        notes.append(f"matched alias '{term}'")
    if kind == "watch":
        notes.append("change is not released yet; confirm before editing")
    if not change.get("new") and kind == "rewrite":
        notes.append("feature removed; owner must draft the replacement passage")
    if len(_term_pattern(term).findall(passage)) > 1:
        notes.append("phrase appears more than once in the passage")
    return "; ".join(notes) or "exact match of the released change"


def _finding(release: dict, change: dict, page: str, heading: str, passage: str, owners: dict) -> dict | None:
    kind = KIND_BY_STATUS.get(str(release.get("status", "")).lower())
    if kind is None:
        return None
    terms = [t for t in [change.get("old"), *change.get("match", [])] if t]
    term = next((t for t in terms if _term_pattern(t).search(passage)), None)
    if term is None:
        return None
    new = change.get("new")
    after = _term_pattern(term).sub(lambda _m: new, passage) if kind == "rewrite" and new else None
    return {
        "kind": kind,
        "release": release.get("id", ""),
        "status": release.get("status", ""),
        "date": release.get("date", ""),
        "change": change.get("id", ""),
        "summary": change.get("summary", ""),
        "page": page,
        "heading": heading,
        "before": passage,
        "after": after,
        "evidence": release.get("source", ""),
        "owner": _owner(page, owners),
        "uncertainty": _uncertainty(change, term, passage, kind),
    }


def _fingerprint(f: dict) -> str:
    key = "\x1f".join([f["change"], f["status"], f["page"], f["heading"], f["before"]])
    return hashlib.sha256(key.encode("utf-8")).hexdigest()


def audit(releases: dict, help_dir: Path, owners: dict | None = None, state_path: Path | None = None) -> dict:
    owners = owners or {}
    findings = []
    blocks = help_blocks(help_dir)
    for page, heading, passage in blocks:
        for release in releases.get("releases", []):
            for change in release.get("changes", []):
                finding = _finding(release, change, page, heading, passage, owners)
                if finding:
                    findings.append(finding)
    current = {_fingerprint(f): f for f in findings}
    seen: set[str] = set()
    if state_path and state_path.exists():
        seen = set(json.loads(state_path.read_text(encoding="utf-8")).get("fingerprints", []))
    fresh = [f for fp, f in current.items() if fp not in seen]
    if state_path:
        state_path.write_text(json.dumps({"fingerprints": sorted(current)}, indent=2) + "\n", encoding="utf-8")
    return {
        "findings": fresh,
        "suppressed": len(current) - len(fresh),
        "resolved": len(seen - set(current)),
        "pages_scanned": len({page for page, _, _ in blocks}),
    }


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------


def render_markdown(report: dict) -> str:
    out = [
        "# Documentation drift review",
        "",
        f"{report['pages_scanned']} pages scanned · {len(report['findings'])} new or changed findings · "
        f"{report['suppressed']} unchanged since the last run (suppressed) · {report['resolved']} resolved.",
        "Nothing was edited or published. Each finding needs its owner's review.",
    ]
    for f in report["findings"]:
        label = "Rewrite proposal" if f["kind"] == "rewrite" else "Watch item (not released, no rewrite)"
        out += [
            "",
            f"## {f['page']} — {f['heading'] or '(no heading)'}",
            f"{label} · change `{f['change']}` ({f['summary']}) · release {f['release']} {f['status']} {f['date']}",
            f"- Evidence: {f['evidence'] or 'none recorded'}",
            f"- Owner: {f['owner']}",
            f"- Uncertainty: {f['uncertainty']}",
            f"- Before: {f['before']}",
            f"- After: {f['after'] if f['after'] is not None else '(none proposed)'}",
        ]
    return "\n".join(out) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--releases", required=True, type=Path)
    parser.add_argument("--help-dir", required=True, type=Path)
    parser.add_argument("--owners", type=Path, help='JSON {"glob": "owner"}')
    parser.add_argument("--state", type=Path, help="fingerprint file for rerun suppression")
    parser.add_argument("--format", choices=("md", "json"), default="md")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
    owners = json.loads(args.owners.read_text(encoding="utf-8")) if args.owners else {}
    report = audit(json.loads(args.releases.read_text(encoding="utf-8")), args.help_dir, owners, args.state)
    text = render_markdown(report) if args.format == "md" else json.dumps(report, indent=2) + "\n"
    if args.out:
        args.out.write_text(text, encoding="utf-8")
    else:
        sys.stdout.write(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
