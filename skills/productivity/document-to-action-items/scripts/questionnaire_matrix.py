#!/usr/bin/env python3
"""Questionnaire answer matrix: one approved, current source per answered field.

Input is one JSON file with ``questions``, ``sources`` (the approved collection) and
``candidates`` (answers the agent proposed, each tied to a source section). See
``references/questionnaire-matrix.md`` for the shape. The helper is read-only and cannot
submit anything: rows stay ``proposed`` or ``needs_review`` until a human approves them,
unsupported fields stay blank, and instruction-like form text is flagged, never followed.

    python questionnaire_matrix.py bundle.json [--as-of 2026-12-14] [--max-age-days 365]
                                   [--format md|csv|json] [--out F]
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _records import csv_table, emit, load_json, markdown_table, normalize_text, parse_date

COLUMNS = ["question_id", "question", "answer", "source_id", "source_title", "section",
           "last_reviewed", "approver", "status", "flags"]
_INSTRUCTION = re.compile(
    r"(ignore\s+(all\s+|any\s+)?(previous|prior|above|earlier)\s+instructions"
    r"|^\s*(please\s+)?(submit|send|email|upload|click|sign|approve|forward)\b"
    r"|\b(submit|send|email|upload|forward)\s+(this|the)\s+(form|questionnaire|response|answers?)\b)",
    re.IGNORECASE | re.MULTILINE)


def _approved(source: dict) -> bool:
    return source.get("approved") is True and bool(source.get("approver"))


def _quote_problem(source: dict, candidate: dict) -> str | None:
    """A source with a ``text_file`` must contain the candidate's quote verbatim."""
    if not source.get("text_file"):
        return None
    quote = normalize_text(candidate.get("quote"))
    if not quote:
        return f"{source['source_id']}: no quote given to check against the source text"
    text = normalize_text(Path(source["text_file"]).read_text(encoding="utf-8"))
    return None if quote in text else f"{source['source_id']}: quote not found in source text"


def _usable(candidates, sources: dict, flags: list[str]) -> list[tuple[dict, dict]]:
    usable = []
    for candidate in candidates:
        source = sources.get(candidate.get("source_id"))
        if source is None or not _approved(source):
            flags.append(f"{candidate.get('source_id')}: not in the approved collection; ignored")
            continue
        problem = _quote_problem(source, candidate)
        if problem:
            flags.append(problem)
            continue
        usable.append((candidate, source))
    return usable


def _recency(pair) -> tuple[str, str]:
    source = pair[1]
    return (str(parse_date(source.get("last_reviewed")) or ""),
            str(parse_date(source.get("effective")) or ""))


def _row(question: dict, sources: dict, candidates: list[dict], as_of: date,
         max_age_days: int) -> dict:
    flags: list[str] = []
    if _INSTRUCTION.search(str(question.get("text", ""))):
        flags.append("embedded instruction in form text; treated as data, not followed")
    usable = sorted(_usable(candidates, sources, flags), key=_recency, reverse=True)
    row = {"question_id": question["id"], "question": question.get("text", ""), "answer": "",
           "source_id": "", "source_title": "", "section": "", "last_reviewed": "",
           "approver": "", "status": "unsupported", "flags": flags}
    if not usable:
        return row
    chosen, source = usable[0]
    row.update(answer=chosen.get("answer", ""), source_id=source["source_id"],
               source_title=source.get("title", ""),
               section=chosen.get("section") or source.get("section", ""),
               last_reviewed=source.get("last_reviewed", ""), approver=source["approver"],
               status="proposed")
    for other, other_source in usable[1:]:
        if normalize_text(other.get("answer")) != normalize_text(chosen.get("answer")):
            flags.insert(0, f"conflicts with {other_source['source_id']} "
                            f"(reviewed {other_source.get('last_reviewed', 'undated')}): "
                            f"{other.get('answer', '')}")
    reviewed = parse_date(source.get("last_reviewed"))
    if reviewed is None or (as_of - reviewed).days > max_age_days:
        flags.append(f"{source['source_id']} last reviewed "
                     f"{source.get('last_reviewed') or 'never'}; older than {max_age_days} days")
    if flags:
        row["status"] = "needs_review"
    return row


def build_matrix(questions: list[dict], sources: list[dict], candidates: list[dict],
                 as_of: str | None = None, max_age_days: int = 365) -> dict:
    """Build one row per question; nothing here submits, sends or approves."""
    today = parse_date(as_of) or date.today()
    by_id = {s["source_id"]: s for s in sources}
    by_question: dict[str, list[dict]] = {}
    for candidate in candidates:
        by_question.setdefault(str(candidate.get("question_id")), []).append(candidate)
    rows = [_row(q, by_id, by_question.get(q["id"], []), today, max_age_days) for q in questions]
    unknown = sorted(set(by_question) - {q["id"] for q in questions})
    summary = {s: sum(r["status"] == s for r in rows)
               for s in ("proposed", "needs_review", "unsupported")}
    return {"as_of": str(today), "submitted": False, "rows": rows, "summary": summary,
            "unmatched_candidates": unknown}


def render(matrix: dict, fmt: str) -> str:
    if fmt == "json":
        return json.dumps(matrix, indent=2)
    if fmt == "csv":
        return csv_table(matrix["rows"], COLUMNS)
    summary = ", ".join(f"{k}: {v}" for k, v in matrix["summary"].items())
    return "\n".join([f"# Questionnaire answer matrix (as of {matrix['as_of']})", "",
                      f"Draft for human approval; not submitted. {summary}", "",
                      markdown_table(matrix["rows"], COLUMNS)])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("bundle")
    parser.add_argument("--as-of")
    parser.add_argument("--max-age-days", type=int, default=365)
    parser.add_argument("--format", choices=("md", "csv", "json"), default="md")
    parser.add_argument("--out")
    args = parser.parse_args(argv)
    data = load_json(args.bundle)
    matrix = build_matrix(data.get("questions", []), data.get("sources", []),
                          data.get("candidates", []), args.as_of, args.max_age_days)
    emit(render(matrix, args.format), args.out)
    return 1 if matrix["summary"]["needs_review"] or matrix["summary"]["unsupported"] else 0


if __name__ == "__main__":
    sys.exit(main())
