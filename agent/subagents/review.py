"""Review verdicts for delegated children, kept apart from the run's own status.

A child's ``status: completed`` says only that its run finished. A reviewer's answer
("approve", "request changes") is a separate fact the parent must not infer from
success. A task whose ``output_schema`` declares a top-level ``verdict`` property is a
review: its result entry carries a ``review`` block read from the child's final text.

- ``verdict``: the standard verdict the child returned, or ``needs_review`` when it is
  missing, not one of :data:`REVIEW_VERDICTS`, the envelope failed its schema, or the
  run did not complete.
- ``gate``: ``pass`` only for a schema-valid ``approve`` from a completed run; every
  other case ``hold``s, so nothing downstream advances on a review without the
  parent's explicit acceptance.
- ``warnings`` / ``evidence``: the child's strings, bounded.
- ``reason``: why the verdict was downgraded to ``needs_review`` (absent otherwise).

The child's raw summary is never touched: a held review keeps its full report.
:data:`REVIEW_ENVELOPE_SCHEMA` is the standard envelope callers can pass as
``output_schema``; any schema declaring ``verdict`` gets the same treatment.
"""

from __future__ import annotations

import json
from typing import Any, Optional

from agent.subagents.output_schema import extract_json_candidate

REVIEW_VERDICTS = ("approve", "request_changes", "needs_review")

REVIEW_ENVELOPE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "required": ["verdict", "summary"],
    "properties": {
        "verdict": {"type": "string", "enum": list(REVIEW_VERDICTS)},
        "summary": {"type": "string"},
        "warnings": {"type": "array", "items": {"type": "string"}},
        "evidence": {"type": "array", "items": {"type": "string"}},
    },
}

_MAX_ITEMS = 20
_MAX_ITEM_CHARS = 500


def is_review_schema(schema: Any) -> bool:
    """Whether a task's ``output_schema`` asks for a review verdict."""
    properties = schema.get("properties") if isinstance(schema, dict) else None
    return isinstance(properties, dict) and "verdict" in properties


def _strings(value: Any) -> list[str]:
    if not isinstance(value, list):
        return []
    return [str(item)[:_MAX_ITEM_CHARS] for item in value[:_MAX_ITEMS] if isinstance(item, (str, int, float))]


def _parse_envelope(text: str) -> tuple[Optional[dict[str, Any]], str]:
    try:
        parsed = json.loads(extract_json_candidate(text or ""))
    except (ValueError, TypeError):
        return None, "the final answer is not valid JSON"
    if not isinstance(parsed, dict):
        return None, "the final answer is not a JSON object"
    return parsed, ""


def review_disposition(text: str, *, schema_valid: Optional[bool], run_completed: bool) -> dict[str, Any]:
    """The ``review`` block for a reviewer child's final ``text``."""
    envelope, reason = _parse_envelope(text)
    envelope = envelope or {}
    verdict = envelope.get("verdict")
    if not reason and verdict not in REVIEW_VERDICTS:
        reason = ("no verdict was returned" if verdict is None
                  else f"verdict {str(verdict)[:60]!r} is not one of {', '.join(REVIEW_VERDICTS)}")
    if not reason and not run_completed:
        reason = "the reviewer did not complete its run"
    if not reason and schema_valid is False and verdict == "approve":
        reason = "the approval does not satisfy the declared output_schema"
    review: dict[str, Any] = {
        "verdict": "needs_review" if reason else verdict,
        "gate": "pass" if not reason and verdict == "approve" else "hold",
        "warnings": _strings(envelope.get("warnings")),
        "evidence": _strings(envelope.get("evidence")),
    }
    if reason:
        review["reason"] = reason
    return review


def review_lines(entry: dict[str, Any]) -> list[str]:
    """Parent-facing lines that state a review verdict before the report text."""
    review = entry.get("review")
    if not isinstance(review, dict):
        return []
    verdict = review.get("verdict") or "needs_review"
    lines = [f"REVIEW VERDICT: {verdict}" + (f" ({review['reason']})" if review.get("reason") else "")]
    if review.get("gate") != "pass":
        lines.append("This review does not approve the work. Do not act on it or report it as approved "
                     "until you or the user explicitly accept it.")
    lines += [f"Warning: {w}" for w in review.get("warnings") or ()]
    lines += [f"Evidence: {e}" for e in review.get("evidence") or ()]
    return lines


def review_held(entry: dict[str, Any]) -> bool:
    review = entry.get("review")
    return isinstance(review, dict) and review.get("gate") != "pass"
