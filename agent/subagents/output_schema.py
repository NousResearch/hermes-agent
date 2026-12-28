"""Structured-output schema helpers for delegate_task.

Optional per-task ``output_schema`` (a JSON Schema object): the child gets an
OUTPUT CONTRACT block appended to its context, the parent validates the final
answer with jsonschema, and on failure sends exactly ONE bounded retry turn
carrying the validation errors verbatim (more retries make frontier models
drop fields that were right the first time; the schema is never re-pasted).
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

# One shared decoder: ``raw_decode`` stops at the end of the first complete JSON value, which is
# what bounds a candidate span (see ``extract_json_candidate``).
_JSON_DECODER = json.JSONDecoder()
# Cap on opener positions probed per answer, so a bracket-dense blob (diff, stack trace, base64
# chunk) cannot turn candidate extraction into a quadratic scan.
_MAX_JSON_SCAN_ATTEMPTS = 256
# An opener that begins a JSON object, unlike a stray prose brace (``{x}``).
_JSON_OBJECT_START = re.compile(r'\{\s*"')


def coerce_output_schema(raw: Any) -> tuple[Optional[dict[str, Any]], Optional[str]]:
    """``(schema, None)`` when usable, ``(None, error)`` when not; ``None`` input
    passes through as ``(None, None)`` (no schema requested)."""
    if raw is None:
        return None, None
    if isinstance(raw, str):
        # Models sometimes double-encode the schema as a JSON string.
        try:
            raw = json.loads(raw)
        except (ValueError, TypeError):
            return None, "output_schema must be a JSON Schema object, got a non-JSON string."
        if not isinstance(raw, dict):
            return None, "output_schema must be a JSON Schema object."
    if not isinstance(raw, dict):
        return None, f"output_schema must be a JSON Schema object, got {type(raw).__name__}."
    try:
        from jsonschema.validators import validator_for  # type: ignore[import-untyped]
        validator_for(raw).check_schema(raw)
    except ImportError:
        # Degrade to accepting the dict as-is so delegation still works without jsonschema.
        logger.debug("jsonschema unavailable; skipping output_schema meta-validation")
    except Exception as exc:
        return None, f"output_schema is not a valid JSON Schema: {exc}"
    return raw, None


def append_output_contract(context: Optional[str], schema: dict[str, Any]) -> str:
    """Append the explicit output contract block to a child's context."""
    try:
        schema_text = json.dumps(schema, indent=2, ensure_ascii=False)
    except (TypeError, ValueError):
        schema_text = str(schema)
    block = ("OUTPUT CONTRACT (machine-validated):\n"
             "Your FINAL response must be ONLY the JSON value that validates against this JSON "
             "Schema — no prose before or after it, no code fence, no explanation. Anything else "
             "costs a correction turn and, if it fails again, is handed to the caller unvalidated.\n"
             f"{schema_text}")
    base = (context or "").rstrip()
    return f"{base}\n\n{block}" if base else block


def first_json_value_span(source: str, openers: str = "{[") -> Optional[str]:
    """Outermost JSON value starting at the earliest opener that decodes, or ``None``.

    ``openers`` narrows which brackets start a candidate (``"{"`` for callers that need an object).
    Shared by the goal judge and Kanban specify parsers, whose first-``{``/last-``}`` slicing broke
    on trailing prose with braces (and, for the judge's non-greedy regex, on any nested object).

    Every ``{``/``[`` is tried in document order with ``JSONDecoder.raw_decode``, which stops at
    the END of the first complete value. A ``{"`` that does not decode is a broken or cut-off answer,
    so the search stops there: the complete objects inside it are only parts of it. Attempts are capped
    so a bracket-dense blob (a diff, a stack trace) cannot turn validation into a quadratic scan.
    """
    attempts = 0
    for index, char in enumerate(source):
        if char not in openers:
            continue
        attempts += 1
        if attempts > _MAX_JSON_SCAN_ATTEMPTS:
            return None
        try:
            _value, end = _JSON_DECODER.raw_decode(source, index)
        except (ValueError, RecursionError):
            if _JSON_OBJECT_START.match(source, index):
                return None
            continue
        return source[index:end]
    return None


def extract_json_candidate(text: str) -> str:
    """The first ``{...}``/``[...]`` span of ``text`` that decodes as one complete JSON value.

    Fences are stripped first. The span ends where ``raw_decode`` ends the first complete value,
    NOT at the last closer in the text: slicing to the last closer swallowed any prose after the
    payload that itself contained a brace — the child loop's file-mutation-verifier footer is one
    — so a correct answer came back as "Response is not valid JSON: Extra data: line 2 column 1"
    and burned the one bounded retry.
    """
    raw = (text or "").strip()
    if raw.startswith("```"):
        raw = raw.split("\n", 1)[-1]
        if raw.rstrip().endswith("```"):
            raw = raw.rstrip()[: -3]
        raw = raw.strip()
        if raw.lower().startswith("json\n"):
            raw = raw.split("\n", 1)[1]
    span = first_json_value_span(raw)
    if span is not None:
        return span
    # Nothing decodes whole: hand the retry prompt the earliest-opening bracket slice, so the
    # parse error it reports points at the payload rather than at trailing prose.
    spans = []
    for opener, closer in (("{", "}"), ("[", "]")):
        start, end = raw.find(opener), raw.rfind(closer)
        if start >= 0 and end > start:
            spans.append((start, raw[start : end + 1]))
    return sorted(spans)[0][1] if spans else raw


def validate_output(text: str, schema: dict[str, Any]) -> tuple[bool, list[str]]:
    """``(True, [])`` or ``(False, errors)`` with strings suitable for the retry turn."""
    candidate = extract_json_candidate(text or "")
    if not candidate.strip():
        return False, ["Response was empty — expected a JSON object matching the schema."]
    try:
        parsed = json.loads(candidate)
    except (ValueError, TypeError) as exc:
        return False, [f"Response is not valid JSON: {exc}"]
    try:
        from jsonschema.validators import validator_for  # type: ignore[import-untyped]
    except ImportError:
        logger.debug("jsonschema unavailable; accepting parsed JSON without validation")
        return True, []
    validator = validator_for(schema)(schema)
    errors = sorted(validator.iter_errors(parsed), key=lambda e: list(e.absolute_path))
    rendered = [  # bound error volume for the retry prompt
        "$" + "".join(f"[{p}]" if isinstance(p, int) else f".{p}" for p in err.absolute_path) + f": {err.message}"
        for err in errors[:10]]
    return not rendered, rendered


def build_retry_message(errors: list[str]) -> str:
    """Single bounded retry turn: errors verbatim. The caller appends the contract itself, because a
    compaction of a long first turn can leave the original one only in a summary."""
    error_block = "\n".join(f"- {e}" for e in errors)
    return ("Your previous final response was rejected by the output contract "
            "validator. Validation errors:\n" f"{error_block}\n\n"
            "Reply with ONLY the corrected JSON object matching the OUTPUT "
            "CONTRACT schema from your task context. No prose, no explanations.")
