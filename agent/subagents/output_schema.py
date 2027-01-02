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

from utils.json_schema import schema_validator_class

logger = logging.getLogger(__name__)

_JSON_DECODER = json.JSONDecoder()
_FLAT_OBJECT = re.compile(r"\{.*?\}", re.DOTALL)
_OPENER = re.compile(r"[{\[]")
# A bracketed aside in prose that has closed: ``{x}``, ``{see: above}``, ``[INFO]``. Quotes, nesting or a
# line break mean it may be a real container that failed to parse, which is never stepped over.
_PROSE_GROUP = re.compile(r"""\{[^{}\[\]"'\n]*\}|\[[^{}\[\]"'\n]*\]""")
_JSON_START = re.compile(r"""[{\[]\s*["{\[]""")
_ARRAY_END = re.compile(r"\s*,?\s*\]")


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
        # Nothing resolves a reference then either, so the check below has nothing to protect.
        logger.debug("jsonschema unavailable; skipping output_schema meta-validation")
        return raw, None
    except Exception as exc:
        return None, f"output_schema is not a valid JSON Schema: {exc}"
    from tools.deferral import _schema_has_external_ref
    if _schema_has_external_ref(raw):
        return None, ('output_schema must be self-contained: every "$ref"/"$dynamicRef" has to resolve '
                      'inside it. Put shared definitions under "$defs" and reference them as '
                      '"#/$defs/<name>".')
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


def cut_from_array(source: str, start: int, end: int) -> bool:
    """Whether ``source[start:end]`` opens an array that goes on, or was cut off: one of several answers."""
    return source[:start].rstrip().endswith("[") and not _ARRAY_END.match(source, end)


def sole_json_value(source: str, openers: str = "{[") -> Optional[str]:
    """The one complete top-level JSON value in a reply that also has prose, or ``None``.

    For replies a caller's own bracket slice could not parse. ``openers`` is the kind wanted (``"{"`` for
    an object). A value inside another container is never returned: a container of the other kind is
    stepped over whole, and one that does not parse ends the search. Two candidates are refused, because
    taking the first would drop the rest. An empty ``{}``/``[]`` counts only when nothing else is there.
    """
    found: list[tuple[bool, str]] = []
    position = 0
    while opener := _OPENER.search(source, position):
        start = opener.start()
        try:
            value, position = _JSON_DECODER.raw_decode(source, start)
        except (ValueError, RecursionError):
            if aside := _PROSE_GROUP.match(source, start):
                position = aside.end()
                continue
            if not found or _JSON_START.match(source, start):
                return None
            break
        if source[start] in openers:
            found.append((bool(value), source[start:position]))
        elif any(isinstance(item, (dict, list)) for item in (value.values() if isinstance(value, dict) else value)):
            return None
    spans = [span for filled, span in found if filled] or [span for _, span in found]
    return spans[0] if len(spans) == 1 else None


def first_json_object(source: str) -> Optional[dict[str, Any]]:
    """The first ``{...}`` in a reply with prose, for the goal judge. The regex stops at the first ``}``,
    so a verdict that holds a nested object is found by ``sole_json_value``."""
    match = _FLAT_OBJECT.search(source)
    data = None
    if match and not cut_from_array(source, *match.span()):
        try:
            data = json.loads(match.group(0))
        except ValueError:
            pass
    if not data and (span := sole_json_value(source, openers="{")):
        data = json.loads(span)
    return data


def extract_json_candidate(text: str, openers: str = "{[") -> str:
    """Keep complete JSON values, or strip fences and prose around a container.

    For prose, ``openers`` is the kind the schema asks for. A value of the other kind is returned
    only when there is no such answer.
    """
    raw = (text or "").strip()
    if raw.startswith("```"):
        raw = raw.split("\n", 1)[-1]
        if raw.rstrip().endswith("```"):
            raw = raw.rstrip()[: -3]
        raw = raw.strip()
        if raw.lower().startswith("json\n"):
            raw = raw.split("\n", 1)[1]
    # Brackets inside a complete JSON string belong to its value, not a nested answer.
    try:
        json.loads(raw)
        return raw
    except ValueError:
        pass
    # Try each bracket kind's outermost span, earliest opener first, and keep the first that parses:
    # checking "{" before "[" unconditionally sliced a fenced array down to its first..last object and
    # rejected every valid array answer.
    spans = []
    for opener, closer in (("{", "}"), ("[", "]")):
        start, end = raw.find(opener), raw.rfind(closer)
        if start >= 0 and end > start:
            spans.append((start, raw[start : end + 1]))
    outermost = None
    for start, candidate in sorted(spans):
        try:
            json.loads(candidate)
        except ValueError:
            continue
        if cut_from_array(raw, start, start + len(candidate)):
            return sole_json_value(raw, openers) or raw
        outermost = candidate
        break
    if outermost is not None and outermost[0] in openers:
        return outermost
    # Prose with its own brackets around the answer, or a leading citation such as ``[1]``.
    return sole_json_value(raw, openers) or outermost or (spans[0][1] if spans else raw)


def check_output(text: str, schema: dict[str, Any]) -> tuple[bool, list[str], bool]:
    """``(valid, errors, correctable)``. ``correctable`` is False when the schema itself could not be
    applied: the child cannot repair that, so a retry could only replace its finished answer."""
    openers = {"object": "{", "array": "["}.get(str(schema.get("type")), "{[")
    candidate = extract_json_candidate(text or "", openers)
    if not candidate.strip():
        return False, ["Response was empty — expected a JSON object matching the schema."], True
    try:
        parsed = json.loads(candidate)
    except (ValueError, TypeError) as exc:
        return False, [f"Response is not valid JSON: {exc}"], True
    try:
        validator_class = schema_validator_class(schema)
        from referencing import Registry  # type: ignore[import-untyped]
        from referencing.exceptions import Unresolvable  # type: ignore[import-untyped]
    except ImportError:
        logger.debug("jsonschema/referencing unavailable; accepting parsed JSON without validation")
        return True, [], True
    # Without an explicit registry jsonschema fetches any non-local ref with urllib
    # (http(s), file://); an empty one only resolves refs inside the schema.
    validator = validator_class(schema, registry=Registry())
    # A broken schema (dangling ref, ref to a non-schema value) must not raise: the caller would
    # replace the child's finished answer with an error entry. Name the ref, not str(exc):
    # referencing's message embeds the whole schema, which must not be pasted into the result entry.
    try:
        errors = sorted(validator.iter_errors(parsed), key=lambda e: list(e.absolute_path))
    except Unresolvable as exc:
        return False, [f"output_schema has an unresolvable reference: {str(exc.ref)[:200]}"], False
    except Exception as exc:  # health: allow BLE001 -- any failure here is the model-written schema's
        logger.warning("output_schema could not be applied to a child's answer", exc_info=True)
        return False, [f"output_schema could not be applied: {type(exc).__name__}: {str(exc)[:200]}"], False
    rendered = [  # bound error volume for the retry prompt
        "$" + "".join(f"[{p}]" if isinstance(p, int) else f".{p}" for p in err.absolute_path) + f": {err.message}"
        for err in errors[:10]]
    return not rendered, rendered, True


def validate_output(text: str, schema: dict[str, Any]) -> tuple[bool, list[str]]:
    """``(True, [])`` or ``(False, errors)`` with strings suitable for the retry turn."""
    valid, errors, _correctable = check_output(text, schema)
    return valid, errors


def build_retry_message(errors: list[str]) -> str:
    """Single bounded retry turn: errors verbatim. The caller appends the contract itself, because a
    compaction of a long first turn can leave the original one only in a summary."""
    error_block = "\n".join(f"- {e}" for e in errors)
    return ("Your previous final response was rejected by the output contract "
            "validator. Validation errors:\n" f"{error_block}\n\n"
            "Reply with ONLY the corrected JSON object matching the OUTPUT "
            "CONTRACT schema from your task context. No prose, no explanations.")
