"""Read outcomes from tool results without interpreting unrelated trailing text as a host notice."""
import json
from typing import Any


def _json_dict(text: Any) -> dict:
    """Parse ``text`` as a JSON object; ``{}`` for empty, invalid, or non-object input."""
    try:
        parsed = json.loads(text) if text else {}
    except (json.JSONDecodeError, TypeError):
        return {}
    return parsed if isinstance(parsed, dict) else {}


def _result_dict(content: str) -> dict:
    """Read a result followed by failure guidance, not arbitrary bracketed text."""
    body, marker, note = content.partition("\n\n[Tool loop ")
    if marker and note.endswith("]") and note.startswith((
        "warning: repeated_exact_failure_warning; count=",
        "warning: same_tool_failure_warning; count=",
        "hard stop: same_tool_failure_halt; count=",
    )):
        return _json_dict(body)
    return _json_dict(content)


def _failure_suffix(reason: Any, label: str = "FAILED") -> str:
    """`` FAILED: <reason>`` on one line, or `` FAILED`` when the payload carries no message."""
    preview = " ".join(str(reason).split())[:80] if reason else ""
    return f" {label}: {preview}" if preview else f" {label}"


def _result_failure_suffix(content: str) -> str:
    """`` FAILED: <error>`` for any tool payload with a top-level ``error`` / ``success: false``, else ``""``.
    Without the outcome in the stub a failed call compresses into the same line as a success and the
    post-compaction agent reports the success or chases the stub text as the error (#112710,
    #131244). Bounded to one line so the stub stays a stub. A payload read from under an appended note
    is marked without its text, which may be an external tool's."""
    if payload := _json_dict(content):
        return _payload_failure_suffix(payload)
    return _failure_suffix(None) if _payload_failure_suffix(_result_dict(content)) else ""


def _payload_failure_suffix(payload: dict) -> str:
    """``_result_failure_suffix`` for an already-parsed payload."""
    error = payload.get("error")
    if not error and payload.get("success") is not False:
        return ""
    return _failure_suffix(error)
