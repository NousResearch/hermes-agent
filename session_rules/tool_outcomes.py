"""Stored tool-result shapes that say a call did not finish: an interrupt or timeout marker the executor
wrote into the output, a cancelled, interrupted or timed-out status, an effect the executor or tool
recorded as unknown, a question whose wait ended unanswered, or a result cut short with the rest unsaved.

Standard library only.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from typing import Any

# Every executor ends the killed run's ``output`` with a bracketed marker line: "[Command
# interrupted]" (terminal_backends/, exit 130), "[Command interrupted - Modal ...]"
# (managed_modal.py, exit 130), "[execution interrupted ...]" (execute_code: exit 130 from a remote
# sandbox, exit -1 from the local session kernel).
_INTERRUPT_MARKER_LINE = re.compile(r"^\[(?:command|execution) interrupted\b[^\n]*\]\s*$", re.IGNORECASE)
# agent/tool_executor.py writes a skipped or abandoned call as "[Tool execution cancelled — ...]" or
# "[Tool execution skipped — ...]" and a mid-tool KeyboardInterrupt as a JSON envelope with ``status``
# "cancelled"; execute_code (code_execution_tool.py, code_kernel.py) writes "interrupted" and "timeout"
# in the same field.
_NOT_EXECUTED_LINE_PREFIXES = ("[Tool execution cancelled", "[Tool execution skipped")
_UNFINISHED_STATUSES = frozenset({"cancelled", "interrupted", "timeout"})
# A terminal run killed by its own deadline ends on "[Command timed out after Ns]"
# (terminal_backends/, exit 124); the other terminal timeout paths and timeout(1) also exit 124.
_TIMEOUT_MARKER_LINE = re.compile(r"^\[command timed out after\b[^\n]*\]\s*$", re.IGNORECASE)
_TIMEOUT_EXIT_CODE = 124
_DECODER = json.JSONDecoder()
# tools/results.py writes a spilled result as "<persisted-output>", a header, then "Preview (first N
# chars):" and the preview, which opens with the JSON kept verbatim, a "<tool-result-metadata>" block
# holding the envelope's scalar keys, or the result's own text (a non-JSON result or an MCP envelope's
# unwrapped ``result``).
_PERSISTED_OUTPUT_TAG = "<persisted-output>"
_PERSISTED_OUTPUT_CLOSING_TAG = "\n</persisted-output>"
_SPILL_PREVIEW_LINE = re.compile(r"^Preview \(first (\d+) chars\):\n", re.MULTILINE)
_SPILL_METADATA_TAG = "<tool-result-metadata>\n"
# tools/results.py's inline fallback for a failed spill save: the result was cut and nothing kept the rest,
# so whatever the cut dropped (a closing brace, a status, the last line) cannot be read.
_UNSAVED_TRUNCATION_SUFFIX = " chars. Full output could not be saved to sandbox.]"
# A write whose acknowledgement was lost: MCP marks a session expiry or an in-flight child exit with
# ``outcome_uncertain`` (tools/mcp/handlers.py); computer use reports these codes (cua_backend_session.py).
# Tuples, not sets: ``code`` and ``outcome`` come from arbitrary JSON (a log line can read {"code": []}), and a
# set lookup hashes the value, so a list or object would raise instead of not matching.
_UNKNOWN_OUTCOME_CODES = ("timeout_outcome_unknown", "transport_outcome_unknown")
# clarify_tool.py writes how the wait ended in ``outcome``; these two ended with no answer.
_UNANSWERED_CLARIFY_OUTCOMES = ("cancelled", "timed_out")
# The MCP call loop's own timeout, interrupt and teardown leave only an ``error`` string
# (tools/mcp/handlers.py ``_dispatch`` and ``_track_inflight_rpc``, tools/mcp/errors.py).
_MCP_INTERRUPTED_ERROR = "MCP call interrupted: user sent a new message"
_MCP_TIMEOUT_ERROR_PREFIX = "MCP call failed: TimeoutError:"
_MCP_TEARDOWN_ERROR = re.compile(r"^MCP call failed: RuntimeError: MCP .+ was aborted by a .+ teardown;")


def is_interrupted_tool_result(content: Any) -> bool:
    """True only when the result has the executor's interrupt SHAPE: the marker is the last
    line of the output (JSON envelope with a non-zero exit code, or a bare text result). A
    marker quoted inside successful output — a grep hit, a doc example — is ordinary data;
    this runs on every live request, so a false positive rewrites real tool output."""
    if not isinstance(content, str):
        return False
    output = content
    if content.lstrip().startswith("{"):
        try:
            envelope = json.loads(content)
        except ValueError:
            return False
        if not isinstance(envelope, dict) or envelope.get("exit_code") in (0, None):
            return False
        output = envelope.get("output")
        if not isinstance(output, str):
            return False
    last_line = output.rstrip().rsplit("\n", 1)[-1]
    return _INTERRUPT_MARKER_LINE.match(last_line) is not None


def _leading_envelope(text: str) -> dict | None:
    """The JSON object *text* opens with, also when the executor appended text after it (subdirectory
    hints, a guardrail notice) or its writer spread it over several lines."""
    stripped = text.lstrip()
    if not stripped.startswith("{"):
        return None
    try:
        envelope, _ = _DECODER.raw_decode(stripped)
    except ValueError:
        return None
    return envelope if isinstance(envelope, dict) else None


def _is_marker_line(line: str) -> bool:
    return (line.startswith(_NOT_EXECUTED_LINE_PREFIXES) or _INTERRUPT_MARKER_LINE.match(line) is not None
            or _TIMEOUT_MARKER_LINE.match(line) is not None)


def _is_unfinished_mcp_error(error: Any) -> bool:
    return isinstance(error, str) and (error == _MCP_INTERRUPTED_ERROR or error.startswith(_MCP_TIMEOUT_ERROR_PREFIX)
                                       or _MCP_TEARDOWN_ERROR.match(error) is not None)


def _is_unfinished_envelope(envelope: Mapping[str, Any]) -> bool:
    if (envelope.get("outcome_uncertain") is True or _is_unfinished_mcp_error(envelope.get("error"))
            or envelope.get("code") in _UNKNOWN_OUTCOME_CODES
            or envelope.get("outcome") in _UNANSWERED_CLARIFY_OUTCOMES):
        return True
    status, exit_code, output = envelope.get("status"), envelope.get("exit_code"), envelope.get("output")
    if (isinstance(status, str) and status in _UNFINISHED_STATUSES) or exit_code == _TIMEOUT_EXIT_CODE:
        return True
    if exit_code in (0, None) or not isinstance(output, str):
        return False
    return _is_marker_line(output.rstrip().rsplit("\n", 1)[-1].strip())


def _is_head_only_cut(body: str, preview_chars: int) -> bool:
    # The header counts the preview itself, a command's own trailing "..." included; the writer appends its
    # cut suffix after that count, so only a cut preview is longer than the header says (or has no end tag).
    return body.rfind(_PERSISTED_OUTPUT_CLOSING_TAG) != preview_chars


def _is_unfinished_spill(text: str) -> bool:
    """True when a spilled-result preview opens with an envelope that is unfinished or cut short. The
    preview is cut to a fixed size, so a JSON result kept verbatim or a metadata block longer than the
    preview loses its closing brace, and the status or exit code it held cannot be read. A failed
    command whose output the preview cuts head-only has lost the last line, where an interrupt or
    timeout marker would stand."""
    tag = text.find(_PERSISTED_OUTPUT_TAG)
    preview = _SPILL_PREVIEW_LINE.search(text, tag) if tag >= 0 else None
    if preview is None:
        return False
    body = text[preview.end():]
    if body.startswith(_SPILL_METADATA_TAG):
        envelope = _leading_envelope(body[len(_SPILL_METADATA_TAG):])
        if envelope is None or _is_unfinished_envelope(envelope):
            return True
        return ("text_field" in envelope and envelope.get("exit_code") not in (0, None)
                and _is_head_only_cut(body, int(preview.group(1))))
    if not body.startswith("{"):
        return False
    envelope = _leading_envelope(body)
    return envelope is None or _is_unfinished_envelope(envelope)


def _is_unfinished_text(text: str) -> bool:
    envelope = _leading_envelope(text)
    if (envelope is not None and _is_unfinished_envelope(envelope)) or _is_unfinished_spill(text):
        return True
    offset = 0
    for raw_line in text.splitlines(keepends=True):
        start, offset = offset, offset + len(raw_line)
        line = raw_line.strip()
        if _is_marker_line(line) or line.endswith(_UNSAVED_TRUNCATION_SUFFIX):
            return True
        # A spilled result keeps the envelope's status and exit code in an indented metadata block whose
        # "{" stands on its own line, so that object is decoded from the text onward, not from the line.
        envelope = _leading_envelope(text[start:] if line == "{" else line)
        if envelope is not None and _is_unfinished_envelope(envelope):
            return True
    return False


# agent/context_compressor.py's one-line stubs for a refused terminal call.
_REFUSED_STUB = re.compile(r"^\[terminal\] (?:did not run `|(?!ran `).*(?:BLOCKED, not run|awaiting the user's approval, not run))")


def is_refused_tool_result(message: Mapping[str, Any]) -> bool:
    """True when a stored ``terminal`` row says its command never started: the executor skipped or blocked the
    call (``effect_disposition`` "none"), the user denied it, or a command guard refused it."""
    if message.get("effect_disposition") == "none":
        return True
    content = message.get("content")
    if not isinstance(content, str):
        return False
    envelope = _leading_envelope(content)
    if envelope is None:
        return _REFUSED_STUB.match(content) is not None
    if envelope.get("executed") is False:
        return True
    # Some guards answer with status "error", so their "Blocked: ..." text counts too; a run has output or its own exit.
    return not envelope.get("output") and envelope.get("exit_code") in (-1, 1) and (
        envelope.get("status") in ("blocked", "pending_approval")
        or str(envelope.get("error") or "").lower().startswith("blocked"))


def is_unfinished_tool_result(message: Mapping[str, Any]) -> bool:
    """True when a stored ``tool`` row does not prove its call finished.

    The result may open with a JSON envelope the executor appended text to, so the leading object is
    read on its own. Lines are also scanned one by one, so a marker or envelope inside an untrusted-data
    wrapper or a spilled-result preview still counts, and so does a spilled preview whose leading
    envelope is cut short. A tool output that quotes such a line also
    counts: callers use this to refuse, so a false positive costs a pause, never a repeated action. Content
    that is neither text nor a list of parts (None, a raw mapping) proves nothing and counts too."""
    if message.get("effect_disposition") == "unknown":
        return True
    content = message.get("content")
    if isinstance(content, str):
        texts = [content]
    elif isinstance(content, list):
        texts = [part.get("text") for part in content if isinstance(part, Mapping) and part.get("type") == "text"]
    else:
        return True
    return any(_is_unfinished_text(text) for text in texts if isinstance(text, str))
