"""Why a successful cron run stayed quiet, recorded by the run that decided it (#158538).

The deciding code (monitor gate, script gate, empty script, the agent's silence reply) names the
reason on the job dict (``note_quiet``). When the run saves its output doc, ``stamp_output`` appends
one writer-owned trailer naming that run's execution id and reason code. ``hermes cron runs`` reads
the reason back only for a completed run whose ledger outcome is ``suppressed`` and whose id is
named by exactly one doc's trailer: no timestamp matching, no reading of script output, and
nothing new in the ledger. Docs written before this change, or ambiguous ones, show no reason.

The trailer goes on the LAST line, after the writer's response frame. A stamped run is a silent
one, which ``context_from`` already skips, so continuity reads exactly what it read before.
"""
from __future__ import annotations

import re
import unicodedata
from pathlib import Path
from typing import Optional

QUIET_REASONS = {
    "monitor_unchanged": "monitor source unchanged since the last check",
    "script_gate": "script gate returned wakeAgent=false",
    "script_empty": "script printed nothing",
    "agent_silent": "agent replied [SILENT]",
}
_QUIET_KEY = "_quiet_reason"
_TRAILER = "<!-- hermes-cron-run: {execution_id} quiet={code} -->"
_TRAILER_RE = re.compile(r"\n<!-- hermes-cron-run: ([0-9a-f]{8,64}) quiet=([a-z_]{1,32}) -->\r?\n\Z")
_TRAILER_TAIL_BYTES = 256
_NOTE_MAX_CHARS = 200
_MAX_FRAME_DIGITS = 9  # a real frame is a character count; more digits is a malformed doc


def note_quiet(job: dict, code: str) -> None:
    """Record, at the decision site, why this run will send nothing."""
    job[_QUIET_KEY] = code


def stamp_output(job: dict, output: str, *, success: bool) -> str:
    """*output* with the quiet trailer appended when this successful run decided to stay quiet.

    Always consumes the transient reason so it never outlives the run. A run with no execution
    id or no reason is returned byte-identical."""
    code = job.pop(_QUIET_KEY, None)
    execution_id = str(job.get("execution_id") or "")
    if not success or code not in QUIET_REASONS or not re.fullmatch(r"[0-9a-f]{8,64}", execution_id):
        return output
    body = output if output.endswith("\n") else output + "\n"
    return body + _TRAILER.format(execution_id=execution_id, code=code) + "\n"


def strip_quiet_trailer(doc: str) -> str:
    """*doc* as the run wrote it, for readers that show its text. Call before stripping whitespace."""
    return _TRAILER_RE.sub("\n", doc)


def _trailer(path: Path) -> Optional[tuple[str, str]]:
    try:
        with path.open("rb") as handle:
            size = handle.seek(0, 2)
            handle.seek(max(0, size - _TRAILER_TAIL_BYTES))
            tail = handle.read().decode("utf-8", errors="replace")
    except OSError:
        return None
    match = _TRAILER_RE.search(tail)
    return (match.group(1), match.group(2)) if match else None


def _framed_response(doc: str) -> Optional[str]:
    """The agent response inside a writer-framed run doc; None for any malformed frame."""
    from cron.scheduler_prompt import (
        _PROMPT_FRAME_RE, _PROMPT_HEADING, _PROMPT_SEPARATOR, _RESPONSE_FRAME_RE, _RESPONSE_TERMINATOR)

    prompt_frame = _PROMPT_FRAME_RE.search(doc)
    if prompt_frame is None or len(prompt_frame.group(1)) > _MAX_FRAME_DIGITS:
        return None
    if doc.find(_PROMPT_HEADING) != prompt_frame.end() - len(_PROMPT_HEADING):
        return None
    start = prompt_frame.end() + int(prompt_frame.group(1)) + len(_PROMPT_SEPARATOR)
    frame = _RESPONSE_FRAME_RE.match(doc, start)
    if frame is None or len(frame.group(1)) > _MAX_FRAME_DIGITS:
        return None
    tail = doc[frame.end():]
    if len(tail) != int(frame.group(1)) + len(_RESPONSE_TERMINATOR) or not tail.endswith(_RESPONSE_TERMINATOR):
        return None
    return tail[: -len(_RESPONSE_TERMINATOR)]


def _trim_invisible(text: str) -> str:
    """*text* without edge whitespace and format characters (zero-width space, BOM), which the
    delivery matcher ignores too. Tag characters stay: they close a flag emoji."""
    return text.strip("".join(ch for ch in set(text) if ch.isspace() or (
        unicodedata.category(ch) == "Cf" and not "\U000e0000" <= ch <= "\U000e007f")))


def _unwrap_whole(text: str) -> str:
    """*text* with its code wrapping peeled by the delivery lane's ``_strip_code_wrap``, but only
    when ONE fence or ONE inline span wraps all of it; a marker span followed by another span
    (backticked marker, then "see", then a backticked version) is two spans and stays as written."""
    from gateway.response_filters import _strip_code_wrap

    text = _trim_invisible(text)
    if text.startswith("```") and text.endswith("```") and len(text) >= 6:
        return _strip_code_wrap(text)
    run = len(text) - len(text.lstrip("`"))
    if run and len(text) > 2 * run and text.find("`" * run, run) == len(text) - run:
        return _strip_code_wrap(text)
    return text


def _marker_free_line(line: str) -> str:
    """*line* without a silence marker, judged by the delivery lane's canonical matcher."""
    from gateway import response_filters as rf

    stripped = _unwrap_whole(line)
    if rf.is_intentional_silence_response(stripped) or rf._is_damaged_silent_marker(line):
        return ""
    lead = rf._strip_leading_code_span(stripped)
    if rf._canonical_silence_candidate(lead).startswith(rf._BRACKETED_SILENCE_MARKERS):
        rest = lead[lead.find("]") + 1:]
        if stripped.startswith("`"):  # `[SILENT] words` more words: keep both parts
            run = len(stripped) - len(stripped.lstrip("`"))
            rest += stripped[stripped.find("`" * run, run) + run:]
        return _trim_invisible(_trim_invisible(rest).lstrip(" :"))
    return stripped


def _agent_note(doc: str) -> str:
    """Words the agent wrote beside its silence marker: scrubbed, terminal-safe, bounded."""
    from cron.jobs_error_text import sanitize_persisted_error
    from utils.text import sanitize_display_text, strip_unicode_tags

    response = _framed_response(doc)
    if not response:
        return ""
    # Terminal controls first (so one cannot split a secret), then the store redactor while the note
    # still has its lines (config, YAML and private-key rules are line-anchored), then flatten.
    text = _unwrap_whole(strip_unicode_tags(sanitize_display_text(response)))
    note = "\n".join(part for part in map(_marker_free_line, text.splitlines()) if part)
    # A URL anywhere suppresses config matching, even beyond the sanitizer's
    # output limit. Keep multiline key handling before rechecking individual lines.
    recheck_lines = "://" in note and "\n" in note
    note = sanitize_persisted_error(note) or ""
    if recheck_lines:
        note = "\n".join(sanitize_persisted_error(line) or "" for line in note.splitlines())
    note = " ".join(note.split())
    if len(note) > _NOTE_MAX_CHARS:
        note = note[: _NOTE_MAX_CHARS - 1].rstrip() + "…"
    return note


def quiet_reasons(output_dir: Path, execution_ids) -> dict[str, str]:
    """Execution id -> why that run stayed quiet, for ids named by exactly one doc in *output_dir*.

    One scan of the job's docs; each answer then comes from ONE full read of that doc, whose own
    trailer must still name the same run. A doc replaced in between (the next run writing the same
    second's filename) yields no reason, never the other run's."""
    wanted = {str(execution_id) for execution_id in execution_ids}
    try:
        docs = [path for path in output_dir.glob("*.md") if path.is_file()]
    except OSError:
        return {}
    claims: dict[str, list[Path]] = {}
    for path in docs:
        stamp = _trailer(path)
        if stamp is not None and stamp[0] in wanted:
            claims.setdefault(stamp[0], []).append(path)
    reasons: dict[str, str] = {}
    for execution_id, paths in claims.items():
        if len(paths) != 1:
            continue  # two docs claim one run: ambiguous
        try:
            doc = paths[0].read_text(encoding="utf-8-sig", errors="replace")
        except OSError:
            continue
        match = _TRAILER_RE.search(doc)
        if match is None or match.group(1) != execution_id or match.group(2) not in QUIET_REASONS:
            continue  # replaced since the scan
        reason = QUIET_REASONS[match.group(2)]
        if match.group(2) == "agent_silent":
            note = _agent_note(doc[: match.start() + 1])
            reason = f"{reason}: {note}" if note else reason
        reasons[execution_id] = reason
    return reasons


def quiet_reason(output_dir: Path, execution_id: str) -> Optional[str]:
    """Single-run form of :func:`quiet_reasons`."""
    return quiet_reasons(output_dir, [execution_id]).get(str(execution_id))
