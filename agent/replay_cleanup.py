"""Replay-history sanitization shared by EVERY resume surface (messaging gateway, TUI/WebUI gateway).

A turn that died mid-tool-loop (restart command, stale timeout, interrupt before the result was written)
persists a dangling ``assistant(tool_calls)`` or interrupted ``assistant→tool`` tail; on resume the model
re-issues the unanswered call → endless "thinking"/reboot loop. These pure helpers strip those tails."""

from __future__ import annotations

import json
import logging
import math
import re
import time
from typing import Any, Dict, List, Optional

from agent.tool_dispatch_helpers import make_tool_result_message
from tools.results import tool_may_have_side_effect
from agent.message_metadata import mark_redacted, typed_ask_text
from session_rules.turns import (
    _MERGED_PRIOR_CONTEXT_HEADER, _MERGED_SUMMARY_DELIMITER, _SUMMARY_END_MARKER, _content_text_for_contains,
    _part_text, _with_part_text, drop_stale_api_content, drop_typed_ask, is_compaction_summary_message,
)
from hermes_cli.timefmt import coerce_epoch

logger = logging.getLogger(__name__)

# Orphan-recovery notices: (side-effecting, read-only) for an interrupted block vs a dangling tail.
_INTERRUPTED_NOTICES = (
    "[Orphan recovery: interrupted side-effecting tool may have executed; its effect is UNKNOWN. Inspect state before retrying.]",
    "[Orphan recovery: interrupted read-only tool did not complete.]",
)
_DANGLING_NOTICES = (
    "[Orphan recovery: this tool may have executed before Hermes stopped; its effect is UNKNOWN. Inspect current state before retrying.]",
    "[Orphan recovery: this read-only tool did not complete and had no effect.]",
)


# Every executor ends the killed run's ``output`` with a bracketed marker line: "[Command
# interrupted]" (terminal_backends/, exit 130), "[Command interrupted - Modal ...]"
# (managed_modal.py, exit 130), "[execution interrupted ...]" (code_execution_tool.py, exit -1).
_INTERRUPT_MARKER_LINE = re.compile(r"^\[(?:command|execution) interrupted\b[^\n]*\]\s*$", re.IGNORECASE)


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


def _call_name(call: dict[str, Any]) -> str:
    return str((call.get("function") or {}).get("name") or "")


def _call_id(call: dict[str, Any]) -> str:
    return str(call.get("id") or call.get("call_id") or "")


def _any_side_effecting(calls: list[dict[str, Any]]) -> bool:
    return any(tool_may_have_side_effect(_call_name(call)) for call in calls)


def _orphan_recovery(name: str, notices: tuple) -> tuple:
    """(effect_disposition, content) for an interrupted/dangling call named ``name``."""
    if tool_may_have_side_effect(name):
        return "unknown", notices[0]
    return "none", notices[1]


def strip_interrupted_tool_tails(agent_history: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Strip interrupted assistant→tool blocks anywhere in history (a queued user message may follow one).
    Read-only blocks are dropped; blocks with a side-effecting call are KEPT with the interrupted results
    rewritten as orphan-recovery notices, since the effect may have happened."""
    if not agent_history:
        return agent_history
    cleaned: list[dict[str, Any]] = []
    i, n = 0, len(agent_history)
    while i < n:
        msg = agent_history[i]
        if msg.get("role") == "assistant" and "tool_calls" in msg:
            j = i + 1
            while j < n and agent_history[j].get("role") == "tool":
                j += 1
            tool_results = agent_history[i + 1:j]
            if any(is_interrupted_tool_result(m.get("content", "")) for m in tool_results):
                calls = msg.get("tool_calls") or []
                if _any_side_effecting(calls):
                    call_names = {_call_id(call): _call_name(call) for call in calls}
                    cleaned.append(msg)
                    for tool_result in tool_results:
                        if is_interrupted_tool_result(tool_result.get("content", "")):
                            name = call_names.get(str(tool_result.get("tool_call_id") or ""), "")
                            disposition, content = _orphan_recovery(name, _INTERRUPTED_NOTICES)
                            tool_result = {**tool_result, "effect_disposition": disposition, "content": content}
                        cleaned.append(tool_result)
                else:
                    logger.debug("Stripping interrupted read-only assistant→tool replay block (indices %d–%d, tool_results=%d)",
                                 i, j - 1, len(tool_results))
                i = j
                continue
        if msg.get("role") == "tool" and is_interrupted_tool_result(msg.get("content", "")):
            logger.debug("Stripping orphan interrupted tool result from replay history")
        else:
            cleaned.append(msg)
        i += 1
    return cleaned


def strip_dangling_tool_call_tail(agent_history: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Strip a trailing ``assistant(tool_calls)`` with NO answers — a call that killed the gateway itself
    (``docker restart``) left zero ``tool`` rows, invisible to ``strip_interrupted_tool_tails``. A partially
    answered block still resumes. Read-only tails are dropped; side-effecting ones get UNKNOWN-effect results.

    On resume the model sees an unanswered tool call at the tail and naturally re-issues it — which restarts
    the gateway again, producing the infinite reboot loop in #49201. ``strip_interrupted_tool_tails`` does
    not catch this because there is no tool result to inspect for an interrupt marker.
    """
    if not agent_history:
        return agent_history
    last = agent_history[-1]
    if not (isinstance(last, dict) and last.get("role") == "assistant" and last.get("tool_calls")):
        return agent_history
    tool_calls = last.get("tool_calls") or []
    if _any_side_effecting(tool_calls):
        recovered = list(agent_history)
        for call in tool_calls:
            name = _call_name(call) or "unknown"
            disposition, content = _orphan_recovery(name, _DANGLING_NOTICES)
            recovered.append(make_tool_result_message(name, content, _call_id(call), effect_disposition=disposition))
        logger.warning("Recovered dangling side-effecting tool call(s) as UNKNOWN instead of erasing them")
        return recovered
    logger.debug("Stripping dangling unanswered read-only assistant(tool_calls) tail (%d call(s))", len(tool_calls))
    return agent_history[:-1]


def sanitize_replay_history(agent_history: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Both strippers in canonical order (interrupted blocks, then dangling tail); same list object when nothing strips."""
    if not agent_history:
        return agent_history
    return strip_dangling_tool_call_tail(strip_interrupted_tool_tails(agent_history))


def canonicalize_replay_history(
    agent_history: list[dict[str, Any]], *, now: Optional[float] = None
) -> list[dict[str, Any]]:
    """Apply every destructive replay transform in the shared, fixed order.

    Resume surfaces and the send path must serialize the same history bytes, or a
    resumed request diverges in the middle of the cached prefix.

    The input is never modified. ``now`` is the expiry clock; the send path passes the
    turn's admission time so every request in one turn sees the same bytes.
    """
    if not agent_history:
        return agent_history
    if now is None:
        now = time.time()
    cleaned = strip_interrupted_tool_tails(agent_history)
    cleaned = strip_dangling_tool_call_tail(cleaned)
    return strip_stale_dangerous_confirmations(cleaned, now=now)


# --- Stale dangerous-confirmation text expiry ---

# Short on purpose: a dangerous confirmation must not survive any restart or resume gap.
# ────────────────────────────────────────────────────────────────────── Stale dangerous-confirmation text
# expiry (#59607) ──────────────────────────────────────────────────────────────────────
_DANGEROUS_CONFIRMATION_EXPIRY_SECONDS = 60.0

# Phrases that unlock destructive host actions; case-insensitive substring match so trailing punctuation /
# extra context still matches. Includes i18n variants from the original incident.
_DANGEROUS_CONFIRMATION_PATTERNS: tuple = (
    "confirm forced restart", "confirm forced reboot", "confirm shutdown", "confirm reboot", "confirm power off",
    "yes, delete everything", "confirm wipe", "confirm factory reset",
    "確認強制重開機", "確認強制重開", "確認重啟",
)

# Redacting in place (not deleting the message) preserves strict user/assistant alternation in the replay.
_EXPIRED_CONFIRMATION_SENTINEL = (
    "[A high-risk confirmation previously given here has EXPIRED and must "
    "not be acted on. Ask the user to re-confirm explicitly before "
    "performing any destructive action.]"
)


# A compaction summary can quote a confirmation verbatim. Only the phrase is replaced there: the rest of
# the summary is unrelated context the resumed chat still needs.
_DANGEROUS_CONFIRMATION_RE = re.compile("|".join(map(re.escape, _DANGEROUS_CONFIRMATION_PATTERNS)), re.IGNORECASE)
_EXPIRED_QUOTED_CONFIRMATION = "[expired high-risk confirmation; ask the user to re-confirm]"


def is_dangerous_confirmation(content: Any) -> bool:
    """True if user-message text contains a known dangerous confirmation phrase."""
    if not isinstance(content, str):
        return False
    lowered = content.strip().lower()
    return any(pattern in lowered for pattern in _DANGEROUS_CONFIRMATION_PATTERNS)


def _is_expired(ts: Any, now: float, expiry_seconds: float) -> bool:
    # A present-but-untrustworthy stamp (corrupt, or issued in the future relative to the admission
    # clock) is treated as expired: its age is unknowable, and keeping the text would replay a live
    # confirmation.
    ts_f = coerce_epoch(ts, field="message timestamp")
    age = math.inf if ts_f is None else now - ts_f
    return not 0 <= age <= expiry_seconds


def _expired_copy(msg: dict[str, Any], content: Any, *, drop_ask: bool = True) -> dict[str, Any]:
    redacted = dict(msg)
    redacted["content"] = content
    # The api_content sidecar carries the exact bytes sent — the confirmation itself; replaying it would undo the redaction.
    drop_stale_api_content(redacted)
    if drop_ask:
        drop_typed_ask(redacted)  # the stamp holds the same confirmation text
    mark_redacted(redacted)  # a summary prepared from the confirmation must not splice it back
    return redacted


def _carrier_chunks(content: Any) -> list[Optional[list[list[str]]]]:
    """Per content part, ``[kind, text]`` chunks (kind: ``handoff``/``live``/``marker``), None for non-text parts.

    A merged carrier is ``[header] live tail, delimiter, handoff, end marker[, restated live ask]``; a
    user-leading one is ``handoff, end marker, live ask``. The handoff runs to the LAST end marker."""
    parts = content if isinstance(content, list) else [content]
    texts = [_part_text(p) for p in parts]
    last = max((i for i, t in enumerate(texts) if isinstance(t, str) and _SUMMARY_END_MARKER in t), default=None)
    # The delimiter, not the summary prefix, marks a merge: a flagged carrier may hold a legacy prefix.
    state = "prior" if _MERGED_SUMMARY_DELIMITER in _content_text_for_contains(content) else "handoff"
    out: list[Optional[list[list[str]]]] = []
    for i, text in enumerate(texts):
        if not isinstance(text, str):
            out.append(None)
            continue
        chunks: list[list[str]] = []
        if state == "prior":
            before, sep, text = text.partition(_MERGED_SUMMARY_DELIMITER)
            chunks.append(["live", before])
            if sep:
                chunks.append(["marker", sep])
                state = "handoff"
        if state == "handoff" and text:
            if i == last:
                handoff, sep, rest = text.rpartition(_SUMMARY_END_MARKER)
                chunks += [["handoff", handoff], ["marker", sep], ["live", rest]]
                state = "after"
            else:
                chunks.append(["handoff", text])
        elif state == "after" and text:
            chunks.append(["live", text])
        out.append(chunks)
    return out


def _live_body(chunk: str) -> tuple[str, str, str]:
    """Split a live chunk into (structural prefix, human text, trailing whitespace)."""
    stripped = chunk.lstrip()
    lead = chunk[: len(chunk) - len(stripped)]
    if stripped.startswith(_MERGED_PRIOR_CONTEXT_HEADER):
        rest = stripped[len(_MERGED_PRIOR_CONTEXT_HEADER):]
        body = rest.lstrip()
        lead += _MERGED_PRIOR_CONTEXT_HEADER + rest[: len(rest) - len(body)]
        stripped = body
    body = stripped.rstrip()
    return lead, body, stripped[len(body):]


def _expire_summary_carrier(msg: dict[str, Any]) -> Optional[dict[str, Any]]:
    """Expire confirmations in a stale summary carrier's handoff only; None when nothing changes.

    The handoff quotes older turns, so only the phrase is replaced. The carried live text keeps ordinary
    handling: a user's own stale confirmation there becomes the expiry sentinel; assistant text and an
    unrelated user ask (and its ``typed_ask`` stamp) stay as they are."""
    content = msg.get("content")
    chunked = _carrier_chunks(content)
    live_text = " ".join(_live_body(c[1])[1] for chunks in chunked if chunks for c in chunks if c[0] == "live")
    expire_live = msg.get("role") == "user" and is_dangerous_confirmation(live_text)
    sentinel_left = expire_live
    for chunks in chunked:
        for chunk in chunks or ():
            if chunk[0] == "handoff":
                chunk[1] = _DANGEROUS_CONFIRMATION_RE.sub(_EXPIRED_QUOTED_CONFIRMATION, chunk[1])
            elif chunk[0] == "live" and expire_live:
                lead, body, tail = _live_body(chunk[1])
                if body:
                    chunk[1] = lead + (_EXPIRED_CONFIRMATION_SENTINEL if sentinel_left else "") + tail
                    sentinel_left = False
    if isinstance(content, list):
        new_content = [
            part if chunks is None else _with_part_text(part, "".join(c[1] for c in chunks))
            for part, chunks in zip(content, chunked)
        ]
        # A live text part emptied by the sentinel goes away: providers reject empty text blocks.
        new_content = [p for p, old in zip(new_content, content) if _part_text(p) != "" or _part_text(old) == ""]
    else:
        new_content = "".join(c[1] for c in chunked[0] or ())
    if new_content == content:
        return None
    logger.debug("Redacting stale dangerous-confirmation text in a compaction summary carrier")
    return _expired_copy(msg, new_content, drop_ask=expire_live or is_dangerous_confirmation(typed_ask_text(msg)))


def strip_stale_dangerous_confirmations(
    agent_history: list[dict[str, Any]],
    *,
    now: float,
    expiry_seconds: float = _DANGEROUS_CONFIRMATION_EXPIRY_SECONDS,
) -> list[dict[str, Any]]:
    """Redact IN PLACE dangerous-confirmation text older than ``expiry_seconds`` in user messages: a confirmation
    surviving a restart reads as a fresh re-confirmation minutes later. Untimestamped messages (legacy
    transcripts, test scaffolding) are left untouched.

    See #59607.
    On the next inbound message — possibly a casual "are you there?" from the user minutes later — the LLM
    sees the stale confirmation and may interpret the new turn as a fresh re-confirmation, re-executing the
    destructive action. This is the failure mode reported in #59607.
    """
    if not agent_history:
        return agent_history
    cleaned: list[dict[str, Any]] = []
    for msg in agent_history:
        ts = msg.get("timestamp") if isinstance(msg, dict) else None
        content = msg.get("content") if isinstance(msg, dict) else None
        text = _content_text_for_contains(content) if isinstance(content, (str, list)) else None
        if ts is None or not is_dangerous_confirmation(text) or not _is_expired(ts, now, expiry_seconds):
            cleaned.append(msg)
        elif is_compaction_summary_message(msg):
            # A summary is stamped with the newest row it covers (a carrier with its own, newer stamp), so
            # every confirmation it quotes is at least as old. Only the handoff and a user's own carried
            # confirmation expire; the rest of the carrier is untouched.
            cleaned.append(_expire_summary_carrier(msg) or msg)
        elif msg.get("role") == "user" and isinstance(content, str):
            logger.debug("Redacting stale dangerous-confirmation text in user message: %r", str(content)[:80])
            cleaned.append(_expired_copy(msg, _EXPIRED_CONFIRMATION_SENTINEL))
        else:
            cleaned.append(msg)
    return cleaned
