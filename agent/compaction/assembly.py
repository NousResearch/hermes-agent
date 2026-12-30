"""Compaction assembly: summary handoff, tail cut, in-flight task replay, and replay-history cleanup.

One owner for how a compacted transcript is put back together and how a stored transcript is made safe to
replay. Three sections:

* Handoff assembly (``HandoffAndInflightMixin``): summary prefixes and provenance, tool-pair sanitization,
  token-budget tail cut with its user/assistant anchors, and restating an unfinished user task after the
  handoff.
* Handoff drive: whether a reference-only handoff would drive the next model call (#80622).
* Replay cleanup, shared by EVERY resume surface (messaging gateway, TUI/WebUI gateway): a turn that died
  mid-tool-loop (restart command, stale timeout, interrupt before the result was written) persists a
  dangling ``assistant(tool_calls)`` or interrupted ``assistant->tool`` tail; on resume the model re-issues
  the unanswered call, an endless "thinking"/reboot loop. The pure helpers below strip those tails and
  expire stale dangerous confirmations.

Old module names (``agent.replay_cleanup`` and the handoff-drive names) forward here, and a process
updated in place imports them while it still holds its pre-update modules. So module-level imports stay
on names every supported release already has: the token-budget helpers (which pull in media, audio and
model metadata) are imported inside the methods that price rows.
"""

from __future__ import annotations

import logging
import math
import re
import time
from dataclasses import dataclass
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, Optional

from agent.compaction.stubs import elide
from agent.compaction.attempt import (
    lean_trigger_limit, tail_cut_pricer, tail_cut_progress_floor, unread_delegation_result_cut,
)
from agent.compaction.cut_plan import (
    align_boundary_backward as _cut_align_boundary_backward,
    align_boundary_forward as _cut_align_boundary_forward,
    find_last_assistant_idx as _cut_find_last_assistant_idx,
    find_last_user_idx as _cut_find_last_user_idx,
    is_real_user_turn as _cut_is_real_user_turn,
    real_user_indices_desc as _cut_real_user_indices_desc,
    sanitize_tool_pairs as _cut_sanitize_tool_pairs,
)
from session_rules import turns as _turns
from session_rules.summary_markers import after_marker, before_marker, live_text_start
from session_rules.turns import (
    COMPRESSED_SUMMARY_HAS_USER_TURN_KEY,
    HISTORICAL_TASK_HEADING,
    LEGACY_SUMMARY_PREFIX,
    SUMMARY_PREFIX,
    _HANDOFF_MARKER_PREFIX,
    _HISTORICAL_SUMMARY_PREFIXES,
    _HISTORICAL_TASK_SECTION_RE,
    _INFLIGHT_TASK_REPLAY_HEADER,
    _DB_PERSISTED_MARKER,
    _MERGED_SUMMARY_DELIMITER,
    _SUMMARY_END_MARKER,
    _content_text_for_contains,
    carry_summary_into_replay_sidecars,
    drop_stale_api_content,
    drop_typed_ask,
    is_compaction_summary_message,
)
from agent.tool_dispatch_helpers import make_tool_result_message
from hermes_cli.timefmt import coerce_epoch
from session_rules.recovery import DANGLING_NOTICES
from session_rules.tool_outcomes import is_interrupted_tool_result
from session_rules.voice_transcripts import without_voice_transcript
from tools.results import strip_archive_list, tool_may_have_side_effect
# Re-exported API; in-tree callers import agent.compaction._scaffolding directly (its docstring says why).
from agent.compaction._scaffolding import (
    close_todo_snapshot,
    has_scaffolding_flag,
    is_user_role_scaffolding,
    live_wake_index,
    strip_stale_todo_snapshot_from_merge_prefix,
    without_merged_todo_snapshot,
)

logger = logging.getLogger(__name__)

_AUTO_FOCUS_MAX_TURNS = 3
_AUTO_FOCUS_TURN_MAX_CHARS = 260
_AUTO_FOCUS_MAX_CHARS = 700
_ACTIVE_TASK_MAX_CHARS = 1400
_MAX_TAIL_MESSAGE_FLOOR = 8
# Carried-forward tail rows archive as rewind-style (active=0, compacted=0) so
# they don't duplicate live copies in recall; never persisted (unknown column).
_COMPACTION_TAIL_MARKER = "_compaction_tail"
_NO_USER_TASK_SENTINEL = "None. This session contains no user-authored turns."


def _fresh_compaction_message_copy(msg: dict[str, Any]) -> dict[str, Any]:
    """Copy a message for compaction assembly without persistence markers."""
    fresh = msg.copy()
    fresh.pop(_DB_PERSISTED_MARKER, None)
    return fresh


def _template_visible_role(message: Any) -> Optional[str]:
    """Role as counted by strict chat-template alternation checks."""
    if not isinstance(message, dict):
        return None
    role = message.get("role")
    return None if role == "tool" or (role == "assistant" and message.get("tool_calls")) else role


def _last_template_visible_role(messages: list[dict[str, Any]]) -> Optional[str]:
    """Last role a strict alternation template would count in *messages*."""
    return next(
        (role for role in (_template_visible_role(m) for m in reversed(messages)) if role is not None),
        None,
    )


# Order of rows older than the summary they are folded into. The first compaction keeps the opening rows
# verbatim ahead of its summary; the second folds those rows too, so they reach the summarizer after a
# summary that may already record their correction.
_BEFORE_SUMMARY_KEY = "_before_previous_summary"  # summarizer-window copies only; never assembled or stored
BEFORE_SUMMARY_LABEL = "[OLDER THAN PREVIOUS SUMMARY]"
AFTER_SUMMARY_LABEL = "[NEWER THAN PREVIOUS SUMMARY]"
OLD_QUOTE_LABEL = "[SENT BEFORE AN EARLIER SUMMARY]"  # stays true when the quote itself is folded again


def is_before_summary(message: dict[str, Any]) -> bool:
    return bool(message.get(_BEFORE_SUMMARY_KEY))


def _timestamp(message: dict[str, Any]) -> Optional[float]:
    value = message.get("timestamp")
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) and value > 0 else None


def mark_rows_before_summary(rows: Sequence[Optional[dict[str, Any]]], summary: dict[str, Any]) -> list:
    """Mark copies of the *rows* standing ahead of *summary*. A row stamped later than the summary is newer
    (a re-inserted request), and without a user row the lead may be tail tool calls: both stay unmarked."""
    if not any(row and row.get("role") == "user" for row in rows):
        return list(rows)
    limit = _timestamp(summary)
    return [
        row if row is None or (limit is not None and (_timestamp(row) or 0) > limit)
        else {**row, _BEFORE_SUMMARY_KEY: True}
        for row in rows
    ]


def _is_steer_request(text: str) -> bool:
    """True when a row's request text (see ``_turn_request_text``) is a mid-tool steer, not a turn's ask."""
    from session_rules.turns import _STEER_MARKER_LEAD

    return text.startswith(_STEER_MARKER_LEAD)


@dataclass
class _TurnRequests:
    """The in-flight turn's requests: the row holding its opening ask, every whole request of the turn oldest
    first (the ask, then each steer), and the rows they came from."""

    ask: dict[str, Any]
    units: list[str]
    sources: list[dict[str, Any]]


def _steer_block_re() -> re.Pattern[str]:
    from session_rules.turns import STEER_MARKER_CLOSE, _STEER_MARKER_LEAD

    return re.compile(re.escape(_STEER_MARKER_LEAD) + r".*?" + re.escape(STEER_MARKER_CLOSE), re.DOTALL)


def _request_units(text: str) -> list[str]:
    """*text* split into whole requests: each framed steer, and the plain words around them. Presence of a
    request after the summary is decided on these, never by substring (an ask ``go`` is not in ``use gofmt``)."""
    units: list[str] = []
    pos = 0
    for match in _steer_block_re().finditer(text or ""):
        units += [u for u in (text[pos:match.start()].strip(), match.group(0).strip()) if u]
        pos = match.end()
    if rest := (text or "")[pos:].strip():
        units.append(rest)
    return units


# An assistant row with one of these finish reasons or flags is an interim step of a turn that keeps going (a
# length continuation, a stop gate's nudge, a dropped call), never the reply that ends it.
_NON_FINAL_FINISH_REASONS = frozenset({
    "incomplete", "length", "tool_calls", "verification_required", "verify_hook_continue",
    "background_completion_pending", "kanban_terminal_required",
})
_INTERIM_ASSISTANT_FLAGS = ("_length_continuation_fragment", "_dropped_toolcall_nudge", "_kanban_stop_synthetic")


def _closes_turn(message: dict[str, Any]) -> bool:
    """True for an assistant reply that ends its turn: text, no tool calls, and a final (or no) finish reason."""
    if message.get("tool_calls") or message.get("finish_reason") in _NON_FINAL_FINISH_REASONS:
        return False
    if any(message.get(flag) for flag in _INTERIM_ASSISTANT_FLAGS):
        return False
    return bool(_content_text_for_contains(message.get("content")).strip())


def _insert_after_end_marker(content: Any, restated: str) -> Any:
    """*content* with *restated* framed right after the summary end marker, ahead of any request already
    there; a multimodal list changes only the text part holding the marker. None when no marker is found."""
    from agent.compaction.attempt import _request_text_as_typed

    def joined(text: str) -> Optional[str]:
        live_at = live_text_start(text)
        if live_at is None:
            return None
        rest = _request_text_as_typed(text[live_at:]).strip()
        return text[:live_at] + "\n\n" + restated + (f"\n\n{rest}" if rest else "")

    if isinstance(content, str):
        return joined(content)
    if isinstance(content, list):
        # From the summary's own part on: a request in a later part can quote the marker.
        texts = [part["text"] if isinstance(part, dict) and isinstance(part.get("text"), str) else "" for part in content]
        own = max((i for i, text in enumerate(texts) if after_marker(text, _MERGED_SUMMARY_DELIMITER) is not None), default=0)
        for i in range(own, len(content)):
            if (text := joined(texts[i])) is not None:
                return [*content[:i], {**content[i], "text": text}, *content[i + 1:]]
    return None


def _next_visible_role(messages: list[dict[str, Any]], row: dict[str, Any]) -> Optional[str]:
    """The template-visible role of the first row after *row* that has one."""
    after = messages[messages.index(row) + 1:]
    return next((role for role in map(_template_visible_role, after) if role is not None), None)


def _mark_model_only_restatement(row: dict[str, Any]) -> None:
    """Flag *row* as an in-flight restatement the model reads and display history skips (its sources show)."""
    from agent.message_metadata import mark_inflight_restatement
    from session_rules.turns import MODEL_ONLY_DISPLAY_METADATA_KEY

    metadata = row.get("display_metadata")
    row["display_metadata"] = {**(metadata if isinstance(metadata, dict) else {}), MODEL_ONLY_DISPLAY_METADATA_KEY: True}
    mark_inflight_restatement(row)


def _typed_user_text(content: str) -> str:
    """A ``/skill``, bundle or auto-load turn as the user typed it (``/skill do X``); other text unchanged.
    A turn restated after an earlier compaction is still that turn: its replay header comes off first,
    or a second pass would quote the whole skill body as if the user had written it.
    The line breaks stay: callers redact this text, and a key block is only recognized with them."""
    from agent.compaction.attempt import _request_text_as_typed
    from agent.skill_commands import skills_loaded_by_scaffold
    from session_rules.turns import describe_skill_invocation, extract_user_instruction_from_skill_message

    request = _request_text_as_typed(content)
    if not skills_loaded_by_scaffold(request):
        return content
    described = describe_skill_invocation(request, separator=" ") or ""
    typed = extract_user_instruction_from_skill_message(request) or ""
    one_line = " ".join(typed.split())  # how the description ends when the turn has typed text
    return described.removesuffix(one_line) + typed if one_line and described.endswith(one_line) else described


@dataclass
class _HandoffScan:
    """Result of ``ContextCompressor._scan_window_handoffs``."""

    turns_to_summarize: list[dict[str, Any]]
    summary_indices: set
    tail_start: int
    previous_summary_before: Optional[str]
    has_user_turn_before: Optional[bool]



class HandoffAndInflightMixin:
    """Summary-prefix, provenance, tool-pair sanitization, tail-cut, and in-flight replay methods."""

    if TYPE_CHECKING:
        quiet_mode: bool
        api_mode: str
        provider: str
        model: str
        base_url: str
        tail_mode: str
        min_tail_user_messages: int
        _summary_has_user_turn: Optional[bool]
        protect_last_n: int
        tail_token_budget: int
        threshold_tokens: int
        _tail_row_pricer: Any
        _tail_soft_ceiling: Any
        _walk_tail_budget: Any
        _protect_head_size: Any

    @staticmethod
    def _strip_summary_prefix(summary: str) -> str:
        """Return the summary body without the current, legacy, or any historical prefix."""
        text = (summary or "").strip()
        # Drop merged prior-tail content up to the delimiter so it never leaks into the next prompt.
        if (after_delimiter := after_marker(text, _MERGED_SUMMARY_DELIMITER)) is not None:
            text = after_delimiter.strip()
        # Exact prefixes first; the bare marker last catches an adopted paraphrased echo (#132934).
        for prefix in (SUMMARY_PREFIX, LEGACY_SUMMARY_PREFIX, *_HISTORICAL_SUMMARY_PREFIXES, _HANDOFF_MARKER_PREFIX):
            if text.startswith(prefix):
                text = text[len(prefix):].lstrip()
                break
        # Strip the end marker (re-appended on insertion); forced merged summaries may keep
        # live tail content after it, so truncate at the marker's own line (a mid-line quote stays data, #165277).
        if (body := before_marker(text, _SUMMARY_END_MARKER)) is not None:
            text = body.rstrip()
        return text

    @classmethod
    def _with_summary_prefix(cls, summary: str) -> str:
        """Normalize summary text to the current compaction handoff format."""
        text = cls._strip_summary_prefix(summary)
        return f"{SUMMARY_PREFIX}\n{text}" if text else SUMMARY_PREFIX

    @staticmethod
    def _starts_with_summary_prefix(text: str, paraphrased: bool = False) -> bool:
        """Return True if *text* begins with any known handoff prefix (or, when *paraphrased*, a paraphrased handoff head)."""
        return _turns._starts_with_summary_prefix(text, paraphrased)

    @classmethod
    def classify_summary_content(cls, content: Any, paraphrased: bool = False) -> Optional[str]:
        """Classify how *content* relates to a compaction summary.
        Returns ``"standalone"`` (whole message is a handoff), ``"merged"`` (preserved content +
        delimiter + summary body), or None. *paraphrased* enables the marker+vocabulary fallback;
        pass it only for rows known to be model output (a user may paste the marker)."""
        return _turns.classify_summary_content(content, paraphrased)

    @classmethod
    def _is_context_summary_content(cls, content: Any, paraphrased: bool = False) -> bool:
        return _turns._is_context_summary_content(content, paraphrased)

    @staticmethod
    def _has_compressed_summary_metadata(message: Any) -> bool:
        """Return True if *message* carries the in-process compressed-summary flag."""
        return _turns._has_compressed_summary_metadata(message)

    @classmethod
    def _transcript_has_real_user_turn(cls, messages: list[dict[str, Any]]) -> bool:
        """Return whether *messages* contain a user-authored (not synthetic summary) turn."""
        return any(
            isinstance(m, dict) and m.get("role") == "user" and not cls._is_synthetic_compression_user_turn(m)
            for m in messages
        )

    @classmethod
    def _is_synthetic_compression_user_turn(cls, message: Any) -> bool:
        """Recognize internal user-role rows via the single authoritative session_rules.turns owner."""
        return _turns.is_synthetic_compression_user_turn(message)

    @staticmethod
    def _validate_summary_user_provenance(summary: str, has_user_turn: bool) -> None:
        """Reject user attribution when the source transcript has no user."""
        if has_user_turn:
            return
        match = _HISTORICAL_TASK_SECTION_RE.search(summary)
        task_snapshot = match.group(0).split("\n", 1)[-1].strip() if match else ""
        # The "User asked:" scan can false-positive on quoted tool output; acceptable, since
        # the RuntimeError only costs one retry on the existing fallback path.
        if task_snapshot != _NO_USER_TASK_SENTINEL or re.search(r"\bUser\s+asked\s*:", summary, re.IGNORECASE):
            raise RuntimeError(
                "Context compression summary invented user attribution for a session with no user-authored turns",
            )

    @classmethod
    def _is_context_summary_message(cls, message: Any) -> bool:
        """Return True for summary handoff messages by metadata or content."""
        return _turns._is_context_summary_message(message)

    @classmethod
    def _is_blank_user_turn(cls, message: Any) -> bool:
        """Return whether *message* is an empty, non-summary user-role echo."""
        return _turns._is_blank_user_turn(message)

    @classmethod
    def _is_actionable_user_turn(cls, message: Any) -> bool:
        """Return whether *message* contains user input worth anchoring."""
        return _turns._is_actionable_user_turn(message)

    @classmethod
    def _blank_echo_indices_after(cls, messages: list[dict[str, Any]], user_idx: int) -> set[int]:
        """Return contiguous blank echoes after a user event; removable only if an assistant follows."""
        if user_idx < 0:
            return set()
        idx = user_idx + 1
        while idx < len(messages) and cls._is_blank_user_turn(messages[idx]):
            idx += 1
        if idx == user_idx + 1 or idx >= len(messages) or messages[idx].get("role") != "assistant":
            return set()
        return set(range(user_idx + 1, idx))

    @classmethod
    def _derive_auto_focus_topic(cls, messages: list[dict[str, Any]]) -> Optional[str]:
        """Infer a compact focus hint from the most recent real user turns."""
        from agent.compaction.attempt import _redact_compaction_text

        candidates: list[str] = []
        for msg in reversed(messages):
            # display_kind notices are operational traffic, not user intent.
            if msg.get("role") != "user" or cls._is_synthetic_compression_user_turn(msg) or msg.get("display_kind"):
                continue
            text = _redact_compaction_text(_typed_user_text(_turns.extract_human_user_text(msg)).strip())
            if not text:
                continue
            text = " ".join(text.split())
            if len(text) > _AUTO_FOCUS_TURN_MAX_CHARS:
                text = text[: _AUTO_FOCUS_TURN_MAX_CHARS - 1].rstrip() + "…"
            candidates.append(text)
            if len(candidates) >= _AUTO_FOCUS_MAX_TURNS:
                break
        if not candidates:
            return None
        candidates.reverse()
        focus = "Recent user focus:\n" + "\n".join(f"- {item}" for item in candidates)
        if len(focus) > _AUTO_FOCUS_MAX_CHARS:
            focus = focus[: _AUTO_FOCUS_MAX_CHARS - 1].rstrip() + "…"
        return focus

    @classmethod
    def _latest_user_task_snapshot(cls, messages: list[dict[str, Any]]) -> Optional[str]:
        """Return a deterministic task-snapshot line from the newest real user turn.
        The summarizer must not invent the active-task anchor from a prompt example or a stale prior
        summary; this grounds it in the exact compacted turns."""
        # Reuse the runtime's real-user predicate so scaffolding rows can never anchor.
        from agent.compaction.attempt import _authored_request_text, _redact_compaction_text
        from agent.compaction.conversation_compression import _is_real_user_message
        for msg in reversed(messages):
            if msg.get("role") != "user" or not _is_real_user_message(msg):
                continue
            human_text = _turns.user_row_provenance(msg, for_task=True).human_text
            text = _redact_compaction_text(_typed_user_text(human_text).strip())
            if not text:
                continue
            if len(text) > _ACTIVE_TASK_MAX_CHARS:
                # Past the cap, drop a gateway reply quote first so elision cannot keep the quote
                # and cut the request.
                text = _redact_compaction_text(_authored_request_text(_typed_user_text(human_text))) or text
            text = re.sub(r"\s+", " ", text)
            # Elide AFTER repr: repr would escape the marker's "Hermes's" and hide a copy from the
            # guard. Authored text within the cap stays whole; a longer request split out of an
            # oversized turn is restated verbatim by _reappend_inflight_user_task, not by this snapshot.
            text = repr(text) if len(text) <= _ACTIVE_TASK_MAX_CHARS else elide(repr(text), _ACTIVE_TASK_MAX_CHARS)
            return (
                f"User asked (deterministic, from compacted turns): {text}\n"
                "Historical only; newer protected-tail messages after this summary win."
            )
        return None

    @classmethod
    def _ground_historical_task_snapshot(cls, summary: str, messages: list[dict[str, Any]]) -> str:
        """Force the task snapshot section to match a real user turn when possible."""
        snapshot = cls._latest_user_task_snapshot(messages)
        if not snapshot:
            return summary

        body = cls._strip_summary_prefix(summary)
        # Keep the trailing blank line: re.sub eats it, and a glued "## " heading breaks
        # this regex on the next compaction (deleting every following section).
        replacement = f"{HISTORICAL_TASK_HEADING}\n{snapshot}\n\n"
        if _HISTORICAL_TASK_SECTION_RE.search(body):
            # Replace the first task section and drop every later one: a summarizer that emits both the
            # canonical heading and the legacy alias would otherwise leave a second, undisclaimed task section.
            seen = False

            def _collapse(_m: re.Match) -> str:
                nonlocal seen
                if seen:
                    return ""
                seen = True
                return replacement

            return _HISTORICAL_TASK_SECTION_RE.sub(_collapse, body).strip()
        return f"{replacement}{body}".strip()

    @classmethod
    def _find_context_summaries(cls, messages: list[dict[str, Any]], start: int, end: int) -> list[tuple[int, str]]:
        """Find handoff summaries inside a compression window."""
        n = len(messages)
        # Clamp: callers may pass end = len(messages)+1.
        # Defensive: clamp bounds so a caller passing an out-of-range end (e.g. tail-cut returning
        # len(messages)+1 when head_end >= n) cannot trigger IndexError. (#75588)
        start = max(0, min(start, n))
        end = max(start, min(end, n))
        return [  # an earlier archive list is not summary text: it must not seed the next summarizer
            (idx, strip_archive_list(cls._strip_summary_prefix(_content_text_for_contains(messages[idx].get("content")))))
            for idx in range(start, end) if cls._is_context_summary_message(messages[idx])
        ]

    @classmethod
    def _find_latest_context_summary(
        cls, messages: list[dict[str, Any]], start: int, end: int,
    ) -> tuple[Optional[int], str]:
        """Find the newest handoff summary inside a compression window."""
        summaries = cls._find_context_summaries(messages, start, end)
        return summaries[-1] if summaries else (None, "")

    @classmethod
    def _strip_context_summary_handoff_message(cls, message: dict[str, Any]) -> Optional[dict[str, Any]]:
        """Drop stale handoff data while preserving merged prior-tail content.
        Returns a copy for non-handoff rows, the unwrapped prior-tail content for merged handoffs
        (delimiter form, or legacy end-marker form), and ``None`` for standalone ones."""
        return _turns._strip_context_summary_handoff_message(message)

    @staticmethod
    def _get_tool_call_id(tc) -> str:
        """Canonical call ID for logging only; matching must use _tool_call_id_variants."""
        from agent.compaction.attempt import _tc_get

        return (_tc_get(tc, "call_id") or _tc_get(tc, "id") or "").strip()

    @staticmethod
    def _tool_call_id_variants(tc) -> set:
        """Return every id variant a result might reference *tc* by (forwards to session_rules.turns).

        Thin forwarder — the policy owner is ``session_rules.turns.tool_call_id_variants``, which
        also expands ``response_item_id`` and composite ``call|item`` bridge spellings (#63000), so the
        compressor's pairing tolerance matches the pre-call sanitizer's exactly and the two can never drift.
        """
        from session_rules.turns import tool_call_id_variants
        return set(tool_call_id_variants(tc))

    def _sanitize_tool_pairs(self, messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Remove orphaned tool results and strip orphaned tool_calls after compression."""
        return _cut_sanitize_tool_pairs(messages, quiet_mode=self.quiet_mode)

    def _align_boundary_forward(self, messages: list[dict[str, Any]], idx: int) -> int:
        """Push a compress-start boundary forward past any orphan tool results."""
        return _cut_align_boundary_forward(messages, idx)

    def _align_boundary_backward(self, messages: list[dict[str, Any]], idx: int) -> int:
        """Pull a compress-end boundary back so a tool group is not split (orphaned tail results would be dropped)."""
        return _cut_align_boundary_backward(messages, idx)

    @classmethod
    def _is_real_user_turn(cls, message: dict[str, Any]) -> bool:
        """Actionable user turn that is not synthetic scaffolding."""
        return _cut_is_real_user_turn(message)

    @classmethod
    def _real_user_indices_desc(cls, messages: list[dict[str, Any]], head_end: int) -> list[int]:
        """Newest-first indices of actionable, non-synthetic user turns at or after *head_end*."""
        return _cut_real_user_indices_desc(messages, head_end)

    def _find_last_user_message_idx(self, messages: list[dict[str, Any]], head_end: int) -> int:
        """Return the latest actionable user turn at or after *head_end*, or -1."""
        return _cut_find_last_user_idx(messages, head_end)

    def _find_last_assistant_message_idx(self, messages: list[dict[str, Any]], head_end: int) -> int:
        """Last text-bearing non-summary assistant reply at/after *head_end* (else last non-summary assistant), or -1."""
        return _cut_find_last_assistant_idx(messages, head_end, is_summary=self._is_context_summary_message)

    def _ensure_last_assistant_message_in_tail(
        self, messages: list[dict[str, Any]], cut_idx: int, head_end: int, *, allow_split_turn: bool = False, soft_ceiling: int = 0,
    ) -> int:
        """Keep the latest assistant reply (its visible text rows of the trailing reply turn) in the tail.

        Bounded like the user anchor (#80449): in a long agentic turn whose assistant rows only carry tool_calls,
        anchoring the previous turn's closer retains the whole oversized active turn and the session wedges in
        no_progress (#131412). Under ``allow_split_turn`` a start whose span holds tool-call bodies over
        ``soft_ceiling`` (priced like the walk, #84371) falls back to the next later visible row of the reply.
        """
        from agent.compaction.transcript_anchors import _reply_turn_start_candidates
        last_asst_idx = self._find_last_assistant_message_idx(messages, head_end)
        if last_asst_idx < 0:
            return cut_idx
        for anchor_idx in _reply_turn_start_candidates(
            messages, last_asst_idx, self._is_context_summary_message, lower_bound=head_end, is_real_user=self._is_real_user_turn,
        ):
            if anchor_idx >= cut_idx:
                return cut_idx
            new_cut = max(self._align_boundary_backward(messages, anchor_idx), head_end + 1)
            if not (
                new_cut < cut_idx and allow_split_turn
                and any(messages[i].get("tool_calls") for i in range(new_cut, cut_idx))
                and sum(map(self._tail_row_pricer(messages), range(new_cut, cut_idx))) > soft_ceiling
            ):
                if not self.quiet_mode:
                    logger.debug("Anchoring tail cut to assistant reply %d (was %d, aligned %d)", anchor_idx, cut_idx, new_cut)
                return new_cut
        if not self.quiet_mode:
            logger.debug("Assistant reply anchor would retain an over-ceiling region; keeping cut %d (#131412)", cut_idx)
        return cut_idx

    def _ensure_last_user_message_in_tail(self, messages: list[dict[str, Any]], cut_idx: int, head_end: int) -> int:
        """Guarantee the most recent user message is in the protected tail.
        Tool-group alignment can pull the cut past the last user message; once summarized, the prefix
        tells the model to answer only messages AFTER the summary, so the active ask silently vanishes.
        If the head_end clamp would strand the user without its reply, the cut is pushed forward past
        the whole turn-pair instead so it is summarised as completed."""
        last_user_idx = self._find_last_user_message_idx(messages, head_end)
        if last_user_idx < 0 or last_user_idx >= cut_idx:
            return cut_idx
        # A user message is already a clean boundary; _align_boundary_backward would
        # needlessly pull the cut into the preceding tool group.
        if not self.quiet_mode:
            logger.debug(
                "Anchoring tail cut to last user message at index %d (was %d) to prevent active-task loss after compression",
                last_user_idx, cut_idx,
            )
        adjusted = max(last_user_idx, head_end + 1)
        if adjusted > last_user_idx:
            # Clamp would strand the user without its reply: push forward past the whole pair.
            pair_end = self._find_turn_pair_end(messages, last_user_idx)
            if not self.quiet_mode:
                logger.debug(
                    "Causal Coupling: cut would split turn-pair at user %d; pushing cut forward to "
                    "pair_end %d so the completed pair is summarised together (#22523)", last_user_idx, pair_end,
                )
            return max(pair_end, head_end + 1)
        return adjusted

    @classmethod
    def _has_merged_inflight_replay(cls, message: Any) -> bool:
        """Recognize the active request on a handoff, including after DB reload (content-only)."""
        return _turns.carrier_restates_inflight_request(message)

    @classmethod
    def _find_inflight_user_task(
        cls, messages: list[dict[str, Any]]
    ) -> Optional[dict[str, Any]]:
        """Return the user turn that is still awaiting completion, or ``None``.

        Scans the WHOLE transcript, not just the compressible region: a cron
        run's only user turn is the job prompt sitting in the protected head
        (``protect_first_n`` keeps system + first user), which is exactly the
        turn ``_find_last_user_message_idx`` cannot see (#100818).

        A turn is in-flight when the transcript does not already end with a
        completed assistant reply — i.e. a text-bearing assistant message with
        no pending ``tool_calls``.  A trailing ``tool`` result or an assistant
        message that still has ``tool_calls`` outstanding means the run was
        interrupted mid-task and the instruction is still owed an answer.

        Handoff carriers and scaffolding rows are excluded, so an idle session whose
        only user-role row is an inherited summary yields ``None`` and is never
        re-animated (#80622). A machinery wake counts only while it is the newest
        user turn (``live_wake_index``); older notifications stay excluded (#92703).
        """
        from agent.compaction.conversation_compression import _is_real_user_message

        last_user_idx = live_wake_index(messages)
        # Find the newest user message that carries at least one image part. We anchor on image-bearing user
        # messages (not all user messages) so a plain text follow-up after a big-image turn still strips the
        # old image — matching the problem kilocode#9434 set out to solve.
        # Newest tool message carrying an image. Tool-result images (``vision_analyze``,
        # screenshot-returning tools) accumulate on their own timeline and the user anchor never protects
        # the stale ones: a session whose only image-bearing user message is the FIRST one leaves ``anchor
        # <= 0`` and strips nothing at all, so twenty tool results keep multi-MB of base64 in every request
        # body until the provider answers 413 -- and the 413 handler's recovery compaction lands right back
        # here and frees nothing, which is the wedge in #89938. Keep the newest tool image, since that is
        # the one the model is reasoning about, and drop every older one wherever it sits.
        for i in range(len(messages) - 1, last_user_idx, -1):
            msg = messages[i]
            # _is_real_user_message also rejects metadata-flagged scaffolding
            # (_todo_snapshot_synthetic, recovery nudges, ...) that
            # _is_actionable_user_turn cannot see.
            if cls._is_actionable_user_turn(msg) and _is_real_user_message(msg):
                last_user_idx = i
                break
            if cls._has_merged_inflight_replay(msg):
                # A previous cycle merged the live request onto this summary
                # carrier; it is the only copy left, so it is still the task.
                last_user_idx = i
                break
        if last_user_idx < 0:
            return None

        for msg in reversed(messages[last_user_idx + 1:]):
            if not isinstance(msg, dict) or msg.get("role") != "assistant":
                # Trailing tool result (or anything else): still mid-task.
                break
            if msg.get("tool_calls"):
                break
            if _content_text_for_contains(msg.get("content")).strip():
                # Final answer already delivered — replaying the ask would
                # hand the model finished work as a fresh instruction.
                return None
            # Empty assistant row (a bare reasoning/stub turn): keep looking.
        return messages[last_user_idx]

    def _reappend_inflight_user_task(
        self,
        compressed: list[dict[str, Any]],
        inflight: Optional[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """Restate an unfinished user task after the compaction handoff.

        ``SUMMARY_PREFIX`` instructs the model to act only on a user message
        that appears AFTER the summary, and to do nothing when none does.  When
        the single in-flight instruction lived in the protected head, the
        assembled transcript orders it before the handoff and the run ends in a
        ``[SILENT]`` no-op that the scheduler records as success (#100818).

        Re-append a copy of that turn after the surviving tail so the prefix's
        "latest user message" pointer resolves to it again.  If the transcript
        already ends on a template-visible user row, appending a second one
        would break user/assistant alternation, so the restatement is merged
        onto the handoff carrier instead — after ``_SUMMARY_END_MARKER``, which
        is the boundary the prefix's rule is written against.
        """
        if inflight is None or not compressed:
            return compressed

        carrier_idx = -1
        for idx in range(len(compressed) - 1, -1, -1):
            if self._is_context_summary_message(compressed[idx]):
                carrier_idx = idx
                break
        if carrier_idx < 0:
            # No handoff was emitted — nothing reordered the instruction.
            return compressed

        from agent.compaction.row_kinds import is_real_user_message

        for msg in compressed[carrier_idx + 1:]:
            if self._is_real_user_turn(msg) and is_real_user_message(msg):
                # A real request already follows the summary (a runtime nudge is not one).
                return compressed
        if live_wake_index(compressed[carrier_idx + 1:]) >= 0:
            # So does a live machinery wake.
            return compressed

        carrier = compressed[carrier_idx]
        carrier_text = _content_text_for_contains(carrier.get("content"))
        live_at = live_text_start(carrier_text)
        if live_at is None or carrier_text[live_at:].strip():
            # No boundary, or the _force_user_leading layout keeps the live request after it.
            return compressed

        from agent.compaction.attempt import (
            _append_text_to_content, _request_text_as_typed, _restated_request_text,
        )

        # Keep any reply pointer: the restated task still needs its disambiguation.
        if not _restated_request_text(inflight.get("content")):
            return compressed
        task_text = _request_text_as_typed(inflight.get("content"))

        if not self.quiet_mode:
            logger.info(
                "Re-appending the in-flight user task after the compaction "
                "handoff so it stays actionable (#100818)"
            )

        last_visible_role = _last_template_visible_role(compressed)
        from agent.message_metadata import mark_inflight_restatement, typed_ask_fields
        from session_rules.turns import message_uid_or_none, record_absorbed_message, submission_fields
        if self._has_merged_inflight_replay(inflight):
            # Never copy a summary carrier (its metadata marks it synthetic): a user row with its ask stamp and send ids.
            replay = {"role": "user", "content": task_text, "display_metadata": {
                **(typed_ask_fields(inflight) or {}), **submission_fields(inflight)} or None}
        else:
            replay = _fresh_compaction_message_copy(inflight)
        replay.pop(_COMPACTION_TAIL_MARKER, None)
        # A restated row is NEW at the compaction boundary: never persist the in-flight turn's original
        # timestamp, or timestamp-ordered views show the question after its own answer (#121064). Dropping
        # it lets the store stamp compaction time (its monotonic now_ts orders it last).
        replay.pop("timestamp", None)
        if isinstance(replay.get("content"), str):
            # Plain text: rebuild from the header-stripped task text so a
            # task surviving several compactions never stacks headers.
            replay["content"] = _INFLIGHT_TASK_REPLAY_HEADER + "\n" + task_text
        else:
            # Multimodal parts: keep them, prepend the header text part.
            replay["content"] = _append_text_to_content(
                replay.get("content"),
                _INFLIGHT_TASK_REPLAY_HEADER + "\n",
                prepend=True,
            )
        drop_stale_api_content(replay)

        # The replay is a replacement for the in-flight row, not an additional
        # occurrence of it. When the original survived in the protected head,
        # retaining it gives the durable transcript two active rows with the
        # same message_uid and renders the request twice after reload.
        mark_inflight_restatement(replay)  # only the standalone row: the merged layout is already a summary

        if replay_uid := message_uid_or_none(replay):
            handed = self._drop_live_copies(compressed, carrier, replay_uid)
            if handed is None:
                # Carrier merged into a tail assistant(tool_calls) row: moving it would split it from its
                # tool results. Keep the head row and append no replay: the tool results after the
                # summary keep the turn in flight, and one row holds the uid (#131104).
                return compressed
            if handed:
                last_visible_role = _last_template_visible_role(compressed)

        if last_visible_role == "user":
            # Alternation is judged on template-visible rows only (tool_calls /
            # tool rows are exempt), so a user-pinned summary followed by a
            # tool tail still "ends on user": a standalone user row would break
            # the Mistral-style pre-flight check (#58753). Merge onto the
            # carrier instead — its own metadata marks it synthetic, and the
            # header after its end marker lets _has_merged_inflight_replay
            # (used by _ensure_compressed_has_user_turn) see intent as present
            # instead of inserting a second copy of the same request.
            restated = "\n\n" + _INFLIGHT_TASK_REPLAY_HEADER + "\n" + task_text
            carrier["content"] = _append_text_to_content(carrier.get("content"), restated)
            carry_summary_into_replay_sidecars(carrier, suffix=restated)
            # The carrier absorbed a durable user turn: record its uid (merge witness).
            record_absorbed_message(carrier, inflight)
            return compressed

        compressed.append(replay)
        return compressed

    @staticmethod
    def _drop_live_copies(compressed: list[dict[str, Any]], carrier: dict[str, Any], uid: str) -> Optional[bool]:
        """Remove every live user row (the carrier aside) holding *uid*, before a restatement takes that uid:
        two active rows with one uid render the request twice after reload. Returns None, leaving *compressed*
        as it was, when the window cannot be reopened validly; True when the carrier had to become user-role;
        False otherwise."""
        from agent.message_metadata import MESSAGE_UID

        before = len(compressed)
        kept = list(compressed)
        compressed[:] = [
            msg for msg in compressed
            if not (msg is not carrier and msg.get("role") == "user" and msg.get(MESSAGE_UID) == uid)
        ]
        if len(compressed) == before:
            return False
        # When the removed row opened the window, the head's tool flow
        # (assistant tool_calls) would now lead; native Gemini rejects a
        # leading model functionCall turn. Open the window on the carrier.
        first = next(i for i, msg in enumerate(compressed) if msg.get("role") != "system")
        if compressed[first].get("role") != "user":
            if _template_visible_role(carrier) is None:
                compressed[:] = kept
                return None
            compressed.insert(first, compressed.pop(compressed.index(carrier)))
        # The summary role was picked against a head that ended on the row
        # just removed: an assistant carrier would now open the visible
        # sequence (or follow an assistant). Use the _force_user_leading
        # layout instead — carrier role=user, request after its end marker.
        if _template_visible_role(carrier) == "assistant" and (
            _last_template_visible_role(compressed[: compressed.index(carrier)]) != "user"
        ):
            carrier["role"] = "user"
            return True
        return False

    @staticmethod
    def _row_model_text(message: dict[str, Any]) -> str:
        """The text the model reads for *message*: its ``api_content`` sidecar when set, else its content."""
        sidecar = message.get("api_content")
        if isinstance(sidecar, str) and sidecar and message.get("role") in ("user", "assistant"):
            return sidecar
        return _content_text_for_contains(message.get("content"))

    @classmethod
    def _turn_request_text(cls, message: dict[str, Any]) -> str:
        """The user words a row carries as a request, read from the text the model gets (``_row_model_text``):
        for a carrier only what follows its own summary; for any row what follows its last replay frame."""
        from agent.compaction.attempt import _request_text_as_typed

        text = cls._row_model_text(message)
        if cls._is_context_summary_message(message):
            live_at = live_text_start(text)
            text = "" if live_at is None else text[live_at:]
        return _request_text_as_typed(text).strip()

    @classmethod
    def _find_inflight_turn_requests(
        cls, messages: list[dict[str, Any]], inflight: Optional[dict[str, Any]],
    ) -> Optional[_TurnRequests]:
        """The in-flight turn's opening ask and every steer of it, oldest first, when its newest user words are a
        mid-tool steer; else None.

        ``_find_inflight_user_task`` returns the newest user words, so a steer stands in for the whole turn: the
        ask it refines, and any earlier steer that corrected the ask, get no restatement. Walk back from the
        steer over the turn's tool rounds, interim replies and runtime nudges to the request that opened it,
        collecting each steer on the way. A final assistant reply means the turn ended. A summary means an
        earlier pass folded what lies before it: its own words (a restated request after its end marker, or the
        row it was merged into) are the turn's opening when they are not a steer.
        """
        from agent.compaction.row_kinds import is_real_user_message

        if inflight is None:
            return cls._carrier_turn_requests(messages)
        units = _request_units(cls._turn_request_text(inflight))
        if not units:
            return None
        if not _is_steer_request(units[0]):
            # The newest request row already restates the ask with its steers (an earlier pass's restatement).
            return _TurnRequests(inflight, units, [inflight]) if len(units) > 1 else None
        idx = next((i for i, msg in enumerate(messages) if msg is inflight), -1)
        sources = [inflight]
        for msg in reversed(messages[:max(idx, 0)]):
            if not isinstance(msg, dict):
                continue
            if cls._is_context_summary_message(msg):
                if own := _request_units(cls._turn_request_text(msg)):
                    # A request an earlier pass restated after the end marker (with any steers it carried).
                    return None if _is_steer_request(own[0]) else _TurnRequests(msg, [*own, *units], [msg, *sources])
                prior = _turns._strip_context_summary_handoff_message(msg)
                if prior is None or prior.get("role") != "user" or not is_real_user_message(prior):
                    return None
                own = _request_units(cls._turn_request_text(prior))
                return _TurnRequests(prior, [*own, *units], [prior, *sources]) if own and not _is_steer_request(own[0]) else None
            role = msg.get("role")
            if role == "assistant":
                if _closes_turn(msg):
                    return None
            elif role == "user" and cls._is_real_user_turn(msg) and is_real_user_message(msg):
                own = _request_units(cls._turn_request_text(msg))
                units[:0] = own
                sources.insert(0, msg)
                if own and not _is_steer_request(own[0]):
                    return _TurnRequests(msg, units, sources)
        return None

    @classmethod
    def _carrier_turn_requests(cls, messages: list[dict[str, Any]]) -> Optional[_TurnRequests]:
        """The turn an earlier pass left on the newest carrier as its own words (the ask and steers after its end
        marker, or the steer row it was merged into) while no real user row follows it and no reply ended the
        turn: no row is left for ``_find_inflight_user_task`` to find, yet the turn is still in flight."""
        for msg in reversed(messages):
            if not isinstance(msg, dict):
                continue
            if cls._is_context_summary_message(msg):
                units = _request_units(cls._turn_request_text(msg))
                return _TurnRequests(msg, units, [msg]) if units else None
            if msg.get("role") == "assistant" and _closes_turn(msg):
                return None
        return None

    @classmethod
    def _requests_after_summary(cls, compressed: list[dict[str, Any]], carrier_idx: int) -> set[str]:
        """Every whole request (see ``_request_units``) a user row states after the summary at *carrier_idx*,
        counting a user-role carrier's own words (the row it was merged into, the request after its end marker)
        but never the summary text between them, which quotes user messages as history."""
        carrier = compressed[carrier_idx]
        texts: list[str] = []
        if carrier.get("role") == "user":  # words on an assistant-role carrier are not the user's to act on
            texts.append(cls._turn_request_text(carrier))
            prior = _turns._strip_context_summary_handoff_message(carrier)
            if prior:
                texts.append(cls._turn_request_text(prior))
        texts += [cls._turn_request_text(m) for m in compressed[carrier_idx + 1:] if m.get("role") == "user"]
        return {unit for text in texts for unit in _request_units(text)}

    def _restate_inflight_turn_requests(
        self, compressed: list[dict[str, Any]], turn: Optional[_TurnRequests],
    ) -> list[dict[str, Any]]:
        """Keep the in-flight turn actionable after the summary when a steer carries it: the summary prefix says
        to act only on user messages after it, and a steer only refines the ask before it. The ask and every
        steer that no longer stands after the summary are restated together, oldest first, in one frame, so a
        correction ("do not push") is never dropped while the instruction it corrected comes back.

        Placement, right after the summary and before the kept tail, never touching two user rows: after a
        user-role carrier's end marker; else on a user row directly after the carrier (and its tool results);
        else as a user row of its own.

        Restored history shows each message once, from one row. So a row's ``content`` only ever restates the
        ask alone, as an exact framed copy that takes over the ask's identity (its uid, or the carrier's record
        of it as absorbed), the way every in-flight restatement does; the ask's other live copy is dropped. The
        whole restatement, steers included, goes in the row's model-facing ``api_content``. A row that keeps
        an identity of its own (a carrier already restating a request, a kept steer) gets only the
        ``api_content``; a runtime row taking the frame (a task-list snapshot) is model-only.
        """
        if turn is None or not compressed:
            return compressed
        carrier_idx = next(
            (i for i in range(len(compressed) - 1, -1, -1) if self._is_context_summary_message(compressed[i])), -1)
        if carrier_idx < 0:
            return compressed
        present = self._requests_after_summary(compressed, carrier_idx)
        missing = [unit for unit in dict.fromkeys(turn.units) if unit not in present]
        if not missing:
            return compressed
        restated = _INFLIGHT_TASK_REPLAY_HEADER + "\n" + "\n\n".join(missing)
        carrier = compressed[carrier_idx]
        ask_copy = self._ask_copy_text(turn, missing)

        def next_user_row() -> Optional[dict[str, Any]]:
            idx = compressed.index(carrier) + 1
            if carrier.get("tool_calls"):
                while idx < len(compressed) and compressed[idx].get("role") == "tool":
                    idx += 1
            row = compressed[idx] if idx < len(compressed) else None
            return row if row is not None and row.get("role") == "user" else None

        def takes_copy() -> bool:
            if carrier.get("role") == "user":
                return not self._turn_request_text(carrier)
            return next_user_row() is None

        if ask_copy is not None and takes_copy():
            from session_rules.turns import message_uid_or_none

            if uid := message_uid_or_none(turn.ask):
                kept, role = list(compressed), carrier.get("role")
                if self._drop_live_copies(compressed, carrier, uid) is None or not takes_copy() or (
                        carrier.get("role") != role and _next_visible_role(compressed, carrier) == "user"):
                    compressed[:], carrier["role"] = kept, role  # a reopened window would join two user rows
                    ask_copy = None
        else:
            ask_copy = None

        if carrier.get("role") == "user":
            model_text = _insert_after_end_marker(self._row_model_text(carrier), restated)
            if model_text is None:
                return compressed
            if ask_copy is not None:
                from agent.compaction.attempt import _append_text_to_content
                from session_rules.turns import record_absorbed_message

                suffix = "\n\n" + ask_copy
                carrier["content"] = _append_text_to_content(carrier.get("content"), suffix)
                carry_summary_into_replay_sidecars(carrier, suffix=suffix)
                record_absorbed_message(carrier, turn.ask)
            if model_text != self._row_model_text(carrier):
                carrier["api_content"] = model_text
            return self._logged_restatement(compressed)

        following = next_user_row()
        if following is not None:
            if self._is_context_summary_message(following):
                return compressed
            from agent.compaction.row_kinds import is_real_user_message
            if is_real_user_message(following):
                following["api_content"] = restated + "\n\n" + self._turn_request_text(following)
                return self._logged_restatement(compressed)
            # Runtime scaffolding (a task-list snapshot, a nudge): it is the restatement from now on, so a later
            # snapshot refresh strips only its stale block and keeps the frame.
            from agent.compaction.attempt import _append_text_to_content
            from agent.compaction._scaffolding import _SYNTHETIC_USER_FLAGS
            for flag in _SYNTHETIC_USER_FLAGS:
                following.pop(flag, None)
            following["content"] = _append_text_to_content(following.get("content"), restated + "\n\n", prepend=True)
            drop_stale_api_content(following)
            _mark_model_only_restatement(following)
            return self._logged_restatement(compressed)

        insert_at = compressed.index(carrier) + 1
        if carrier.get("tool_calls"):
            while insert_at < len(compressed) and compressed[insert_at].get("role") == "tool":
                insert_at += 1
        compressed.insert(insert_at, self._standalone_restatement(turn, ask_copy, restated))
        return self._logged_restatement(compressed)

    def _ask_copy_text(self, turn: _TurnRequests, missing: list[str]) -> Optional[str]:
        """The framed exact copy of the ask a restating row's content may hold, or None: the ask must be a row
        of its own (not a carrier's words) and still missing after the summary."""
        if self._is_context_summary_message(turn.ask):
            return None
        from agent.compaction.attempt import _request_text_as_typed

        text = _request_text_as_typed(self._row_model_text(turn.ask)).strip()
        units = _request_units(text)
        if not units or units[0] != missing[0] or len(units) != 1:
            return None
        return _INFLIGHT_TASK_REPLAY_HEADER + "\n" + text

    @staticmethod
    def _standalone_restatement(turn: _TurnRequests, ask_copy: Optional[str], restated: str) -> dict[str, Any]:
        """The user row restating the turn's lost requests: a framed copy of the ask with its identity (uid,
        typed-ask stamp, client send ids) and the whole restatement as ``api_content``; model-only when it
        cannot be the ask's copy."""
        from agent.message_metadata import MESSAGE_UID, mark_inflight_restatement, typed_ask_fields
        from session_rules.turns import message_uid_or_none, submission_fields

        if ask_copy is None:
            # Nothing here may be shown: the ask's own row is still live (or gone with no copy to take over its
            # identity) and the steers show from their originals. Display reads project the frame away, so the
            # content is the bare frame and only the model-facing text restates the requests.
            replay: dict[str, Any] = {"role": "user", "content": _INFLIGHT_TASK_REPLAY_HEADER, "api_content": restated}
            _mark_model_only_restatement(replay)
            return replay
        replay = {"role": "user", "content": restated}
        ask = turn.ask
        replay["content"] = ask_copy
        if ask_copy != restated:
            replay["api_content"] = restated
        if metadata := {**(typed_ask_fields(ask) or {}), **submission_fields(ask)}:
            replay["display_metadata"] = metadata
        if uid := message_uid_or_none(ask):
            replay[MESSAGE_UID] = uid
        mark_inflight_restatement(replay)
        return replay

    def _logged_restatement(self, compressed: list[dict[str, Any]]) -> list[dict[str, Any]]:
        if not self.quiet_mode:
            logger.info("Restated the in-flight turn's ask and its steers after the compaction handoff")
        return compressed

    def _ensure_last_n_user_messages_in_tail(
        self, messages: list[dict[str, Any]], cut_idx: int, head_end: int, n: int,
    ) -> int:
        """Keep the last N actionable user messages in the tail; n <= 1 delegates to the single-message method.

        Only REAL actionable user turns count toward N — the collector uses the same
        ``_is_actionable_user_turn`` / ``_is_synthetic_compression_user_turn`` pair as
        ``_find_last_user_message_idx``, so blank platform echoes, compaction handoffs, continuation
        markers, and todo-snapshot rows never consume a slot (#69291 bug class).
        A user message is already a clean boundary — there is no tool_call/result group that spans across
        it, so ``_align_boundary_backward`` is intentionally NOT called. Calling it can pull the cut past
        the user message into the preceding assistant(tool_calls)→tool group and split it (#22566).
        """
        if n <= 1:
            return self._ensure_last_user_message_in_tail(messages, cut_idx, head_end)

        # A user message is already a clean boundary: deliberately NO _align_boundary_backward
        # here, it would pull the cut into the preceding tool group and split it.
        user_indices = self._real_user_indices_desc(messages, head_end)
        if not user_indices or user_indices[min(n, len(user_indices)) - 1] >= cut_idx:
            return cut_idx
        return max(user_indices[min(n, len(user_indices)) - 1], head_end + 1)

    def _find_turn_pair_end(self, messages: list[dict[str, Any]], user_idx: int) -> int:
        """Index after the turn-pair (user -> assistant -> tools) at *user_idx*; ``user_idx + 1`` when no reply yet."""
        idx = user_idx + 1
        if idx >= len(messages) or messages[idx].get("role") != "assistant":
            return idx  # no assistant reply immediately following
        return self._align_boundary_forward(messages, idx + 1)

    def _stale_thinking_on_wire(self) -> bool:
        """Whether the route replays stale thinking every turn; tail walks and preflight MUST agree or compaction loops."""
        try:
            from agent.message_sanitization import stale_thinking_reaches_wire
            return stale_thinking_reaches_wire(
                self.api_mode or "", self.provider or "", self.model or "", self.base_url or "",
            )
        except Exception:
            return False

    def _native_anthropic_budget(self):
        """Tail prices on a preserved-thinking native Anthropic route, else None (``agent.compaction.attempt``)."""
        from agent.compaction.attempt import native_anthropic_tail_prices
        return native_anthropic_tail_prices(self)

    def _find_tail_cut_by_tokens(
        self, messages: list[dict[str, Any]], head_end: int, token_budget: int | None = None,
        *, allow_split_turn: bool = True,
    ) -> int:
        """Walk backward accumulating tokens until the budget; return the tail start index.
        Optional rows are bounded by a 1.5x soft ceiling. Required last-user/last-assistant (and
        multi-user) anchors and their atomic tool groups may exceed it; tool groups are never split.
        ``allow_split_turn`` lets batch/manual compaction cut inside an oversized active turn so it can
        progress; pass False to consume complete exchanges only."""
        from agent.compaction.attempt import _estimate_msg_budget_tokens, _is_text_only_content

        use_lean_share = token_budget is None and self.tail_mode == "lean"
        if token_budget is None:
            token_budget = self.tail_token_budget
        n = len(messages)
        # Bounded recent-message floor: protect_last_n is a minimum up to a cap so bulky tool runs
        # aren't all kept.
        available_tail = max(0, n - head_end - 1)
        min_tail_floor = max(3, min(self.protect_last_n, _MAX_TAIL_MESSAGE_FLOOR))
        # Keep >= 2 non-head messages summarizable so a tiny middle still saves messages.
        compressible_tail_cap = max(3, available_tail - 2)
        min_tail = min(min_tail_floor, compressible_tail_cap, available_tail) if available_tail > 1 else 0
        soft_ceiling = self._tail_soft_ceiling(token_budget)
        # Limit only optional rows, not anchors, active-turn splitting or pressure pruning.
        optional = lean_trigger_limit(soft_ceiling, self.threshold_tokens) if use_lean_share else soft_ceiling
        # The continuity floor wins if even the wire overhead of empty rows exceeds the ceiling.
        walk_floor = 0 if soft_ceiling >= min_tail * _estimate_msg_budget_tokens({}) else min_tail
        price = tail_cut_pricer(self, messages, head_end)
        cut_idx, accumulated = self._walk_tail_budget(messages, head_end, optional, walk_floor, cut_at_break=False, price=price)
        # Whole transcript fits soft_ceiling: re-cut with the raw budget so a worthwhile middle exists (else #40803 loop).
        if cut_idx <= head_end and 0 < accumulated <= soft_ceiling:
            cut_idx, _ = self._walk_tail_budget(messages, head_end, token_budget, min_tail, cut_at_break=True, price=price)

        fallback_cut = n - min_tail
        # The newest row never leaves the tail, whatever its role. When it alone exceeds the ceiling the walk accepts
        # nothing, and a cut at ``n`` summarised e.g. the pending tool round the model had not read (the split below
        # then took the whole turn); aligning from ``n - 1`` keeps that row's group whole, as atomic groups may
        # exceed the ceiling.
        cut_idx = min(cut_idx, n - max(walk_floor, 1))
        # Small conversations: force a cut after the head so compression still removes something.
        if cut_idx <= head_end:
            cut_idx = max(fallback_cut, head_end + 1)
        cut_idx = self._align_boundary_backward(messages, cut_idx)
        # Anchors below keep the most recent user turn (active task, #10896) and the latest visible
        # assistant reply (#29824) in the tail; each only walks the cut backward, so chaining them is
        # normally monotonic. One bounded exception: when a single in-progress turn alone exceeds the
        # soft ceiling, anchoring its opening request retains the whole turn and blows the budget by
        # design — then the clean tool-group boundary above wins and that request rides the handoff
        # (#80449). The N-user promise (#70250) is never relaxed.
        last_user_idx = self._find_last_user_message_idx(messages, head_end)
        user_anchored_cut = self._ensure_last_user_message_in_tail(messages, cut_idx, head_end)
        split_oversized_turn = False
        # ``user_anchored_cut < cut_idx`` means the anchor found a real user turn strictly inside the
        # compressible region (see ``_ensure_last_user_message_in_tail``), so ``last_user_idx`` is a
        # valid index into that region from here on.
        if (
            allow_split_turn
            and user_anchored_cut < cut_idx
            # The handoff can restate text, but cannot replace an audio, image,
            # or unknown structured input with its text-only projection.
            and _is_text_only_content(messages[last_user_idx].get("content"))
            # A single oversized user message is indivisible and must stay verbatim in the tail; this
            # exception is only for aggregate turn growth after a normally sized opening request.
            and _estimate_msg_budget_tokens(messages[last_user_idx]) <= soft_ceiling
            # The token ceiling is the only size guard: the request is restated verbatim after the
            # handoff, so a character cap only pinned long requests (e.g. /goal prompts) in place.
            # Only split when there is real turn body to summarize: if the oversized weight is the
            # active turn's own newest group, the pre-anchor cut retains it anyway, so taking the
            # active request out of the tail buys no reclaim and loses the #10896 anchor.
            and any(messages[i].get("tool_calls") for i in range(last_user_idx, cut_idx))
            # ...and only when the anchored region really is over the ceiling: a short transcript
            # (whole session under the budget) anchors for free, so the exception must not fire.
            # Measured with the walk's own accounting (#84371), not a second thought-charge rule.
            and self._walk_tail_budget(
                messages, user_anchored_cut, soft_ceiling, 0, cut_at_break=False
            )[0] > user_anchored_cut
        ):
            split_oversized_turn = True
            if not self.quiet_mode:
                logger.debug(
                    "Active turn exceeds protected-tail soft ceiling; keeping tool-group-aligned "
                    "mid-turn cut at index %d instead of anchoring user message %d (#80449)",
                    cut_idx, last_user_idx,
                )
        else:
            cut_idx = user_anchored_cut
        # An older visible assistant reply can precede the active user turn; under the split above,
        # pulling back to it would undo the bounded exception.
        if not split_oversized_turn:
            cut_idx = self._ensure_last_assistant_message_in_tail(
                messages, cut_idx, head_end, allow_split_turn=allow_split_turn, soft_ceiling=soft_ceiling,
            )
        cut_idx = unread_delegation_result_cut(self, messages, head_end, cut_idx)  # unread results stay verbatim

        # Optional multi-user anchor; n<=1 is gated here (not delegated): re-running the single-user anchor after
        # the assistant anchor could re-trigger its forward turn-pair push. Runs even under the split: the
        # N-user promise (#70250) is a user-facing setting and must outrank the budget, so it pulls the cut
        # back to the Nth user turn — which is why the split only ever relaxes the single-user anchor.
        # Declared on ContextCompressor with its construction default, so __new__ doubles read 1.
        _min_tail_users = self.min_tail_user_messages
        if isinstance(_min_tail_users, int) and not isinstance(_min_tail_users, bool) and _min_tail_users > 1:
            cut_idx = self._ensure_last_n_user_messages_in_tail(messages, cut_idx, head_end, _min_tail_users)

        # Floor guarantees progress (>= 1 non-handoff message claimed); re-align FORWARD only so a raised cut
        # can't split a tool group (backward would give the floor's message back).
        return min(n, self._align_boundary_forward(messages, max(cut_idx, tail_cut_progress_floor(self, messages, head_end, cut_idx))))

    def has_content_to_compress(self, messages: list[dict[str, Any]]) -> bool:
        """True if a non-empty middle region exists (lets the gateway ``/compress`` guard skip the LLM call)."""
        compress_start = self._align_boundary_forward(messages, self._protect_head_size(messages))
        compress_end = self._find_tail_cut_by_tokens(messages, compress_start)
        return compress_start < compress_end

    def _scan_window_handoffs(
        self, messages: list[dict[str, Any]], compress_start: int, compress_end: int,
        turns_to_summarize: list[dict[str, Any]],
    ) -> _HandoffScan:
        """Rehydrate ``_previous_summary`` / user-turn provenance from in-transcript handoffs.
        Handoff rows are removed from the summarizer window (merged handoffs unwrap to their prior-tail
        content) and ``tail_start`` advances past a handoff beyond the window. The pre-scan state is
        captured so an aborted attempt can roll the mutation back (#57835)."""
        scan = _HandoffScan(
            turns_to_summarize=turns_to_summarize, summary_indices=set(), tail_start=compress_end,
            # Snapshot so an aborted attempt can roll back the self-heal mutation (#57835).
            previous_summary_before=self._previous_summary,
            has_user_turn_before=self._summary_has_user_turn,
        )
        # Always scan the full transcript for handoffs: a narrow scan could hide a same-session
        # handoff and wrongly trigger the cross-session discard (#57835, #83248).
        summary_search_start = 1 if messages and messages[0].get("role") == "system" else 0
        summary_hits = self._find_context_summaries(messages, summary_search_start, len(messages))
        real_user_present = self._transcript_has_real_user_turn(messages)
        if not summary_hits:
            # No handoff anywhere but _previous_summary is set: it came from another session —
            # discard. Never decide this from a compress_end-bounded miss (#83248).
            if self._previous_summary:
                self._previous_summary = None
            self._summary_has_user_turn = real_user_present
            return scan

        summary_idx, summary_body = summary_hits[-1]
        if not self._previous_summary:
            self._previous_summary = "\n\n".join(body for _, body in summary_hits if body) or self._previous_summary
        # Zero-user provenance (#64650) rides on the newest handoff hit.
        provenance = messages[summary_idx].get(COMPRESSED_SUMMARY_HAS_USER_TURN_KEY)
        if real_user_present:
            self._summary_has_user_turn = True
        elif isinstance(provenance, bool):
            self._summary_has_user_turn = provenance
        elif self._summary_has_user_turn is None:
            # Legacy handoffs lack provenance: assume a user turn unless the exact no-user sentinel is present.
            self._summary_has_user_turn = not (summary_body and _NO_USER_TASK_SENTINEL in summary_body)
        scan.summary_indices = {idx for idx, _ in summary_hits}

        # Unwrap merged prior-tail content, dropping standalone summaries (#47274).
        def _window_row(idx: int, msg: dict[str, Any]):
            if idx not in scan.summary_indices:
                return msg
            return self._strip_context_summary_handoff_message(_fresh_compaction_message_copy(msg))

        # Reload may join the summary to a tool batch. Keep its calls with their results in the tail.
        keeps_calls = summary_idx >= compress_end and bool(messages[summary_idx].get("tool_calls"))
        window = mark_rows_before_summary([_window_row(i, messages[i]) for i in range(compress_start, summary_idx)], messages[summary_idx])
        if not keeps_calls:
            window.append(_window_row(summary_idx, messages[summary_idx]))
        scan.turns_to_summarize = [row for row in window if row is not None] + messages[summary_idx + 1:compress_end]
        scan.tail_start = max(compress_end, summary_idx if keeps_calls else summary_idx + 1)
        return scan


# ─── Handoff drive ───────────────────────────────────────────────────────────────────────────────────────


def _handoff_carries_live_user_content(message: Any) -> bool:
    """True when a summary-bearing row still carries a live user ask (pre-filter with ``is_compaction_summary_message``)."""
    return isinstance(message, dict) and HandoffAndInflightMixin._strip_context_summary_handoff_message(message) is not None


def reference_handoff_would_drive_next_model_call(
    messages: Optional[list[dict[str, Any]]], turn_platform_id: Optional[str] = None
) -> bool:
    """True when the next model call would be driven only by a handoff; trailing tool rows mean an in-flight exchange.

    ``turn_platform_id`` is the platform id of the message that started this turn, when it has one.
    """
    if not messages:
        return False

    last_driving_handoff = -1
    for index, message in enumerate(messages):
        if not is_compaction_summary_message(message):
            continue
        merged_completed_assistant = (
            isinstance(message, dict) and message.get("role") == "assistant"
            and HandoffAndInflightMixin.classify_summary_content(message.get("content"), paraphrased=True) == "merged"
            and message.get("finish_reason") == "stop" and not message.get("tool_calls")
        )
        # Embedded live ask or pending tool_calls -> not a sole-handoff driver.
        if not (_handoff_carries_live_user_content(message) and not merged_completed_assistant):
            last_driving_handoff = index
    if last_driving_handoff < 0:
        return False
    following = messages[last_driving_handoff + 1 :]
    for message in following:
        if not isinstance(message, dict):
            continue
        role = message.get("role")
        if (
            role == "tool" or (role == "assistant" and message.get("tool_calls"))
            or HandoffAndInflightMixin._is_real_user_turn(message)
            or (is_compaction_summary_message(message) and _handoff_carries_live_user_content(message))
        ):
            return False
    # A machinery wake still owed its reply drives the call; an answered one leaves only the handoff, and so
    # does an older event: its words can be the same as this turn's, its platform id cannot.
    wake = HandoffAndInflightMixin._find_inflight_user_task(following)
    if wake is None:
        return True
    wake_id = wake.get("platform_message_id") or wake.get("message_id")
    return bool(wake_id and turn_platform_id) and wake_id != turn_platform_id


# ─── Replay cleanup ──────────────────────────────────────────────────────────────────────────────────────

# Orphan-recovery notices: (side-effecting, read-only) for an interrupted block vs a dangling tail.
_INTERRUPTED_NOTICES = (
    "[Orphan recovery: interrupted side-effecting tool may have executed; its effect is UNKNOWN. Inspect state before retrying.]",
    "[Orphan recovery: interrupted read-only tool did not complete.]",
)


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
    rewritten as orphan-recovery notices, since the effect may have happened. A read-only block whose call
    turn carries the compaction summary is kept the same way, so the handoff survives resume."""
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
                # A compaction summary merged onto the call turn is the only copy of the handoff: dropping
                # the block would drop it too, so keep the block and rewrite the interrupted results.
                if _any_side_effecting(calls) or _turns._is_context_summary_message(msg):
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
            else:
                cleaned.extend(agent_history[i:j])  # none of these results is interrupted: each was just parsed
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
    A read-only tail that carries the compaction summary gets did-not-complete results instead of being dropped.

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
    if _any_side_effecting(tool_calls) or _turns._is_context_summary_message(last):
        recovered = list(agent_history)
        for call in tool_calls:
            name = _call_name(call) or "unknown"
            disposition, content = _orphan_recovery(name, DANGLING_NOTICES)
            notice = make_tool_result_message(name, content, _call_id(call), effect_disposition=disposition)
            notice["_projected_orphan"] = True
            recovered.append(notice)
        logger.warning("Recovered dangling tool call(s) as orphan-recovery results instead of erasing them")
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


def is_dangerous_confirmation(content: Any) -> bool:
    """True if user-message text contains a known dangerous confirmation phrase."""
    if not isinstance(content, str):
        return False
    lowered = content.strip().lower()
    return any(pattern in lowered for pattern in _DANGEROUS_CONFIRMATION_PATTERNS)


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
        ts = msg.get("timestamp") if isinstance(msg, dict) and msg.get("role") == "user" else None
        if ts is None or not is_dangerous_confirmation(msg.get("content", "")):
            cleaned.append(msg)
            continue
        # A present-but-untrustworthy stamp (corrupt, or issued in the future relative to
        # the admission clock) is treated as expired: its age is unknowable, and keeping the
        # text (plus its api_content sidecar) would replay a live confirmation.
        ts_f = coerce_epoch(ts, field="message timestamp")
        age = math.inf if ts_f is None else now - ts_f
        if 0 <= age <= expiry_seconds:
            cleaned.append(msg)
            continue
        logger.debug(
            "Redacting stale dangerous-confirmation text in user message (age=%.1fs, expiry=%.1fs): %r",
            age, expiry_seconds, (msg.get("content") or "")[:80],
        )
        redacted = dict(without_voice_transcript(msg))  # the spoken words may hold the confirmation too
        redacted["content"] = _EXPIRED_CONFIRMATION_SENTINEL
        # The api_content sidecar carries the exact bytes sent — the confirmation itself; replaying it would undo the redaction.
        drop_stale_api_content(redacted)
        drop_typed_ask(redacted)  # the stamp holds the same confirmation text
        cleaned.append(redacted)
    return cleaned
