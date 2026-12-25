"""Which user-role rows are runtime scaffolding rather than something the person typed.

Also the todo-snapshot block compaction folds into the trailing user row: it runs from
``TODO_INJECTION_HEADER`` to a line holding only ``TODO_INJECTION_FOOTER``. The footer lets a strip keep
user text that came after the block: the pre-call repair (``_merge_consecutive_users``) can join the next
user turn onto a row that already carries a snapshot, and todo content may itself hold blank lines, so
nothing else marks where the block ends (#137652).
"""

from __future__ import annotations

import re
from typing import Any

from agent.conversation_compression_archive import GATEWAY_TIMESTAMP_RENDERING
from agent.message_metadata import MERGED_TURN_PREFIX
from gateway.message_timestamps import strip_leading_message_timestamps
from session_rules.timestamps import strip_leading_timestamp_prefixes
from session_rules.turns import HOOK_WAKE_PREFIX, user_row_provenance
from tools.todo_tool import TODO_INJECTION_FOOTER, TODO_INJECTION_HEADER

_SYNTHETIC_USER_PREFIXES = (
    "[System: Your previous response was truncated", "[System: The previous response was cut off",
    "[System: Your previous tool call",
    "[IMPORTANT: Background process ",
    HOOK_WAKE_PREFIX,
)


def _message_text(message: Any) -> str:
    content = message.get("content") if isinstance(message, dict) else None
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(
            str(part.get("text") or part.get("content") or "") for part in content if isinstance(part, dict)
        )
    return ""


_SYNTHETIC_USER_FLAGS = (
    "_todo_snapshot_synthetic", "_empty_recovery_synthetic", "_verification_stop_synthetic", "_pre_verify_synthetic",
    "_dropped_toolcall_nudge", "_kanban_stop_synthetic",
)


def has_scaffolding_flag(message: dict) -> bool:
    """A runtime user-role row stamped by its producer (nudges, task-list snapshots)."""
    return any(message.get(f) for f in _SYNTHETIC_USER_FLAGS)


def is_user_role_scaffolding(message: dict) -> bool:
    """A runtime row in the user role, delegating provenance and constituent projection to session_rules.turns."""
    verdict = user_row_provenance(message)
    if verdict.is_synthetic and not verdict.is_summary:
        return True
    if verdict.has_merged_human or verdict.explicit_user:
        return False
    if has_scaffolding_flag(message):
        return True
    text = strip_leading_timestamp_prefixes(verdict.human_text.lstrip()).strip()
    return text.startswith(_SYNTHETIC_USER_PREFIXES) or _TODO_HEADER_LINE.match(text) is not None


def _replace_message_content(message: dict, content: Any) -> None:
    """Rewrite message content without allowing an old API sidecar to replay."""
    from session_rules.turn_spans import rewrite_user_content
    rewrite_user_content(message, content)  # also keeps a merged row's constituent layout when it still holds


def _merge_anchor_into_user_message(target: dict, anchor: dict) -> None:
    """Fold the human anchor into an existing user-role scaffolding turn.
    Used only when any insertion would create consecutive user turns. Anchor text leads, scaffolding follows,
    and synthetic flags are cleared."""
    anchor_content = anchor.get("content")
    target_content = target.get("content")
    if isinstance(anchor_content, list) or isinstance(target_content, list):

        def _parts(content: Any) -> list:
            return list(content) if isinstance(content, list) else [{"type": "text", "text": str(content or "")}]

        _replace_message_content(target, _parts(anchor_content) + _parts(target_content))
    else:
        merged = f"{anchor_content or ''}\n\n{target_content or ''}".strip()
        _replace_message_content(target, merged)
        if GATEWAY_TIMESTAMP_RENDERING in anchor:
            target[GATEWAY_TIMESTAMP_RENDERING] = anchor[GATEWAY_TIMESTAMP_RENDERING]
    for flag in _SYNTHETIC_USER_FLAGS:
        target.pop(flag, None)
    # The anchor's text leads the composite, so the fold keeps the anchor's uid and records the
    # scaffolding turn's (merge witness).
    from session_rules.turns import record_absorbed_message

    record_absorbed_message(target, anchor, dropped_leads=True)


# A footer closes the block only on a line of its own, and ``close_todo_snapshot`` indents any such
# line inside the block (multiline task text is rendered verbatim), so the first match is the real end.
_TODO_HEADER_LINE = re.compile(rf"^{re.escape(TODO_INJECTION_HEADER)}\r?$", re.MULTILINE)
_TODO_FOOTER_LINE = re.compile(rf"^{re.escape(TODO_INJECTION_FOOTER)}\r?$", re.MULTILINE)
# What the fold (before the block) and ``_merge_consecutive_users`` (after it) put between texts.
_TEXT_JOIN = "\n\n"


def close_todo_snapshot(snapshot: str) -> str:
    """*snapshot* (header, tasks, optional skill-reload notice) with its closing footer line."""
    body = _TODO_FOOTER_LINE.sub(lambda match: f"  {match.group(0)}", snapshot)
    return f"{body}\n{TODO_INJECTION_FOOTER}"


def _join_kept_text(head: str, tail: str) -> str:
    """Rejoin the user text around a removed block; each side loses only the separator, never its own
    whitespace (an indented code follow-up keeps its indent)."""
    head, tail = head.removesuffix(_TEXT_JOIN), tail.removeprefix(_TEXT_JOIN)
    return f"{head}{_TEXT_JOIN}{tail}" if head and tail else head or tail


def _strip_snapshot_text(text: str) -> str:
    """*text* without its first snapshot block. A block with no footer (written before the footer
    existed) ends the text, as it always did."""
    # Inline mentions are user text, not the start of a generated block.
    clean = strip_leading_message_timestamps(text)[0]
    header = _TODO_HEADER_LINE.search(clean)
    if header is None:
        return text
    start = len(text) - len(clean) + header.start()
    end = _TODO_FOOTER_LINE.search(text, start)
    if end is None:
        return text[:start].rstrip()
    return _join_kept_text(text[:start], text[end.end():])


def _strip_stale_todo_snapshot(content: Any) -> Any:
    """Remove a previously merged todo-snapshot block from message content.
    A surviving block is stale; stripping before re-injection prevents accumulation across boundaries,
    and any user text merged after the block stays."""
    if isinstance(content, str):
        return _strip_snapshot_text(content)
    if isinstance(content, list):
        cleaned = []
        for part in content:
            text = str(part.get("text") or "") if isinstance(part, dict) and part.get("type") == "text" else ""
            if TODO_INJECTION_HEADER not in text:
                cleaned.append(part)
            elif stripped := _strip_snapshot_text(text):
                cleaned.append({**part, "text": stripped})
        return cleaned
    return content


def _strip_stale_todo_snapshot_from_row(message: dict) -> Any:
    """``message`` content without its stale snapshot block, keeping user text merged after it.

    A block folded before the footer existed has no end marker, but when the consecutive-user repair
    merged a turn after it, ``MERGED_TURN_PREFIX`` records exactly where the merged text starts.
    """
    content, prefix = message.get("content"), message.get(MERGED_TURN_PREFIX)
    if (
        isinstance(content, str) and isinstance(prefix, str) and content.startswith(prefix)
        and _TODO_HEADER_LINE.search(strip_leading_message_timestamps(prefix)[0]) and not _TODO_FOOTER_LINE.search(prefix)
    ):
        return _join_kept_text(_strip_snapshot_text(prefix), content[len(prefix):])
    return _strip_stale_todo_snapshot(content)


def without_merged_todo_snapshot(message: dict) -> dict:
    """Read the human text around a closed snapshot joined to a later turn, without changing replay."""
    content, prefix = message.get("content"), message.get(MERGED_TURN_PREFIX)
    if not (isinstance(prefix, str) and isinstance(content, str) and content.startswith(prefix + "\n\n")
            and (prefix.startswith(TODO_INJECTION_HEADER + "\n") or "\n\n" + TODO_INJECTION_HEADER + "\n" in prefix)
            and _TODO_FOOTER_LINE.search(prefix)):
        return message
    view = {**message, "content": _strip_snapshot_text(content)}
    view.pop("_todo_snapshot_synthetic", None)
    return view


def strip_stale_todo_snapshot_from_merge_prefix(message: dict) -> None:
    """Strip the stale block from the row's recorded pre-merge content too, so the durable
    current-turn override keeps the earlier unanswered user turn."""
    if isinstance(prefix := message.get(MERGED_TURN_PREFIX), str):
        message[MERGED_TURN_PREFIX] = _strip_stale_todo_snapshot(prefix)


def _todo_snapshot_is_only_content(content: Any, stripped: Any) -> bool:
    """Return whether stripping the snapshot leaves no structured content.
    Text snapshots trail a string; structured ones occupy their own text part, so only an empty remainder
    proves the row was scaffolding alone. Text extraction is deliberately not used: image, audio and other
    non-text parts must survive."""
    if isinstance(content, str) and isinstance(stripped, str):
        return not stripped.strip()
    if isinstance(content, list) and isinstance(stripped, list):
        return not stripped
    return False
