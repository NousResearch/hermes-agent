"""Project human text from source rows and legacy merge survivors without mutating history."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any, Optional

from session_rules.display_kinds import (
    MACHINERY_DISPLAY_KINDS,
    NOTICE_PRESENTATION,
    PRESENTATION_KEY,
    USER_PRESENTATION,
)

MERGED_TURN_PREFIX = "_merged_turn_prefix"
MERGED_TURN_SPANS = "_merged_turn_spans"
# Used once a continuation has already failed to finish the reply. Asking for "the rest" again
# invites another full-length answer, which hits the limit again until the attempts run out.
LENGTH_CONTINUATION_REPEATED = (
    "[System: Your previous response was truncated by the output length limit, and an earlier "
    "continuation did not finish it. Another long answer will be cut off too. Do not restart or "
    "repeat prior text. If a lot of content remains and you have a tool that can write files, "
    "write it to a file and give the path. Then finish with a short closing answer of at most "
    "20 lines.]"
)
EXTRA_RUNTIME_USER_PREFIXES = (
    LENGTH_CONTINUATION_REPEATED,
    "[System: The active model for this chat has changed to ",
    "Cronjob Response: ",
    "[System note: the language server reported problems in files you edited this turn,",
)


@dataclass(frozen=True, slots=True)
class UserRowProvenance:
    """Authoritative provenance verdict and projected human text for a user-role row."""

    is_synthetic: bool
    human_text: str
    has_merged_human: bool
    explicit_user: bool = False
    is_summary: bool = False


def row_provenance_tag(message: Mapping[str, Any]) -> str:
    """Authoritative producer provenance tag for a single user row before merge."""
    meta = message.get("display_metadata")
    presentation = meta.get(PRESENTATION_KEY) if isinstance(meta, dict) else None
    if presentation == USER_PRESENTATION:
        return "user"
    if presentation == NOTICE_PRESENTATION or message.get("display_kind") in MACHINERY_DISPLAY_KINDS:
        return "notice"
    return "legacy"


def is_delegation_text(text: str) -> bool:
    """Legacy delegation results remain actionable context, not a new task."""
    from session_rules.timestamps import strip_leading_timestamp_prefixes

    return strip_leading_timestamp_prefixes(text.lstrip()).lstrip().startswith("[ASYNC DELEGATION")


def can_fold_user_sources(left: dict, right: dict) -> bool:
    """Keep producer notices out of human history folds, including on store reads.

    A pending todo block belongs to the preceding input, not the reply suffix.
    Existing model-switch and todo wrappers retain their editable merge contract.
    """
    from session_rules.timestamps import strip_leading_timestamp_prefixes
    from session_rules.turns import TODO_INJECTION_HEADER, is_runtime_user_text

    for row in (left, right):
        tag = row_provenance_tag(row)
        if tag == "notice":
            return (row is left and right.get("_todo_snapshot_synthetic") is True
                    and row_provenance_tag(right) == "legacy" and MERGED_TURN_PREFIX not in right
                    and right.get("content", "").startswith(TODO_INJECTION_HEADER))
        text = strip_leading_timestamp_prefixes(row.get("content", "").lstrip()).strip()
        if tag == "legacy" and (row.get("display_kind") == "model_switch" or text.startswith(TODO_INJECTION_HEADER)):
            continue
        # A declared human can quote a notice literally. Do not lose that declaration
        # by absorbing the text into an unlabelled survivor.
        if is_runtime_user_text(text) or is_delegation_text(text):
            return False
    return True


def reconcile_merged_display_identity(
    target: dict[str, Any], absorbed: Mapping[str, Any], *, db_persisted_marker: str,
) -> None:
    """Keep a merged plain user row addressable when a display-marker row precedes it.

    When a display-marker row (e.g. model-switch) merges with a plain user row,
    keeping the marker's ``display_kind`` hides the pair from user-turn indexes used for
    rewind/submit addressing. Drop ``display_kind``, carry the plain row's ``_row_id``,
    retire the marker's own id onto ``_absorbed_row_ids``, and stale the persist marker.
    When both rows carry ``display_kind``, keep the first marker's classification and id.
    """
    if target.get("display_kind") and not absorbed.get("display_kind"):
        marker_row_id = target.get("_row_id")
        target.pop("display_kind", None)
        if absorbed.get("_row_id") is not None:
            if isinstance(marker_row_id, int) and not isinstance(marker_row_id, bool):
                absorbed_ids = target.setdefault("_absorbed_row_ids", [])
                if marker_row_id not in absorbed_ids:
                    absorbed_ids.append(marker_row_id)
            target["_row_id"] = absorbed["_row_id"]
        target.pop(db_persisted_marker, None)


def unhide_merged_reply(target: dict[str, Any], absorbed: Mapping[str, Any]) -> None:
    """A hidden assistant row (interrupt placeholder, silent reply) that took in a visible reply is that reply now:
    it takes the reply's display fields, or a compaction would write the answer back hidden."""
    if target.get("display_kind") != "hidden" or absorbed.get("display_kind") == "hidden":
        return
    for key in ("display_kind", "display_metadata"):
        target.pop(key, None)
        if absorbed.get(key):
            target[key] = absorbed[key]


def merged_text_constituents(message: Mapping[str, Any], content: Any) -> Optional[list[str]]:
    """Return recorded constituent texts of a merged user row, or None when unmerged/malformed."""
    if not isinstance(content, str):
        return None
    from session_rules.turn_spans import span_texts

    parts = span_texts(message, content)
    if parts is not None:
        return parts
    prefix = message.get(MERGED_TURN_PREFIX)
    if isinstance(prefix, str) and prefix and content.startswith(prefix + "\n\n"):
        return [prefix, content[len(prefix) + 2:]]
    return None


def project_human_constituents(
    message: Mapping[str, Any],
    *,
    content_to_text: Callable[[Any], str],
    is_runtime_text: Callable[[Any], bool],
) -> tuple[str, bool, bool]:
    """Return ``(human_text, has_valid_merged_human, has_explicit_user)`` without mutating *message*."""
    content = message.get("content")
    tag = row_provenance_tag(message)
    if tag == "user":
        return content_to_text(content), False, True
    if tag == "notice":
        return "", False, False
    parts = merged_text_constituents(message, content)
    if parts is not None:
        human_text = "\n\n".join(p for p in parts if p.strip() and not is_runtime_text(p))
        return human_text, bool(human_text.strip()), False
    raw = content_to_text(content)
    return ("" if is_runtime_text(raw) else raw), False, False


def classify_user_row_provenance(
    message: Any,
    *,
    is_context_summary: Callable[[Any], bool],
    content_to_text: Callable[[Any], str],
    is_runtime_text: Callable[[Any], bool],
) -> UserRowProvenance:
    """Single authoritative provenance owner for user-role rows across compaction and scaffolding."""
    if not isinstance(message, dict) or message.get("role") != "user":
        return UserRowProvenance(False, "", False, False)
    if is_context_summary(message):
        return UserRowProvenance(True, "", False, False, True)
    human_text, has_merged_human, explicit_user = project_human_constituents(
        message, content_to_text=content_to_text, is_runtime_text=is_runtime_text,
    )
    if has_merged_human:
        return UserRowProvenance(False, human_text, True, explicit_user)
    if explicit_user:
        return UserRowProvenance(False, human_text, False, True)
    if row_provenance_tag(message) == "notice":
        return UserRowProvenance(True, "", False, False)
    is_synth = bool(content_to_text(message.get("content")).strip()) and not human_text.strip()
    return UserRowProvenance(is_synth, "" if is_synth else human_text, False, False)
