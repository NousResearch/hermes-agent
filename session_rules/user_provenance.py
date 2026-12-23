"""Read-only constituent projection and authoritative provenance owner for user rows (stdlib only).

Splits consecutive-user merge survivors along their recorded ``_merged_turn_provenance``,
``_merged_turn_spans``, or ``_merged_turn_prefix`` boundaries without mutating the row.
Explicit producer provenance (``user`` vs ``notice``) is recorded per constituent before
merge and always takes precedence over text-prefix heuristics; unlabelled legacy rows
fall back to runtime text classification.
"""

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
MERGED_TURN_PROVENANCE = "_merged_turn_provenance"
_VALID_PROVENANCE_TAGS = frozenset({"user", "notice", "legacy"})
EXTRA_RUNTIME_USER_PREFIXES = (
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


def _provenance_parts(message: Mapping[str, Any], content: Any) -> Optional[list[tuple[str, str]]]:
    """Return ``[(text, tag), ...]`` when ``_merged_turn_provenance`` validly tiles *content*."""
    if not isinstance(content, str):
        return None
    entries = message.get(MERGED_TURN_PROVENANCE)
    if not (isinstance(entries, list) and entries):
        return None
    parts: list[tuple[str, str]] = []
    pos = 0
    for i, entry in enumerate(entries):
        if (
            not (isinstance(entry, list) and len(entry) == 2 and type(entry[0]) is int
                 and entry[0] >= 0 and isinstance(entry[1], str) and entry[1] in _VALID_PROVENANCE_TAGS)
            or (i and content[pos:pos + 2] != "\n\n")
        ):
            return None
        pos += 2 if i else 0
        parts.append((content[pos:pos + entry[0]], entry[1]))
        pos += entry[0]
    return parts if pos == len(content) else None


def constituent_provenance_entries(message: Mapping[str, Any], content: str) -> list[list[Any]]:
    """Return ``[[length, tag], ...]`` for *message* before consecutive-user merge."""
    existing = _provenance_parts(message, content)
    if existing is not None:
        return [[len(part), tag] for part, tag in existing]
    return [[len(content), row_provenance_tag(message)]]


def record_merged_provenance(
    target: dict[str, Any], prev_content: str, absorbed: Mapping[str, Any], new_content: str,
) -> None:
    """Stamp per-constituent authoritative producer provenance on *target* before merge rewrites it."""
    prov_layout = (constituent_provenance_entries(target, prev_content) if prev_content else []) + (
        constituent_provenance_entries(absorbed, new_content) if new_content else [])
    if len(prov_layout) >= 2 or any(tag != "legacy" for _, tag in prov_layout):
        target[MERGED_TURN_PROVENANCE] = prov_layout
    else:
        target.pop(MERGED_TURN_PROVENANCE, None)


def reconcile_merged_display_identity(
    target: dict[str, Any], absorbed: Mapping[str, Any], *, db_persisted_marker: str,
) -> None:
    """Keep a merged plain user row addressable when a display-marker row precedes it.

    When a display-marker row (e.g. model-switch or notice) merges with a plain user row,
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


def merged_text_constituents(message: Mapping[str, Any], content: Any) -> Optional[list[str]]:
    """Return recorded constituent texts of a merged user row, or None when unmerged/malformed."""
    if not isinstance(content, str):
        return None
    spans = message.get(MERGED_TURN_SPANS)
    if isinstance(spans, list) and spans:
        parts, pos = [], 0
        for i, span in enumerate(spans):
            if not (isinstance(span, list) and len(span) == 2 and (span[0] is None or isinstance(span[0], str))
                    and type(span[1]) is int and span[1] >= 0) or (i and content[pos:pos + 2] != "\n\n"):
                parts = None
                break
            pos += 2 if i else 0
            parts.append(content[pos:pos + span[1]])
            pos += span[1]
        if parts is not None and pos == len(content):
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
    tagged = _provenance_parts(message, content)
    if tagged is not None:
        kept: list[str] = []
        has_user = False
        for part, tag in tagged:
            if not part.strip():
                continue
            if tag == "user":
                kept.append(part)
                has_user = True
            elif tag == "legacy" and not is_runtime_text(part):
                kept.append(part)
        human_text = "\n\n".join(kept)
        return human_text, bool(human_text.strip()), has_user
    parts = merged_text_constituents(message, content)
    if parts is not None:
        human_text = "\n\n".join(p for p in parts if p.strip() and not is_runtime_text(p))
        return human_text, bool(human_text.strip()), False
    tag = row_provenance_tag(message)
    raw = content_to_text(content)
    if tag == "user":
        return raw, False, True
    if tag == "notice":
        return "", False, False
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
