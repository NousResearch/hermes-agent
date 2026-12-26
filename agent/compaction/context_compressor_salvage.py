"""Transcript salvage, checkpoint shadowing, watermark and persistence-marker helpers for ``agent/compaction/``."""

from __future__ import annotations

from typing import Any, Optional

from agent.compaction.context_compressor_tail import elide_keeping_skill_safety_rule
from agent.compaction.context_compressor_tool_summaries import _PRUNED_TOOL_PLACEHOLDER, _PRUNE_MIN_CHARS
from agent.model_metadata import estimate_messages_tokens_rough
from persistence.workers.vocabulary import PROACTIVE_PRUNE_COLD_CREDIT_MODEL_CONFIG_KEY, PROACTIVE_PRUNE_REARM_MODEL_CONFIG_KEY
from session_rules.checkpoints import newest_checkpoint_carrier, without_checkpoints
from session_rules.turns import (
    COMPRESSED_SUMMARY_METADATA_KEY,
    _DB_PERSISTED_MARKER,
    _MERGED_PRIOR_CONTEXT_HEADER,
    _SUMMARY_END_MARKER,
)

# Carried-forward tail rows archive as rewind-style (active=0, compacted=0) so
# they don't duplicate live copies in recall; never persisted (unknown column).
_COMPACTION_TAIL_MARKER = "_compaction_tail"
PROACTIVE_PRUNE_MODEL_CONFIG_CLEAR = {
    PROACTIVE_PRUNE_REARM_MODEL_CONFIG_KEY: None,
    PROACTIVE_PRUNE_COLD_CREDIT_MODEL_CONFIG_KEY: None,
}
_NO_USER_TASK_SENTINEL = "None. This session contains no user-authored turns."

# Sidecars whose shadowed compaction checkpoints are dropped from stale turns.
_STALE_REPLAY_PRUNE_KEYS = ("codex_reasoning_items",)

_SALVAGE_SUMMARY_MAX_CHARS = 8_000
_SALVAGE_KEEP_RECENT_TOOLS = 2


def _last_index_with_role(messages: list[dict[str, Any]], role: str) -> int:
    """Index of the newest dict message with ``role``, or -1."""
    return max((i for i, m in enumerate(messages) if isinstance(m, dict) and m.get("role") == role), default=-1)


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


def _strip_persistence_markers(messages: list[dict[str, Any]]) -> None:
    """Enforce the invariant: no assembled message carries a persistence marker."""
    for msg in messages:
        if isinstance(msg, dict):
            msg.pop(_DB_PERSISTED_MARKER, None)


class StaleHeldHistory(RuntimeError):
    """The history a lease-less rewrite holds is no longer the session's live generation."""


def _archive_watermark_for(
    session_db: Any,
    session_id: str,
    held: list[dict[str, Any]],
    start_watermark: Optional[int] = None,
    *,
    persistence: Any = None,
) -> Optional[int]:
    """The archive watermark for a commit that rewrites the history this process holds."""
    if persistence is not None:
        if start_watermark is None:
            start_watermark = int(persistence.messages.active_watermark(session_id).last_active or 0)
    else:
        watermark_of = getattr(session_db, "get_active_message_watermark", None)
        if not callable(watermark_of) or not callable(getattr(session_db, "get_message_role", None)):
            return None
        if start_watermark is None:
            start_watermark = watermark_of(session_id)
    from agent.compaction.conversation_compression_watermark import held_archive_watermark

    return held_archive_watermark(
        session_db,
        session_id,
        start_watermark,
        held,
        stale_raises=True,
        persistence=persistence,
    )


def stamp_db_persisted_markers(messages: list[dict[str, Any]]) -> None:
    """Fulfil the post-commit contract of ``SessionDB.archive_and_compact()``."""
    for msg in messages:
        if isinstance(msg, dict):
            msg[_DB_PERSISTED_MARKER] = True


def _set_sidecar(msg: dict[str, Any], key: str, kept: list[Any]) -> None:
    """Filter items, never leave an empty sidecar behind."""
    if kept:
        msg[key] = kept
    else:
        msg.pop(key, None)


def drop_shadowed_checkpoints(
    messages: list[dict[str, Any]],
    key: str = "codex_reasoning_items",
    *,
    before: Optional[int] = None,
) -> list[int]:
    """Drop ``type: "compaction"`` items from every assistant row older than the newest carrier."""
    newest = newest_checkpoint_carrier(messages, key)
    stop = newest if before is None else min(newest, before)
    rewritten: list[int] = []
    for i in range(max(stop, 0)):
        msg = messages[i]
        if not isinstance(msg, dict) or msg.get("role") != "assistant":
            continue
        items = msg.get(key)
        kept = without_checkpoints(items)
        if kept is None:
            continue
        _set_sidecar(msg, key, kept)
        rewritten.append(i)
    return rewritten


def _prune_stale_reasoning_replay(messages: list[dict[str, Any]]) -> int:
    """Drop shadowed ``type: "compaction"`` checkpoints from assistant turns older than the active one."""
    last_user_idx = _last_index_with_role(messages, "user")
    if last_user_idx < 0:
        return 0
    pruned = set()
    for key in _STALE_REPLAY_PRUNE_KEYS:
        pruned.update(drop_shadowed_checkpoints(messages, key, before=last_user_idx))
    return len(pruned)


def _looks_like_compaction_summary(msg: dict[str, Any], content: str) -> bool:
    role = msg.get("role")
    if (
        not content.rstrip().endswith(_SUMMARY_END_MARKER)
        or content.startswith(_MERGED_PRIOR_CONTEXT_HEADER)
        or role == "tool"
        or (role in ("user", "assistant") and not msg.get(COMPRESSED_SUMMARY_METADATA_KEY))
    ):
        return False
    head = content[:280]
    return bool(msg.get(COMPRESSED_SUMMARY_METADATA_KEY)) or "CONTEXT COMPACTION" in head or "Conversation Summary" in head


def _salvage_reduce_todo_snapshot(out: list[dict[str, Any]]) -> None:
    """Last-resort shrink: drop the synthetic todo snapshot, keeping only a pruned-skill reload notice if present."""
    from agent.conversation_compression import _PRUNED_SKILL_RELOAD_NOTICE_HEADER

    for i in range(len(out) - 1, -1, -1):
        msg = out[i]
        if not isinstance(msg, dict) or not (msg.get("_todo_snapshot_synthetic") and msg.get("role") == "user"):
            continue
        content = msg.get("content")
        notice_idx = content.find(_PRUNED_SKILL_RELOAD_NOTICE_HEADER) if isinstance(content, str) else -1
        if isinstance(content, str) and notice_idx >= 0:
            msg["content"] = content[notice_idx:]
        else:
            del out[i]
        return


def salvage_grown_transcript(
    original: list[dict[str, Any]],
    candidate: list[dict[str, Any]],
    budget: Optional[int] = None,
) -> Optional[list[dict[str, Any]]]:
    """Mechanically shrink a compression candidate (copies, cheapest loss first); ``None`` unless strictly smaller."""
    if not candidate or not original:
        return None
    if budget is None:
        budget = estimate_messages_tokens_rough(original)
    if budget <= 0:
        return None

    out = [dict(msg) if isinstance(msg, dict) else msg for msg in candidate]
    tool_indices = [i for i, msg in enumerate(out) if isinstance(msg, dict) and msg.get("role") == "tool"]
    keep_tools = set(tool_indices[-_SALVAGE_KEEP_RECENT_TOOLS:])
    for index, msg in enumerate(out):
        if not isinstance(msg, dict):
            continue
        if msg.get("role") == "tool" and index not in keep_tools:
            content = msg.get("content")
            if isinstance(content, str) and len(content) > _PRUNE_MIN_CHARS:
                msg["content"] = _PRUNED_TOOL_PLACEHOLDER
        content = msg.get("content")
        if (
            isinstance(content, str)
            and len(content) > _SALVAGE_SUMMARY_MAX_CHARS
            and _looks_like_compaction_summary(msg, content)
        ):
            msg["content"] = (
                elide_keeping_skill_safety_rule(content, _SALVAGE_SUMMARY_MAX_CHARS) + "\n\n" + _SUMMARY_END_MARKER
            )
    _prune_stale_reasoning_replay(out)
    if estimate_messages_tokens_rough(out) >= budget:
        _salvage_reduce_todo_snapshot(out)
    has_user = any(isinstance(message, dict) and message.get("role") == "user" for message in out)
    return out if has_user and estimate_messages_tokens_rough(out) < budget else None
