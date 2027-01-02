"""Ownership of the staged turn across trusted transcript edits."""

from copy import deepcopy
from typing import Any


PERSIST_USER_ANCHOR = "_persist_user_message_anchor"
PERSIST_USER_ANCHOR_ROW = "_persist_user_message_anchor_row"


def note_persist_user_anchor(agent, messages: list) -> None:
    """Freeze the complete turn payload; unknown ownership must never authorize a rewrite."""
    idx = getattr(agent, "_persist_user_message_idx", None)
    msg = messages[idx] if isinstance(idx, int) and 0 <= idx < len(messages) else None
    owner = msg if isinstance(msg, dict) and msg.get("role") == "user" else None
    content = owner.get("content") if owner is not None else None
    # None is reserved for legacy callers that never stage an anchor. An unresolvable staged row
    # gets a non-payload sentinel instead, so losing the row fails closed.
    agent._persist_user_message_anchor = deepcopy(content) if isinstance(content, (str, list)) else object()
    agent._persist_user_message_anchor_row = owner


def _same_turn_row(agent, msg: dict) -> bool:
    """Compaction copies live rows. Only the staged turn's uid can identify such a copy."""
    owner = getattr(agent, PERSIST_USER_ANCHOR_ROW, None)
    uid = getattr(agent, "_current_turn_message_uid", None)
    return owner is msg or (isinstance(owner, dict) and isinstance(uid, str) and bool(uid)
                            and owner.get("message_uid") == uid == msg.get("message_uid"))


def refresh_persist_user_anchor(agent, msg: dict, previous_content: Any) -> None:
    """Carry ownership only across an in-place Hermes mutation of the owned row's frozen payload."""
    anchor = getattr(agent, PERSIST_USER_ANCHOR, None)
    if anchor is None or not _same_turn_row(agent, msg) or anchor != previous_content:
        return
    agent._persist_user_message_anchor = deepcopy(msg.get("content"))
    agent._persist_user_message_anchor_row = msg


def adopt_persist_user_anchor(agent, target: dict, source: dict) -> None:
    """Transfer ownership when a merge absorbs the unchanged current-turn row."""
    anchor = getattr(agent, PERSIST_USER_ANCHOR, None)
    if anchor is None or not _same_turn_row(agent, source) or anchor != source.get("content"):
        return
    agent._persist_user_message_anchor = deepcopy(target.get("content"))
    agent._persist_user_message_anchor_row = target


def owns_persist_user_row(agent, msg: dict) -> bool:
    """Unstaged callers use the old index contract; a staged payload also needs its original row or a uid-preserving copy."""
    anchor = getattr(agent, PERSIST_USER_ANCHOR, None)
    return anchor is None or (_same_turn_row(agent, msg) and anchor == msg.get("content"))


def merged_persist_user_anchor(agent, target: dict, source: dict, before: str) -> None:
    """Only a unique current-turn span allows cleaning a survivor without erasing its new suffix."""
    if _same_turn_row(agent, target):
        from session_rules.turn_spans import splice_turn_constituent

        uid = getattr(agent, "_current_turn_message_uid", None)
        if splice_turn_constituent(target, target["content"], "", uid) is not None:
            refresh_persist_user_anchor(agent, target, before)
    else:
        adopt_persist_user_anchor(agent, target, source)


def record_merged_spans(prev: dict, msg: dict, prev_content: str, new_content: str) -> None:
    """Capture constituent identities before the merge changes either payload."""
    from session_rules.turns import MERGED_TURN_SPANS
    from session_rules.turn_spans import constituents
    layout = (constituents(prev, prev_content) if prev_content else []) + (
        constituents(msg, new_content) if new_content else [])
    if any(u for u, _ in layout):
        prev[MERGED_TURN_SPANS] = layout
    else:
        prev.pop(MERGED_TURN_SPANS, None)
