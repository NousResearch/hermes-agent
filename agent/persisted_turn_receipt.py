"""``message.complete.persisted_turn``: the committed row addresses of the agent's current turn.

Shared by every host that publishes a turn's completion (the TUI gateway's in-process turn and
the session authority's TurnRunner turn), so a client sees one receipt contract whichever host
ran the turn. Clients key on it to bind a streamed reply to its stored row (``SessionMessage.row_id``)
instead of comparing words.
"""
from __future__ import annotations

from typing import Any, Callable, Collection

from agent.context_compressor import _DB_PERSISTED_MARKER
from session_rules.turns import ABSORBED_MESSAGE_UIDS, message_uid_or_none, uid_list


def committed_row_id(message: Any) -> int | None:
    row_id = message.get("_row_id") if isinstance(message, dict) else None
    return row_id if message.get(_DB_PERSISTED_MARKER) and type(row_id) is int and row_id > 0 else None


def _folds_staged_user(anchor: dict, staged_user: Any) -> bool:
    """The alternation repair merged this turn's stored prompt into ``anchor``, an unanswered row before it.

    Row ids only grow: a compaction that stored the turn again gave ``anchor`` a newer id than the staged
    dict still holds, and that id is then the live address."""
    if (not isinstance(staged_user, dict)
            or message_uid_or_none(staged_user) not in uid_list(anchor.get(ABSORBED_MESSAGE_UIDS))):
        return False
    prompt_id = committed_row_id(staged_user)
    return prompt_id is not None and (committed_row_id(anchor) or 0) <= prompt_id


def _final_row_id(last: dict, raw: Any, status: str) -> int | None:
    # Equality only verifies the structurally selected final row's body: it never selects an identity.
    is_reply = (status == "complete" and last.get("role") == "assistant" and not last.get("tool_calls")
                and last.get("content") == raw)
    return committed_row_id(last) if is_reply else None


def persisted_turn_receipt(
    messages: Any, start: Any, history: list, raw: Any, status: str, *,
    compression_unchanged: bool, prefix_row_matches: Callable[[Any, Any], bool], turn_uids: Collection[str] = (),
    staged_user: Any = None,
) -> dict | None:
    """Report committed row addresses, never a text/timestamp search for a matching turn.

    ``start`` is the agent's persistence cursor (``_persist_user_message_idx``), re-anchored during
    compaction. A partial receipt can address its surviving rows, but cannot retire a client's
    entire streamed turn. Full coverage additionally requires the unchanged pre-turn prefix
    (``prefix_row_matches(history_row, turn_row)`` for every row before ``start``), no compaction
    and no redirected user boundary.

    ``start`` is -1 when a compaction summarized the opening row away (a long turn a
    background completion woke). The turn's output rows are then named by ``turn_uids``, the
    ``message_uid`` of every row it produced; without them a client has no address for the reply
    it streamed and re-draws it below newer turns.

    ``staged_user`` is the turn's own user dict (``agent._current_turn_staged``). The alternation repair
    can fold it into an unanswered pre-turn row (a delivered notice, an earlier ask), which then opens
    the turn. The prompt keeps its own committed row, so the receipt names that one.
    """
    if start == -1 and isinstance(messages, list):
        tail = [m for m in messages if isinstance(m, dict) and m.get("role") != "user" and message_uid_or_none(m) in turn_uids]
        row_ids = [rid for message in tail if (rid := committed_row_id(message)) is not None]
        if not row_ids:
            return None
        final_id = _final_row_id(tail[-1], raw, status)
        return {"row_ids": row_ids, "complete": False,
                **({"final_assistant_row_id": final_id} if final_id is not None else {})}
    if (not isinstance(messages, list) or type(start) is not int or not 0 <= start < len(messages)
            or not isinstance(messages[start], dict) or messages[start].get("role") != "user"):
        return None
    tail = messages[start:]
    folded = _folds_staged_user(tail[0], staged_user)
    if folded:
        tail[0] = staged_user
    anchor_id = committed_row_id(tail[0])
    if not folded and any(before is tail[0] or (anchor_id is not None and anchor_id == committed_row_id(before))
                          for before in history):
        return None  # preflight returned the old transcript, not a new turn
    row_ids = [rid for message in tail if (rid := committed_row_id(message)) is not None]
    if not row_ids:
        return None
    receipt: dict = {"row_ids": row_ids, "complete": False}
    if (user_row_id := committed_row_id(tail[0])) is not None:
        receipt["user_row_id"] = user_row_id
    # Every rendered user row of the turn in order (the prompt, then each steer/redirect row), so a
    # client binds its optimistic bubbles even when the turn holds more than one prompt row. Only a
    # fully committed list is published: a gap would shift every later pairing.
    users = [message for message in tail if message.get("role") == "user" and message.get("display_kind") != "hidden"]
    user_row_ids = [committed_row_id(message) for message in users]
    if users and None not in user_row_ids:
        receipt["user_row_ids"] = user_row_ids
    if (final_id := _final_row_id(tail[-1], raw, status)) is not None:
        receipt["final_assistant_row_id"] = final_id
    prefix_unchanged = not folded and start == len(history) and all(
        prefix_row_matches(before, after) for before, after in zip(history, messages[:start]))
    receipt["complete"] = bool(
        prefix_unchanged and compression_unchanged
        and len(row_ids) == len(tail)
        and sum(message.get("role") == "user" for message in tail) == 1
        and "final_assistant_row_id" in receipt)
    return receipt
