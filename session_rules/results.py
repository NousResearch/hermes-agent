"""The turn-result rules the store applies when it stores a settled admission's result: the current-turn projection of an agent result and the anchor search it falls back on.

Standard library and the sibling ``session_rules`` modules only.
"""

from __future__ import annotations

from typing import Any

from session_rules.turns import (
    ABSORBED_MESSAGE_UIDS, MERGED_TURN_SPANS, PARTIAL_FAILED_TURN_NOTICE, STEER_DISPLAY_KIND, TURN_TOKEN,
    message_uid_or_none, turn_row_index, uid_list, user_originated_turn_view,
)


# The agent and gateway write these transcript boundaries, never provider error details.
# Display and listing reads must agree on exact bodies stored before the writers typed them.
FAILED_TURN_NOTICE = (
    "Your request was not processed. Send it again if you still want me to carry it out."
)
# A turn no person sent (a cron run, a process completion, a webhook delivery) lost across a gateway
# restart, or fenced inside the running owner (a lost managed worker): it settles interrupted and is
# never re-run, so nobody is asked to resend it (#134889 GW-10). Neutral: not every path restarted.
AUTOMATION_INTERRUPTED_NOTICE = (
    "An automated delivery was interrupted and was not run again. Some "
    "actions may already have run; verify their effects."
)
# A person's chat message (Telegram, Discord, Slack, ...) whose turn was lost, across an unclean restart
# or inside the running owner (a lost managed worker): it settles interrupted, is never re-run, and the
# chat is told so and keeps going (#164405). Names no cause: the settlement does not know which it was.
LOST_CHAT_TURN_NOTICE = (
    "An earlier request in this chat was interrupted before Hermes finished it. It will not be run "
    "again. It may have partly run: check what it did before you send it again. The conversation is "
    "not paused, so your next message runs normally."
)
# The wording stored before the notice stopped blaming a restart; matched on read, never written.
_STORED_LOST_CHAT_TURN_NOTICE = (
    "Hermes restarted before it finished your last message, so that request was stopped and will "
    "not be run again. It may have partly run: check what it did before you send it again. The "
    "conversation is not paused, so your next message runs normally."
)
UNTYPED_FAILED_TURN_NOTICES = (
    FAILED_TURN_NOTICE, PARTIAL_FAILED_TURN_NOTICE, AUTOMATION_INTERRUPTED_NOTICE, LOST_CHAT_TURN_NOTICE,
    _STORED_LOST_CHAT_TURN_NOTICE,
)


def reanchor_current_turn_user_idx(messages: list[Any], user_message: Any) -> int:
    """Locate this turn's user message after compaction rebuilt ``messages``.

    Prefers the LAST user message whose content exactly matches this turn's text, else
    the last user-originated turn; compaction handoffs are never the fallback.
    Returns -1 when there is no user-originated message.

    Compression replaces list entries with fresh copies (and may append a todo-snapshot user message or a
    restored user turn AFTER the surviving copy of the current turn's message), so a pre-compression index
    is meaningless. Prefer the LAST user message whose content exactly matches this turn's text — the
    surviving copy in the common case — so the injection stamp and the #48677 persist override can't land on
    a todo-snapshot or historical row. Fall back to the last *user-originated* turn when no exact match
    survives (merge-summary-into-tail rewrites the content but the trackers still need a live anchor).
    Compaction handoffs must never become the fallback anchor (#80622) — they are reference-only
    scaffolding, not the active ask.
    """
    fallback = -1
    for i in range(len(messages) - 1, -1, -1):
        msg = messages[i]
        if not (isinstance(msg, dict) and msg.get("role") == "user"):
            continue
        # A /steer row is delivered inside a turn, after its tool results, so it started
        # none: a result suffix cut at it drops the turn's earlier rows.
        if msg.get("display_kind") == STEER_DISPLAY_KIND:
            continue
        # Typed synthetic current events keep their persistence anchor when raw
        # content is unchanged; not eligible for the human-only fallback below.
        if msg.get("content") == user_message:
            return i
        live_view = user_originated_turn_view(msg)
        if live_view is None:
            continue
        if live_view.get("content") == user_message:
            return i
        # Prefer a real human turn over a synthetic handoff / continuation marker
        # when the exact content was rewritten by merge-into-tail.
        if fallback < 0:
            fallback = i
    return fallback


def result_turn_start(value: dict, user_message: Any) -> tuple[int, int | None]:
    """``(start, user_row)``: where this turn's output begins in ``value['messages']`` and its proven user row (or None).

    A producer that staged the turn names it (``current_turn_message_uid``) and every uid it issued this turn
    (``current_turn_message_uids``): the row holding the turn's uid, and when no row does (compaction summarized it,
    a context engine dropped the uids) the first row carrying a uid this turn issued, so its tool calls, results and
    intermediate text survive; with none of those either, only the final reply. Never a row found by text. A producer without it (older, or no staged identity) keeps the exported index, else
    the text re-anchor (``user_row`` None and ``start`` 0 when even that finds nothing)."""
    messages = value.get('messages') or []
    # A policy refusal returns clean pre-turn history, not a new assistant reply.
    if value.get('failure_reason') == 'content_policy_blocked':
        return len(messages), None
    if isinstance(uid := value.get('current_turn_message_uid'), str) and uid:
        if (found := turn_row_index(messages, uid)) >= 0:
            return found + 1, found
        # The opening row is gone: this turn's output starts at the first row whose uid this turn issued.
        issued = {u for u in value.get('current_turn_message_uids') or () if isinstance(u, str)} | {uid}
        for i, msg in enumerate(messages):
            if isinstance(msg, dict) and (
                    message_uid_or_none(msg) in issued or not issued.isdisjoint(uid_list(msg.get(ABSORBED_MESSAGE_UIDS)))):
                return i, None
        last = messages[-1] if messages else None
        return len(messages) - (isinstance(last, dict) and last.get('role') == 'assistant'), None
    if (anchor := current_turn_user_index(value, messages)) is None:
        anchor = reanchor_current_turn_user_idx(messages, user_message)
    return anchor + 1, anchor if anchor >= 0 else None


LIVE_TURN_KEYS = frozenset({MERGED_TURN_SPANS, TURN_TOKEN})  # in-memory turn bookkeeping, never stored


def without_live_turn_keys(messages: list) -> list:
    """Copies of the rows a stored result keeps, without the in-memory turn bookkeeping (live rows untouched)."""
    return [{k: v for k, v in m.items() if k not in LIVE_TURN_KEYS} if isinstance(m, dict) and LIVE_TURN_KEYS & m.keys()
            else m for m in messages]


def current_turn_user_index(result, messages) -> int | None:
    """Return the exported user anchor if it still points at a non-steer user row, without guessing."""
    anchor = result.get('current_turn_user_idx')
    if (type(anchor) is int and 0 <= anchor < len(messages)
            and isinstance(messages[anchor], dict) and messages[anchor].get('role') == 'user'
            and messages[anchor].get('display_kind') != STEER_DISPLAY_KIND):
        return anchor
    return None


def compact_result(result, *, user_message=None):
    """Retain replay/accounting and current-turn API output, never cumulative history."""
    result = dict(result)
    value = result.get('result')
    if not isinstance(value, dict):
        return result
    value = dict(value)
    # The tool schema list rides every turn result for in-process transcript logging; it is the
    # same session-wide copy each turn (tens of KB, more with MCP) and no stored-result reader uses it.
    value.pop('tools', None)
    messages = value.get('messages')
    if isinstance(messages, list):
        # Agent results include all previous turns. APIs only project this turn's
        # assistant/tool suffix; previous_response_id stores its own history. Compression
        # is the exception: its replacement snapshot is the only immutable record of the
        # rewritten prefix for this turn. A later live transcript may include a successor.
        value['messages'] = messages = without_live_turn_keys(messages)
        if not value.get('_compressed') and not value.get('_messages_are_turn_suffix'):
            start, anchor = result_turn_start(value, user_message)
            value['messages'] = messages[start:]
            if anchor is not None and isinstance(messages[anchor], dict) and messages[anchor].get('api_content'):
                # The user row as the model saw it (memory prefetch, plugin context): a chained
                # Responses turn replays it instead of a row rebuilt from the raw request text.
                value['_turn_user_row'] = {k: messages[anchor][k] for k in ('role', 'content', 'api_content')}
            # Recovery/verification nudges are later user-role rows within this same turn.
            # Consumers must not infer a new boundary from them after the real anchor is gone.
            value['_messages_are_turn_suffix'] = True
            value.pop('current_turn_user_idx', None)
            value.pop('current_turn_message_uid', None)
            value.pop('current_turn_message_uids', None)
    result['result'] = value
    return result
