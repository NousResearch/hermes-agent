"""Per-turn reply-text ownership, separate from a profile's security hold."""
from contextvars import ContextVar
from typing import Any

# Bound by the admitted execution, not inferred from prompt text or user-row boundaries.
reply_admission: ContextVar[str | None] = ContextVar('reply_admission', default=None)


def silence_held(agent: Any) -> bool:
    """An automation turn that may still end on a silence marker, until a person joins it (``lift_silence_hold``)."""
    return getattr(agent, '_hold_silence_reply', False) is True and getattr(agent, '_silence_hold_lifted', False) is not True


def lift_silence_hold(agent: Any) -> None:
    """The model now has a person's message, so what it writes next answers them and shows as it is written.

    Called where a steer or redirect enters the turn's messages. The response being written when it was
    accepted began without it, and showing that one from the middle would be a fragment. Rows stored
    before this stay with the turn's verdict, and so does a bare silence marker after it."""
    agent._silence_hold_lifted = True


def silence_lifted(agent: Any) -> bool:
    """An automation turn a person joined: its replies show, but it may still end on a silence marker."""
    return getattr(agent, '_hold_silence_reply', False) is True and not silence_held(agent)


def verdict_decides(agent: Any, text: Any, *, progress: bool = False) -> bool:
    """Whether this turn's verdict, still to come, decides if new reply ``text`` may show.

    A silence marker always waits for it. So does everything else in a held turn except ``progress``, words
    written beside tool calls: the bot has something to say and is still at work, sometimes for hours, and
    holding those words left the page blank until the turn ended."""
    if getattr(agent, '_hold_silence_reply', False) is not True:
        return False
    from gateway.response_filters import is_intentional_silence_response
    from session_rules.turns import flatten_message_text
    words = agent._strip_think_blocks(flatten_message_text(text)).strip()
    return is_intentional_silence_response(words) or (silence_held(agent) and not (progress and words))


def row_awaits_verdict(agent: Any, msg: dict) -> bool:
    """``verdict_decides`` for a row about to be stored. A Codex row keeps its progress beside a blank ``content``."""
    if getattr(agent, '_hold_silence_reply', False) is not True:
        return False
    calls = bool(msg.get('tool_calls'))
    text = agent._interim_assistant_visible_text(msg) if calls else ''
    return verdict_decides(agent, text or msg.get('content'), progress=calls)


def reply_held(agent: Any) -> bool:
    """Neither a security hold nor a pending silence decision has previewed the reply."""
    return getattr(agent, '_hold_stream', False) is True or silence_held(agent)


def export_pending_reply(agent: Any, result: Any) -> None:
    """Export the hold's turn identity even when resume rewrote the user boundary."""
    if getattr(agent, '_hold_silence_reply', False) is True and isinstance(result, dict):
        result['silence_turn_id'] = agent._current_turn_id
        result.setdefault('session_id', agent.session_id)
