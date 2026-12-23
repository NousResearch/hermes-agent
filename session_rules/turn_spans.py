"""The constituent layout of a consecutive-user merge survivor (``MERGED_TURN_SPANS``): which text is whose, by uid,
so the persist override replaces exactly the current turn's own text. Standard library and ``session_rules.turns``.
"""

from __future__ import annotations

from typing import Any, Mapping, Optional

from session_rules.turns import (
    ABSORBED_MESSAGE_UIDS, MERGED_DURABLE_ROWS, MERGED_TURN_PREFIX, MERGED_TURN_SPANS, drop_stale_api_content, message_uid_or_none, uid_list,
)


def _span_texts(message: Mapping[str, Any], content: Any) -> Optional[list[str]]:
    spans, texts, pos = message.get(MERGED_TURN_SPANS), [], 0
    if not (isinstance(content, str) and isinstance(spans, list) and spans):
        return None
    for i, span in enumerate(spans):
        if not (isinstance(span, list) and len(span) == 2 and (span[0] is None or isinstance(span[0], str))
                and type(span[1]) is int and span[1] >= 0) or (i and content[pos:pos + 2] != "\n\n"):
            return None
        pos += 2 if i else 0
        texts.append(content[pos:pos + span[1]])
        pos += span[1]
    return texts if pos == len(content) else None


def constituents(message: Mapping[str, Any], content: str) -> list[list]:
    """``message``'s layout before a merge: its recorded spans, else one span. A composite without spans (restored,
    or copied by compaction) is ONE unattributed span: its uids sit at unknown offsets, the turn merged after it not."""
    if _span_texts(message, content) is not None:
        return [list(span) for span in message[MERGED_TURN_SPANS]]
    opaque = uid_list(message.get(ABSORBED_MESSAGE_UIDS)) or MERGED_TURN_PREFIX in message
    return [[None if opaque else message_uid_or_none(message), len(content)]]


def holds_only_durable_turns(message: Mapping[str, Any]) -> bool:
    """True for a fold of user turns that were each already stored under their own uid. The repair stamps the row
    count and the layout; the count goes when an unsaved turn is folded in, so by identity nothing here is unsaved."""
    width = message.get(MERGED_DURABLE_ROWS)
    if type(width) is not int or width < 2 or _span_texts(message, message.get("content")) is None:
        return False
    uids = [span[0] for span in message[MERGED_TURN_SPANS]]
    return all(uids) and len(set(uids)) == len(uids) == width


def splice_turn_constituent(message: Mapping[str, Any], content: Any, replacement: Any,
                            turn_uid: Any) -> Optional[tuple[str, list[list]]]:
    """``(content, spans)`` with exactly the constituent ``turn_uid`` owns replaced by ``replacement`` (an empty one
    drops it), or ``None`` when the layout is unknown or does not name that turn exactly once."""
    texts = _span_texts(message, content)
    if texts is None or not isinstance(replacement, str) or not (isinstance(turn_uid, str) and turn_uid):
        return None
    hits = [i for i, span in enumerate(message[MERGED_TURN_SPANS]) if span[0] == turn_uid]
    if len(hits) != 1:
        return None
    texts[hits[0]] = replacement
    kept = [(span[0], text) for span, text in zip(message[MERGED_TURN_SPANS], texts) if text]
    return "\n\n".join(text for _, text in kept), [[uid, len(text)] for uid, text in kept]


def rewrite_user_content(message: dict[str, Any], content: Any) -> None:
    """Rewrite ``message``'s content (dropping the stale replay sidecars). The constituent layout survives an
    edit confined to one constituent (a todo snapshot folded onto or stripped from it); any other edit makes it
    unknown."""
    old, texts = message.get("content"), _span_texts(message, message.get("content"))
    message["content"] = content
    drop_stale_api_content(message)
    if texts is None or not isinstance(content, str) or not isinstance(old, str):
        message.pop(MERGED_TURN_SPANS, None)
        return
    limit = min(len(old), len(content))
    lo = next((i for i in range(limit) if old[i] != content[i]), limit)
    tail = next((i for i in range(limit - lo) if old[-1 - i] != content[-1 - i]), limit - lo)
    hi, start, spans = len(old) - tail, 0, [list(span) for span in message[MERGED_TURN_SPANS]]
    for span, text in zip(spans, texts):
        if start <= lo and hi <= start + len(text):
            span[1] += len(content) - len(old)
            message[MERGED_TURN_SPANS] = spans
            return
        start += len(text) + 2
    message.pop(MERGED_TURN_SPANS, None)
