"""``message.complete.persisted_turn``: the committed row addresses of the agent's current turn.

Shared by every host that publishes a turn's completion (the TUI gateway's in-process turn and
the session authority's TurnRunner turn), so a client sees one receipt contract whichever host
ran the turn. Clients key on it to bind a streamed reply to its stored row (``SessionMessage.row_id``)
instead of comparing words.
"""
from __future__ import annotations

from typing import Any, Callable

from agent.context_compressor import _DB_PERSISTED_MARKER


def committed_row_id(message: Any) -> int | None:
    row_id = message.get("_row_id") if isinstance(message, dict) else None
    return row_id if message.get(_DB_PERSISTED_MARKER) and type(row_id) is int and row_id > 0 else None


def _visible_text(text: str) -> str:
    """The pipeline's visible-text form: reasoning blocks removed, trimmed.

    The two storage boundaries normalise differently — ``build_assistant_message``
    (``agent/chat_completion_helpers.py``, chat path) stores
    ``redact_assistant_reply(_strip_think_blocks(content).strip())`` while
    ``_redact_projected_assistant_row`` (``agent/codex_runtime.py``, codex path) stores
    ``redact_assistant_reply(content)`` as written. Comparing raw bytes only ever matched
    the latter, so a reply carrying reasoning — or merely a trailing newline, which is the
    common case — lost its final-row id on the chat path and the client repainted it.

    ``strip_think_blocks`` takes an unused ``agent`` parameter, so ``None`` is safe here.
    A failure to normalise leaves the text as given, which stays fail-closed below.
    """
    try:
        from agent.agent_runtime_helpers import strip_think_blocks

        text = strip_think_blocks(None, text)
    except Exception:
        pass
    return text.strip()


def _same_stored_body(stored: Any, raw: Any) -> bool:
    """Whether the stored final row and the delivered reply are the same body.

    Byte equality is the normal case. The storage-boundary scrub may mask a value in the
    stored copy while the delivered copy keeps the original text, so a masked value must
    still identify the same row: compare the stored text against the scrubbed delivered
    text too. A body that differs for any other reason stays unequal.

    The comparison scrubs through ``redact_assistant_reply`` — the SAME helper the
    storage boundary uses — and accepts the visible-text form the chat path stores as
    well as the raw form the codex path stores. Scrubbing with different flags makes the
    two sides drift: ``redact_assistant_reply`` honours the phone-number opt-in
    (``security.redact_phone_numbers: false``) while a default ``redact_sensitive_text``
    call does not, so on such a deployment the two sides produced different bytes for the
    same reply (a masked E.164 number), the comparison failed, and the receipt dropped its
    final-row id. Going through the one helper means they cannot drift apart again.

    Fail-closed: a body that differs for any other reason stays unequal, a failure to
    scrub is a failure to match, and the stored text must equal exactly one of the forms
    the pipeline produces — never a canonicalised comparison that would admit a different
    body that merely normalises to the same thing.
    """
    if not isinstance(stored, str) or not isinstance(raw, str):
        return stored == raw
    if stored == raw:
        return True
    try:
        from agent.redact_phone_policy import redact_assistant_reply

        return stored == redact_assistant_reply(raw) or stored == redact_assistant_reply(_visible_text(raw))
    except Exception:
        return False


def persisted_turn_receipt(
    messages: Any, start: Any, history: list, raw: Any, status: str, *,
    compression_unchanged: bool, prefix_row_matches: Callable[[Any, Any], bool],
) -> dict | None:
    """Report committed row addresses, never a text/timestamp search for a matching turn.

    ``start`` is the agent's persistence cursor (``_persist_user_message_idx``), re-anchored during
    compaction. A partial receipt can address its surviving rows, but cannot retire a client's
    entire streamed turn. Full coverage additionally requires the unchanged pre-turn prefix
    (``prefix_row_matches(history_row, turn_row)`` for every row before ``start``), no compaction
    and no redirected user boundary.
    """
    if (not isinstance(messages, list) or type(start) is not int or not 0 <= start < len(messages)
            or not isinstance(messages[start], dict) or messages[start].get("role") != "user"):
        return None
    tail = messages[start:]
    anchor_id = committed_row_id(tail[0])
    if any(before is tail[0] or (anchor_id is not None and anchor_id == committed_row_id(before))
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
    last = tail[-1]
    # Equality only verifies the structurally selected final row's body: it never selects an identity.
    if (status == "complete" and last.get("role") == "assistant" and not last.get("tool_calls")
            and _same_stored_body(last.get("content"), raw)
            and (final_id := committed_row_id(last)) is not None):
        receipt["final_assistant_row_id"] = final_id
    prefix_unchanged = start == len(history) and all(
        prefix_row_matches(before, after) for before, after in zip(history, messages[:start]))
    receipt["complete"] = bool(
        prefix_unchanged and compression_unchanged
        and len(row_ids) == len(tail)
        and sum(message.get("role") == "user" for message in tail) == 1
        and "final_assistant_row_id" in receipt)
    return receipt
