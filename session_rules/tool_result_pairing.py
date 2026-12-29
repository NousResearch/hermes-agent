"""Which assistant call each tool result answers: the one pairing rule compaction and archiving share.

``tool_call_id`` is not unique across a transcript: llama.cpp reuses one constant id, other providers
restart ``call_0`` each turn, and a resumed history can repeat an id. A whole-transcript ``id -> call``
map labels an older result with whichever call reused the id last, so the summarizer reads the wrong
command and an archive read-back skips the result's own original. Each result therefore pairs with the
NEAREST PRECEDING assistant call carrying any alias of its id (``call_id`` / ``id`` /
``response_item_id`` / a ``call_id|item_id`` bridge composite).
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Any

ToolPosition = tuple[int, int]  # assistant row, slot in tool_calls
UNPAIRED: tuple[str, str] = ("unknown", "")


def _field(obj: Any, key: str) -> Any:
    return obj.get(key) if isinstance(obj, dict) else getattr(obj, key, None)


def _folded_results(messages: Sequence[Any], row: int) -> dict[int, ToolPosition]:
    """Replay can fold several calls carrying one provider id into a single assistant row."""
    from session_rules.recovery import tool_run_end
    from session_rules.tool_result_order import _call_slots
    from session_rules.turns import TOOL_CALL_UID, TOOL_CALL_UIDS, ordered_tool_call_uids

    assistant = messages[row]
    start = row + 1
    run = list(messages[start:tool_run_end(messages, start)])
    slots = _call_slots(assistant, run)
    if not slots:
        return {}
    # A lone receipt may be all that survived. Its name alone cannot establish an occurrence.
    if len(run) == 1:
        uid = run[0].get(TOOL_CALL_UID)
        if not uid or uid != ordered_tool_call_uids(assistant["tool_calls"], assistant.get(TOOL_CALL_UIDS))[slots[0]]:
            return {}
    return {i: (row, slot) for i, slot in enumerate(slots, start)}


def tool_result_positions(messages: Sequence[Any]) -> dict[int, ToolPosition]:
    """Resolve each result to one call in the latest matching assistant row of this turn."""
    from session_rules.turns import tool_call_id_variants, tool_result_id_variants

    latest: dict[str, tuple[int, int | None]] = {}
    positions: dict[int, ToolPosition] = {}
    batch: int | None = None
    for i, msg in enumerate(messages):
        role = msg.get("role") if isinstance(msg, dict) else None
        if role == "user":
            latest.clear()
        if role == "assistant":
            batch = i
            for slot, tc in enumerate(msg.get("tool_calls") or ()):
                for key in tool_call_id_variants(tc):
                    # Parallel calls can share one alias. It shadows older rows but cannot pick a slot.
                    previous = latest.get(key)
                    latest[key] = (i, None if previous and previous[0] == i else slot)
        elif role == "tool":
            aliases = tool_result_id_variants(msg.get("tool_call_id"))
            matches = [latest[key] for key in aliases if key in latest]
            newest = max((row for row, _ in matches), default=-1)
            slots = {slot for row, slot in matches if row == newest and slot is not None}
            if len(slots) == 1:
                positions[i] = (newest, slots.pop())
            elif not slots and newest == batch:
                # Only an unresolved alias needs replay's full matching pass, once per adjacent run.
                positions.update(_folded_results(messages, newest))
                batch = None
        else:
            batch = None
    return positions


def calls_for_rows(messages: list[Any]) -> list[tuple[str, str]]:
    """Index-aligned (name, raw arguments) for paired results, UNPAIRED for every other row."""
    out = [UNPAIRED] * len(messages)
    for i, (row, slot) in tool_result_positions(messages).items():
        fn = _field(messages[row]["tool_calls"][slot], "function")
        name = _field(fn, "name") or "unknown"
        args = _field(fn, "arguments") or ""
        out[i] = (str(name), args if isinstance(args, str) else json.dumps(args, default=str))
    return out
