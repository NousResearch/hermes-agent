"""Which assistant call each tool result answers: the one pairing rule compaction and archiving share.

``tool_call_id`` is not unique across a transcript: llama.cpp reuses one constant id, other providers
restart ``call_0`` each turn, and a resumed history can repeat an id. A whole-transcript ``id -> call``
map labels an older result with whichever call reused the id last, so the summarizer reads the wrong
command and an archive read-back skips the result's own original. Each result therefore pairs with the
NEAREST PRECEDING assistant call carrying any alias of its id (``call_id`` / ``id`` /
``response_item_id`` / a ``call_id|item_id`` bridge composite).

Calls of ONE assistant row can share an id too. Then the result's occurrence uid and tool name decide
(``session_rules.recovery``'s ownership rules), never its position: replies are stored as they finish and
some never arrive. What they leave open stays open, since a lost write labelled as its sibling read loses the
marker that it may have run, and its only full text is not archived.
"""

from __future__ import annotations

import json
from collections.abc import Iterator, Sequence
from typing import Any

ToolPosition = tuple[int, int]  # assistant row, slot in tool_calls
UNPAIRED: tuple[str, str] = ("unknown", "")


def _field(obj: Any, key: str) -> Any:
    return obj.get(key) if isinstance(obj, dict) else getattr(obj, key, None)


def _label(tc: Any) -> tuple[str, str]:
    fn = _field(tc, "function")
    args = _field(fn, "arguments") or ""
    return str(_field(fn, "name") or "unknown"), args if isinstance(args, str) else json.dumps(args, default=str)


def possible_calls(calls: list[Any], uids: list[Any], result: dict[str, Any]) -> list[int]:
    """Which of *calls*, all carrying *result*'s id, it can answer: its uid, tool name and full alias decide, never
    its position. Several left means the row does not say which; none means it contradicts them all."""
    from session_rules.recovery import _call_names, _matching_call_indices
    from session_rules.turns import coalesce_tool_call_id, tool_call_id_variants

    return _matching_call_indices(
        result, [tool_call_id_variants(tc) for tc in calls], uids,
        call_primary_ids=[coalesce_tool_call_id(tc) for tc in calls], call_names=[_call_names(tc) for tc in calls],
    )


def _shared_label(calls: list[Any], hits: list[int]) -> tuple[str, str]:
    """Only the name and arguments that all remaining calls agree on are certain."""
    names, arguments = zip(*(_label(calls[i]) for i in hits))
    if len(set(names)) > 1:
        return UNPAIRED
    return names[0], arguments[0] if len(set(arguments)) == 1 else ""


def _result_matches(messages: Sequence[Any], *, for_summary: bool) -> Iterator[tuple[int, int, list[int]]]:
    """Yield each result index, its owning assistant row and the possible call slots in that row."""
    from session_rules.turns import TOOL_CALL_UIDS, ordered_tool_call_uids, tool_call_id_variants, tool_result_id_variants

    # alias -> (index of its newest assistant row, the calls there)
    latest: dict[str, tuple[int, list[int]]] = {}
    for at, msg in enumerate(messages):
        role = msg.get("role") if isinstance(msg, dict) else None
        if for_summary and role == "user":
            latest.clear()
        if role == "tool":
            raw_id = msg.get("tool_call_id")
            # The id as stored wins; else the newest row naming a part of it, its parts in a fixed order only within
            # one row (a set of strings iterates differently per process).
            hits = [latest[v] for v in sorted(tool_result_id_variants(raw_id)) if v in latest]
            exact = latest.get(raw_id) if isinstance(raw_id, str) else None
            owner = exact or max(hits, key=lambda hit: hit[0], default=None)
            if owner is None:
                continue
            row, slots = owner
            # A summary must not number a call by whichever half of a composite id sorts first.
            split = for_summary and not exact and any(r == row and ids != slots for r, ids in hits)
            if len(slots) > 1 or split:
                assistant = messages[row]
                calls = assistant["tool_calls"]
                slots = possible_calls(calls, ordered_tool_call_uids(calls, assistant.get(TOOL_CALL_UIDS)), msg)
            if slots:
                yield at, row, slots
            continue
        if role != "assistant":
            continue
        named: dict[str, list[int]] = {}
        for i, tc in enumerate(msg.get("tool_calls") or ()):
            for variant in tool_call_id_variants(tc):
                named.setdefault(variant, []).append(i)
        for variant, siblings in named.items():
            latest[variant] = (at, siblings)


def tool_result_positions(messages: Sequence[Any]) -> dict[int, ToolPosition]:
    """Only a uniquely identified call can supply a result's number or receive its typed reply."""
    return {at: (row, slots[0]) for at, row, slots in _result_matches(messages, for_summary=True) if len(slots) == 1}


def calls_for_rows(messages: list[Any], *, for_summary: bool = False) -> list[tuple[str, str]]:
    """Index-aligned (name, raw arguments) for paired results, UNPAIRED for every other row.

    A result may have a certain label even when it has no unique call position. Summaries stop
    at the user boundary while archive lookups can follow an id through the whole history.
    """
    out = [UNPAIRED] * len(messages)
    for at, row, slots in _result_matches(messages, for_summary=for_summary):
        calls = messages[row]["tool_calls"]
        out[at] = _label(calls[slots[0]]) if len(slots) == 1 else _shared_label(calls, slots)
    return out
