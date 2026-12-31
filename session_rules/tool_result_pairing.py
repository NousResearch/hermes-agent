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
from functools import lru_cache
from typing import Any, Literal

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


def summary_call_id(call: Any, row: int, slot: int) -> str:
    """The ID sent in the rebuilt assistant call, including the fallback for missing IDs."""
    return str(_field(call, "id") or f"call_{row}_{slot}")


def _summary_slots(
    calls: list[Any], uids: list[Any], row: int, slots: list[int], result: dict[str, Any],
) -> list[int]:
    """Match within a row, keeping folded occurrences of one provider ID together."""
    from session_rules.turns import coalesce_tool_call_id, tool_call_id_variants

    raw_id = result.get("tool_call_id")
    exact = {i for i in slots if summary_call_id(calls[i], row, i) == raw_id}
    if len(slots) > 1 and exact:
        # An emitted ID outranks another call's alias, but an occurrence UID can
        # still identify a sibling with the same primary ID.
        primary = {coalesce_tool_call_id(calls[i]) for i in exact}
        slots = [i for i in slots if coalesce_tool_call_id(calls[i]) in primary]
    if len(slots) == 1 and exact and raw_id not in tool_call_id_variants(calls[slots[0]]):
        return slots  # The summarizer supplied a missing or non-string ID.

    hits = possible_calls([calls[i] for i in slots], [uids[i] for i in slots], result)
    matched = [slots[i] for i in hits]
    return [i for i in matched if i in exact] or matched


def _result_matches(
    messages: Sequence[Any], *, mode: Literal["archive", "summary", "position"],
) -> Iterator[tuple[int, int, list[int]]]:
    """Yield each result index, its owning assistant row and the possible call slots in that row.

    Archive labels follow stored IDs across turns. Within a turn a late reply can still need
    its filtered summary text, even after ID reuse has retired its slot in the typed transcript.
    """
    from session_rules.turns import TOOL_CALL_UIDS, ordered_tool_call_uids, tool_call_id_variants, tool_result_id_variants

    @lru_cache(maxsize=1)
    def row_uids(row: int) -> list[Any]:
        assistant = messages[row]
        return ordered_tool_call_uids(assistant["tool_calls"], assistant.get(TOOL_CALL_UIDS))

    latest: dict[str, tuple[int, list[int]]] = {}
    for at, msg in enumerate(messages):
        role = msg.get("role") if isinstance(msg, dict) else None
        if role == "user" and mode != "archive":
            latest.clear()
        if role == "assistant":
            named: dict[str, list[int]] = {}
            for slot, call in enumerate(msg.get("tool_calls") or ()):
                variants = tool_call_id_variants(call)
                if mode != "archive":
                    variants = variants | {summary_call_id(call, at, slot)}
                for variant in variants:
                    named.setdefault(variant, []).append(slot)
            for variant, siblings in named.items():
                latest[variant] = (at, siblings)
        if role != "tool":
            continue

        raw_id = msg.get("tool_call_id")
        hits = [latest[v] for v in sorted(tool_result_id_variants(raw_id)) if v in latest]
        exact = latest.get(raw_id) if isinstance(raw_id, str) else None
        # Pruned rows keep the original label. Only a live call can receive a typed reply.
        owner = None if mode == "position" else exact
        owner = owner or max(hits, key=lambda hit: (hit[0], hit == exact), default=None)
        if owner is None:
            continue
        row, slots = owner
        calls = messages[row]["tool_calls"]
        # A batch can mix composite IDs and separate fields. The item
        # narrows the search unless a later row has reused it.
        siblings = slots
        if isinstance(raw_id, str) and "|" in raw_id:
            primary, _, item = raw_id.partition("|")
            for part in (item, primary):
                candidate = latest.get(part.strip())
                if candidate and candidate[0] == row:
                    siblings = candidate[1]
                    break
        if mode != "archive":
            slots = _summary_slots(calls, row_uids(row), row, siblings, msg)
        elif len(slots) > 1 or (exact and len(siblings) > 1):
            # Keep a stored ID unless the result identifies a different occurrence.
            matches = possible_calls(calls, row_uids(row), msg)
            if len(slots) > 1 or len(matches) == 1:
                slots = matches
        if mode == "position":
            # Reusing one alias retires the whole older call, including its other aliases.
            slots = [i for i in slots if all(latest[v][0] == row for v in tool_call_id_variants(calls[i]))]
        if slots:
            yield at, row, slots


def tool_result_positions(messages: Sequence[Any]) -> dict[int, ToolPosition]:
    """Only a uniquely identified call can supply a result's number or receive its typed reply."""
    return {at: (row, slots[0]) for at, row, slots in _result_matches(messages, mode="position") if len(slots) == 1}


def calls_for_rows(messages: list[Any], *, for_summary: bool = False) -> list[tuple[str, str]]:
    """Index-aligned (name, raw arguments) for paired results, UNPAIRED for every other row.

    A result may have a certain label even when it has no unique call position. Summaries stop
    at the user boundary while archive lookups can follow an id through the whole history.
    """
    out = [UNPAIRED] * len(messages)
    for at, row, slots in _result_matches(messages, mode="summary" if for_summary else "archive"):
        calls = messages[row]["tool_calls"]
        out[at] = _label(calls[slots[0]]) if len(slots) == 1 else _shared_label(calls, slots)
    return out
