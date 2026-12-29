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
from typing import Any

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


def _shared_label(assistant: dict[str, Any], result: dict[str, Any]) -> tuple[str, str]:
    """What is certain about the call *result* answers when several calls of *assistant* carry its id: the one
    call its uid or tool name leaves, else only the name and arguments that all the calls left agree on."""
    from session_rules.turns import TOOL_CALL_UIDS, ordered_tool_call_uids

    calls = assistant["tool_calls"]
    hits = possible_calls(calls, ordered_tool_call_uids(calls, assistant.get(TOOL_CALL_UIDS)), result)
    if not hits:  # its uid, tool name or full id contradicts every one of them
        return UNPAIRED
    names, arguments = zip(*(_label(calls[i]) for i in hits))
    if len(set(names)) > 1:
        return UNPAIRED
    return names[0], arguments[0] if len(set(arguments)) == 1 else ""


def calls_for_rows(messages: list[Any]) -> list[tuple[str, str]]:
    """``(tool_name, raw_arguments)`` of the call each row answers, index-aligned with *messages*:
    the nearest preceding assistant call carrying an alias of the row's ``tool_call_id``. Rows that are
    not tool results, or answer no preceding call, get ``UNPAIRED``, and so does a result that calls of
    different tools could own, or that contradicts every call sharing its id; between calls of one tool only
    the arguments are left empty. Arguments are the raw string (a dict-shaped argument payload is JSON-encoded)."""
    from session_rules.turns import tool_call_id_variants, tool_result_id_variants

    # alias -> (index of its newest assistant row, that row, the calls there)
    latest: dict[str, tuple[int, dict[str, Any], list[int]]] = {}
    out: list[tuple[str, str]] = []
    for at, msg in enumerate(messages):
        role = msg.get("role") if isinstance(msg, dict) else None
        if role == "tool":
            raw_id = msg.get("tool_call_id")
            # The id as stored wins; else the newest row naming a part of it, its parts in a fixed order only within
            # one row (a set of strings iterates differently per process).
            hits = [latest[v] for v in sorted(tool_result_id_variants(raw_id)) if v in latest]
            exact = latest.get(raw_id) if isinstance(raw_id, str) else None
            owner = exact or max(hits, key=lambda hit: hit[0], default=None)
            if owner is None:
                out.append(UNPAIRED)
                continue
            _, assistant, siblings = owner
            out.append(_label(assistant["tool_calls"][siblings[0]]) if len(siblings) == 1
                       else _shared_label(assistant, msg))
            continue
        out.append(UNPAIRED)
        if role != "assistant":
            continue
        named: dict[str, list[int]] = {}
        for i, tc in enumerate(msg.get("tool_calls") or ()):
            for variant in tool_call_id_variants(tc):
                named.setdefault(variant, []).append(i)
        for variant, siblings in named.items():
            latest[variant] = (at, msg, siblings)
    return out
