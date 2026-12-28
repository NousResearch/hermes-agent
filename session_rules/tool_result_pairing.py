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
from typing import Any

UNPAIRED: tuple[str, str] = ("unknown", "")


def _field(obj: Any, key: str) -> Any:
    return obj.get(key) if isinstance(obj, dict) else getattr(obj, key, None)


def calls_for_rows(messages: list[Any]) -> list[tuple[str, str]]:
    """``(tool_name, raw_arguments)`` of the call each row answers, index-aligned with *messages*:
    the nearest preceding assistant call carrying an alias of the row's ``tool_call_id``. Rows that are
    not tool results, or answer no preceding call, get ``UNPAIRED``. Arguments are the raw string (a
    dict-shaped argument payload is JSON-encoded)."""
    from session_rules.turns import tool_call_id_variants, tool_result_id_variants

    latest: dict[str, tuple[str, str]] = {}
    out: list[tuple[str, str]] = []
    for msg in messages:
        role = msg.get("role") if isinstance(msg, dict) else None
        if role == "tool":
            out.append(next((latest[v] for v in tool_result_id_variants(msg.get("tool_call_id")) if v in latest),
                            UNPAIRED))
            continue
        out.append(UNPAIRED)
        if role != "assistant":
            continue
        for tc in msg.get("tool_calls") or ():
            fn = _field(tc, "function")
            name = _field(fn, "name") or "unknown"
            args = _field(fn, "arguments") or ""
            call = (str(name), args if isinstance(args, str) else json.dumps(args, default=str))
            for variant in tool_call_id_variants(tc):
                latest[variant] = call
    return out
