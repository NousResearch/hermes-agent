"""Tool-call occurrence identity for an assistant row: the ``{provider call id: uid}`` map its results pair with.

Standard library and the sibling ``session_rules`` modules only.
"""

from __future__ import annotations

from typing import Any

from session_rules.turns import coalesce_tool_call_id, mint_uid


def tool_call_uid_map(value: Any, calls: list | tuple = ()) -> dict[str, Any]:
    """Normalize a ``{tool call id: uid}`` map and mint a uid for each of *calls* it does not name yet.

    A kept value is a non-empty string uid, or a list of them for a provider id repeated inside one row (one per
    occurrence, see ``merge_tool_call_uids``); anything else is dropped, and a non-map starts empty. A new id gets
    one uid: a repeat inside one response shares it, so every result of that response pairs with the same call.
    """
    existing = value if isinstance(value, dict) else {}
    uids = {k: v for k, v in existing.items() if isinstance(k, str) and k and (
        (isinstance(v, str) and v) or (isinstance(v, list) and v and all(isinstance(u, str) and u for u in v)))}
    for call in calls:
        if (call_id := coalesce_tool_call_id(call)) and call_id not in uids:
            uids[call_id] = mint_uid()
    return uids
