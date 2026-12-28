"""Tool batches with nothing to work out: every call answered once, in order, under its own id.

Repair, wire aliasing and the send-time sanitizer each settle which result belongs to which call, for every
batch of the chat, on every request. The ownership rules of ``session_rules.recovery`` are for ids that repeat,
results that are missing, duplicated or displaced, and notices that stand in for a result. Almost no batch has
any of that, and every one of those passes leaves such a batch exactly as it is.

``plain_run_end`` proves that from the rows themselves each time it is asked. It remembers nothing, so an
edited, compacted, forked or undone history is never paired by an answer made for other rows. Any doubt is a
"no", and the pass applies its full rules.

A module of its own, not part of ``session_rules.recovery``: a running older worker keeps that module in memory
across ``hermes update`` (see ``session_rules.tool_call_entries``).
"""

from __future__ import annotations

from typing import Any

from session_rules.tool_call_entries import LEGACY_TOOL_ALIASES

_ID_FIELDS = ("id", "call_id", "response_item_id")


def plain_run_end(messages: list, index: int) -> int:
    """Index just past the results of the assistant row at *index* when its batch is plain, else 0.

    Plain: each call has a pairing id, no two calls share an id or alias, and the whole tool run directly behind
    the row is one real result per call, in call order, each under its call's own pairing id, with no tool name
    or occurrence uid that contradicts the call.
    """
    from session_rules.turns import TOOL_CALL_UID, TOOL_CALL_UIDS

    row = messages[index]
    calls = row.get("tool_calls")
    if not isinstance(calls, list) or not calls:
        return 0
    end = index + 1 + len(calls)
    if end > len(messages):
        return 0
    if end < len(messages) and isinstance(messages[end], dict) and messages[end].get("role") == "tool":
        return 0  # more results than calls
    uids = row.get(TOOL_CALL_UIDS)
    taken: set[str] = set()
    for call, result in zip(calls, messages[index + 1:end]):
        if not (isinstance(call, dict) and isinstance(result, dict) and result.get("role") == "tool"):
            return 0
        pairing_id = call.get("call_id") or call.get("id")
        if (not pairing_id or result.get("tool_call_id") != pairing_id or result.get("_projected_orphan")
                or not _claim_ids(call, taken) or not _same_tool(call, result)):
            return 0
        uid = result.get(TOOL_CALL_UID)
        if uid and uids and (not isinstance(uids, dict) or uids.get(pairing_id, uid) != uid):
            return 0
    return end


def _claim_ids(call: dict[str, Any], taken: set[str]) -> bool:
    """Add the call's ids to *taken*; False when one is not a single clean id or another call has it."""
    own = [value for field in _ID_FIELDS if (value := call.get(field)) is not None]
    for value in own:
        if not isinstance(value, str) or not value or "|" in value or value != value.strip() or value in taken:
            return False
    taken.update(own)
    return True


def _same_tool(call: dict[str, Any], result: dict[str, Any]) -> bool:
    """Whether the tool name on the result, if any, can be the call's."""
    name = result.get("tool_name") or result.get("name")
    if not name:
        return True
    function = call.get("function")
    if isinstance(function, dict) and function.get("name") == name:
        return True
    if not isinstance(name, str):
        return False
    from session_rules.recovery import _call_names

    names = _call_names(call)  # a bridged call is answered under its target's name
    return not names or name in names or LEGACY_TOOL_ALIASES.get(name, name) in names
