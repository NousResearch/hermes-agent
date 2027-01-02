"""Collapse identical tool outputs while keeping unread copies traceable to the surviving call."""

import hashlib
from typing import Any

from agent.compaction.attempt import _tc_get
from agent.compaction.stubs import _PRUNE_MIN_CHARS, shortened_result
from agent.transports.video_read import VIDEO_READ_TOOL
from session_rules.recovery import answered_call_indices
from session_rules.turns import TOOL_CALL_UIDS, is_projected_orphan, ordered_tool_call_uids, tool_call_id_variants


def _call_numbers_by_id(calls: list[Any]) -> dict[str, int]:
    """Number calls only when their aliases are disjoint and replay preserves their order."""
    by_id: dict[str, int] = {}
    # A folded turn can contain two sets of Responses output positions. Responses sorts by
    # position (unindexed function calls last), while other transports keep the stored order.
    last_position: int | float = -1
    for number, call in enumerate(calls, 1):
        # Without positions, native video items precede ordinary calls on Responses only.
        if _tc_get(_tc_get(call, "function"), "name") == VIDEO_READ_TOOL:
            return {}
        index = _tc_get(call, "_codex_output_index")
        position = index if type(index) is int and index >= 0 else float("inf")
        if position < last_position:
            return {}
        last_position = position
        for key in tool_call_id_variants(call):
            if key in by_id:
                return {}
            by_id[key] = number
    return by_id


def _native_order_matches(assistant: dict[str, Any], calls: list[Any]) -> bool:
    """Native transports can replay stored blocks instead of the folded list of calls."""
    ids = [_tc_get(call, "id") for call in calls]
    anthropic = assistant.get("anthropic_content_blocks")
    if isinstance(anthropic, list) and anthropic:
        uses = [b.get("id") for b in anthropic if isinstance(b, dict) and b.get("type") == "tool_use"]
        if uses != ids:
            return False
    bedrock = assistant.get("bedrock_content_blocks")
    if isinstance(bedrock, list) and bedrock:
        tools = [b["toolUse"] for b in bedrock if isinstance(b, dict) and isinstance(b.get("toolUse"), dict)]
        if [tool.get("toolUseId") for tool in tools] != ids:
            return False
    return True


def _pending_call_numbers(messages: list[dict[str, Any]], spared: range) -> dict[int, int]:
    """Map protected results to one-based call numbers only if the whole round can replay.

    Results can be stored in completion order and put back into call order after pruning.
    A number must still name the same result after replay and across transports.
    """
    assistant = messages[spared.start]
    calls = assistant.get("tool_calls") or []
    if assistant.get("role") != "assistant" or len(calls) != len(spared) - 1:
        return {}

    by_id = _call_numbers_by_id(calls)
    if not by_id or not _native_order_matches(assistant, calls):
        return {}
    uids = ordered_tool_call_uids(calls, assistant.get(TOOL_CALL_UIDS))
    numbers: dict[int, int] = {}
    for i in range(spared.start + 1, spared.stop):
        row = messages[i]
        key = row.get("tool_call_id")
        if not isinstance(key, str) or key not in by_id or is_projected_orphan(row):
            return {}
        number = by_id[key]
        call = calls[number - 1]
        # Providers that require exact IDs can drop an alias-only pair and shift later calls.
        if _tc_get(call, "id") != key:
            return {}
        # Replay also checks tool names and occurrence UIDs. Disjoint aliases leave one candidate.
        matched, _ = answered_call_indices([row], 0, [call], [uids[number - 1]])
        if not matched:
            return {}
        numbers[i] = number
    return numbers if len(set(numbers.values())) == len(calls) else {}


def dedupe_tool_results(
    result: list[dict[str, Any]], calls: dict[int, tuple[str, str]], spared: range,
) -> int:
    """Pass 1: keep the newest copy of identical tool results, back-reference older ones."""
    pruned = 0
    newest: dict[str, int] = {}
    call_numbers = None
    for i in range(len(result) - 1, -1, -1):
        msg = result[i]
        content = msg.get("content") or ""
        # Non-string/multimodal-envelope shapes can't be hashed by text.
        if msg.get("role") != "tool" or not isinstance(content, str) or len(content) < _PRUNE_MIN_CHARS:
            continue
        h = hashlib.md5(content.encode("utf-8", errors="replace"), usedforsecurity=False).hexdigest()[:12]
        match = newest.setdefault(h, i)
        if match == i:
            continue
        pointer = "[Duplicate tool output — same content as a more recent call]"
        if i in spared:
            if call_numbers is None:
                call_numbers = _pending_call_numbers(result, spared)
            if match in call_numbers:
                pointer = f"[Duplicate tool output — same as call #{call_numbers[match]} in this round]"
        result[i] = shortened_result(msg, pointer, calls.get(i, ("unknown", ""))[0])
        pruned += 1
    return pruned
