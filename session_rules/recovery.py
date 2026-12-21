"""Tool effect policy and replay-only notices for incomplete durable batches."""
from collections import Counter


# Tools whose interrupted/dangling execution is safe to discard because they
# cannot mutate either external state or Hermes session state. Unknown/plugin/
# MCP tools stay effect-capable by default.
NO_EFFECT_TOOL_NAMES = frozenset({
    "read_file", "search_files", "session_search", "skill_view", "skills_list",
    "web_extract", "web_search", "vision_analyze", "browser_snapshot",
    "browser_get_images", "browser_console", "read_terminal", "read_window_below",
    "kanban_show", "kanban_list", "kanban_attachments",
})


def tool_may_have_side_effect(tool_name: str) -> bool:
    return tool_name not in NO_EFFECT_TOOL_NAMES


DANGLING_NOTICES = (
    "[Orphan recovery: this tool may have executed before Hermes stopped; its effect is UNKNOWN. Inspect current state before retrying.]",
    "[Orphan recovery: this read-only tool did not complete and had no effect.]",
)


def partial_batch_results(calls, answered):
    """Only project missing actions with a unique pairing key, never invent a durable receipt."""
    from session_rules.turns import _DB_PERSISTED_MARKER, _tc_field, coalesce_tool_call_id, tool_call_id_variants

    owners = Counter(key for call in calls for key in tool_call_id_variants(call))
    for call in calls:
        key = coalesce_tool_call_id(call)
        variants = tool_call_id_variants(call)
        if not key or variants & answered or any(owners[v] != 1 for v in variants):
            continue
        name = _tc_field(_tc_field(call, "function"), "name")
        if isinstance(name, str) and name and tool_may_have_side_effect(name):
            yield {"role": "tool", "tool_call_id": key, "content": DANGLING_NOTICES[0],
                   "effect_disposition": "unknown", _DB_PERSISTED_MARKER: True, "_projected_orphan": True}


def immediate_results(messages, start):
    """Return the matching keys and length of the contiguous tool run only."""
    from session_rules.turns import tool_result_id_variants

    answered = set()
    end = start
    while end < len(messages):
        row = messages[end]
        if not isinstance(row, dict) or row.get("role") != "tool":
            break
        answered.update(tool_result_id_variants(row.get("tool_call_id")))
        end += 1
    return answered, end - start


def ordered_results(calls, results):
    """Interleave replay notices with the original receipt objects in emission order."""
    from session_rules.turns import tool_call_id_variants, tool_result_id_variants

    order = {key: pos for pos, call in enumerate(calls) for key in tool_call_id_variants(call)}

    def position(row):
        keys = tool_result_id_variants(row.get("tool_call_id"))
        return min((order[key] for key in keys if key in order), default=len(calls))

    return sorted(results, key=position)


def project_partial_batches(messages: list[dict]) -> tuple[list[dict], int]:
    """Check the original batch before an assistant fold invalidates its persistence stamp."""
    from session_rules.turns import (
        _DB_PERSISTED_MARKER, tool_call_id_variants, tool_result_id_variants,
    )

    projected = []
    repairs = 0
    cursor = 0
    for i, msg in enumerate(messages):
        # Completed Responses batches can also carry commentary or reasoning items.
        if not (isinstance(msg, dict) and msg.get("role") == "assistant" and msg.get(_DB_PERSISTED_MARKER)
                and msg.get("tool_calls") and msg.get("finish_reason") != "incomplete"):
            continue
        calls = msg["tool_calls"]
        answered, count = immediate_results(messages, i + 1)
        if not answered or all(tool_call_id_variants(call) & answered for call in calls):
            continue
        results = messages[i + 1:i + 1 + count]
        # A stray or live result is not evidence this batch was partially recorded.
        keys = set().union(*(tool_call_id_variants(call) for call in calls))
        if not any(row.get(_DB_PERSISTED_MARKER) and keys & tool_result_id_variants(row.get("tool_call_id"))
                   for row in results):
            continue
        pending = list(partial_batch_results(calls, answered))
        if pending:
            repairs += len(pending)
            projected.extend(messages[cursor:i + 1])
            projected.extend(ordered_results(calls, [*results, *pending]))
            cursor = i + 1 + count
    if not repairs:
        return messages, 0
    projected.extend(messages[cursor:])
    return projected, repairs
