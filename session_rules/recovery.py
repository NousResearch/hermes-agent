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
