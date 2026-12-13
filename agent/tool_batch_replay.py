"""Build the provider view of a per-entry execution history, with no tool runtime dependency."""

from agent.message_metadata import DATA_USE, data_use_requirement
from session_rules.turns import (
    LOCAL_TOOL_BATCH, coalesce_tool_call_id, local_batch_ids, tool_call_id_variants, tool_result_id_variants,
)


def _batch_content(results: list[dict]):
    """Label slots without re-encoding untrusted text, spill references or images."""
    parts = []
    multimodal = False
    for index, result in enumerate(results, 1):
        content = result.get("content", "")
        header = f"[Result {index} of {len(results)}]\n"
        if isinstance(content, list):
            multimodal = True
            parts.append({"type": "text", "text": header})
            parts.extend(content)
        else:
            parts.append({"type": "text", "text": header + str(content)})
    return parts if multimodal else "\n\n".join(part["text"] for part in parts)


def project_tool_calls(calls: list) -> tuple[list, dict[str, list[str]]]:
    """Return the emitted calls and their ordered execution ids. Budgets price this same view."""
    if not any(isinstance(tc, dict) and LOCAL_TOOL_BATCH in tc for tc in calls):
        return calls, {}
    batches = {ids[0]: ids for tc in calls if (ids := local_batch_ids(tc))}
    internal = {cid for ids in batches.values() for cid in ids[1:]}
    visible = []
    for tc in calls:
        cid = coalesce_tool_call_id(tc)
        if cid in internal:
            continue
        if isinstance(tc, dict) and LOCAL_TOOL_BATCH in tc:
            tc = tc.copy()
            batch = tc.pop(LOCAL_TOOL_BATCH)
            if cid in batches:
                tc["function"] = {**tc["function"], "arguments": batch["arguments"]}
        visible.append(tc)
    return visible, batches


def _batch_result(cid: str, entries: list[dict]) -> dict:
    reply = {"role": "tool", "tool_call_id": cid, "content": _batch_content(entries)}
    if name := entries[0].get("name"):
        reply["name"] = name
    if requires := data_use_requirement(entries):
        reply[DATA_USE] = sorted(requires)
    return reply


def _replay_results(calls: list, results: list[dict], visible: list, batches: dict) -> list[dict]:
    """Pair by id within this assistant turn, then replay in emission order."""
    by_variant = {v: m for m in results for v in tool_result_id_variants(m.get("tool_call_id"))}
    by_id = {coalesce_tool_call_id(tc): by_variant[v] for tc in calls
             for v in tool_call_id_variants(tc) if v in by_variant}
    replies = []
    for tc in visible:
        cid = coalesce_tool_call_id(tc)
        if cid in batches:
            # History repair may already have pruned unanswered slots on crash recovery.
            entries = [by_id.get(key, {"content": "[Result unavailable]"}) for key in batches[cid]]
            replies.append(_batch_result(cid, entries))
        elif cid in by_id:
            replies.append(by_id[cid])
    return replies


def replay_local_tool_batches(messages: list[dict]) -> list[dict]:
    """Project the paired execution transcript onto provider calls, without mutating history."""
    projected, start = [], 0
    for i, msg in enumerate(messages):
        if msg.get("role") != "assistant" or not (calls := msg.get("tool_calls")):
            continue
        visible, batches = project_tool_calls(calls)
        if visible is calls:
            continue
        end = i + 1
        while end < len(messages) and messages[end].get("role") == "tool":
            end += 1
        projected.extend(messages[start:i])
        projected.append({**msg, "tool_calls": visible})
        projected.extend(_replay_results(calls, messages[i + 1:end], visible, batches))
        start = end
    return projected + messages[start:] if start else messages
