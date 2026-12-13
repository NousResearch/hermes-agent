"""Execute deferred batches per entry, replay them as the provider emitted them."""

from copy import deepcopy
from dataclasses import dataclass
import json

from agent.message_metadata import append_message
from agent.message_sanitization import deterministic_call_id, uniquify_tool_call_ids
from agent.transports.types import ToolCall
from session_rules.turns import LOCAL_TOOL_BATCH, coalesce_tool_call_id, tool_call_id_variants
from tools.connectors import is_connector_name
from tools.connectors.gateway.config import MAX_CALLS_PER_DISPATCH
from tools.deferral import normalize_tool_call_entries
from tools.tool_search_catalog import TOOL_CALL_NAME


@dataclass(frozen=True)
class LocalToolBatch:
    """Arguments as emitted, with references to the entries whose ids are finalized after expansion."""

    arguments: str
    children: tuple[ToolCall, ...]


def _local_entries(call) -> list:
    if call.function.name != TOOL_CALL_NAME:
        return []
    try:
        args = call.function.arguments
        entries, error = normalize_tool_call_entries(json.loads(args) if isinstance(args, str) else args)
    except (TypeError, ValueError, AttributeError):
        return []
    if (error or not 1 < len(entries) <= MAX_CALLS_PER_DISPATCH
            or all(is_connector_name(entry["name"]) for entry in entries)):
        # The existing dispatcher owns connector batches and envelope errors.
        return []
    return entries


def deduplicate_unbatched_calls(agent, calls: list) -> list:
    """Repeated batches still owe a reply for each envelope. Deduplicate their entries at dispatch."""
    unique = agent._deduplicate_tool_calls(calls)
    if len(unique) == len(calls):
        return calls
    kept = {id(tc) for tc in unique}
    return [tc for tc in calls if id(tc) in kept or _local_entries(tc)]


def expand_local_tool_batches(tool_calls: list, *, taken=()) -> tuple[list, dict[str, LocalToolBatch]]:
    """Plan local execution only. Never split the provider's ordered replay blocks.

    Each entry needs the live agent's inline tools, guardrails and concurrency
    policy. The first also carries the parent's id, signatures and output position.
    Reserve every real id before assigning any local ones, even for later calls.
    """
    planned = [(call, _local_entries(call)) for call in tool_calls]
    if not any(entries for _, entries in planned):
        return tool_calls, {}
    reserved = set(taken) | {cid for tc in tool_calls for cid in tool_call_id_variants(tc)}
    expanded, batches, internal = [], {}, []
    for position, (call, entries) in enumerate(planned):
        if not entries:
            expanded.append(call)
            continue
        first = deepcopy(call)
        if not coalesce_tool_call_id(first):
            first.id = deterministic_call_id(first.function.name, first.function.arguments, position)
            uniquify_tool_call_ids([first], taken=reserved)
            reserved.add(first.id)
        parent_id = coalesce_tool_call_id(first)
        children = []
        for index, entry in enumerate(entries):
            arguments = json.dumps({"calls": [entry]}, ensure_ascii=False)
            if index == 0:
                child = first
                child.function.arguments = arguments
            else:
                child = ToolCall(
                    id=deterministic_call_id(call.function.name, parent_id + arguments, index),
                    name=call.function.name, arguments=arguments,
                )
                internal.append(child)
            children.append(child)
        expanded.extend(children)
        batches[parent_id] = LocalToolBatch(call.function.arguments, tuple(children))
    uniquify_tool_call_ids(internal, taken=reserved)
    return expanded, batches


def stage_local_tool_batches(
    agent, calls: list, batches: dict[str, LocalToolBatch], assistant: dict, messages: list,
) -> list:
    """Record the grouping before the first flush, and return the calls to dispatch."""
    if not batches:
        return calls
    # The first entry owns the envelope in the durable tool_calls JSON. A
    # resumed agent can reconstruct it without relying on a live dispatch plan.
    for call in assistant["tool_calls"]:
        if batch := batches.get(coalesce_tool_call_id(call)):
            call[LOCAL_TOOL_BATCH] = {
                "arguments": batch.arguments,
                "ids": [coalesce_tool_call_id(tc) for tc in batch.children],
            }

    # Two distinct envelopes can share an entry. Keep the existing first-wins
    # execution rule without dropping the slot (possibly the parent id itself).
    unique = agent._deduplicate_tool_calls(calls)
    if len(unique) < len(calls):
        kept = {id(tc) for tc in unique}
        for tc in calls:
            if id(tc) not in kept:
                append_message(messages, {
                    "role": "tool", "name": tc.function.name, "tool_call_id": coalesce_tool_call_id(tc),
                    "content": "Skipped duplicate tool call in this round.", "effect_disposition": "none",
                })
    return unique


def replace_native_tool_blocks(provider_data: dict, replacements: dict) -> None:
    """Native providers replay ordered blocks instead of rebuilding them from
    tool_calls. Replace the matching tool block in place, preserving signed
    thinking/text blocks and their order exactly."""
    for key, replace in (("anthropic_content_blocks", _anthropic_children),
                         ("bedrock_content_blocks", _bedrock_children)):
        if blocks := provider_data.get(key):
            provider_data[key] = [child for block in blocks for child in replace(block, replacements)]


def prune_native_tool_blocks(provider_data: dict, emitted: list, kept: list) -> None:
    """Drop the native tool blocks of calls in ``emitted`` but not in ``kept``.

    A guardrail that drops a call (duplicate, delegate cap) leaves it without a
    result, and the native sidecars replay ahead of tool_calls: Converse then
    rejects the turn ("Expected toolResult blocks ... for the following Ids").
    Only blocks naming a dropped call go; thinking/text blocks, signatures,
    unattributable tool blocks and block order are kept exactly.
    """
    kept_ids = {coalesce_tool_call_id(tc) for tc in kept}
    dropped = {coalesce_tool_call_id(tc) for tc in emitted} - kept_ids - {""}
    if not dropped:
        return
    for key, tool_id in (("anthropic_content_blocks", _anthropic_tool_id),
                         ("bedrock_content_blocks", _bedrock_tool_id)):
        if blocks := provider_data.get(key):
            provider_data[key] = [block for block in blocks if tool_id(block) not in dropped]


def _anthropic_tool_id(block):
    return block.get("id") if isinstance(block, dict) and block.get("type") == "tool_use" else None


def _bedrock_tool_id(block):
    tool = block.get("toolUse") if isinstance(block, dict) else None
    return tool.get("toolUseId") if isinstance(tool, dict) else None


def _anthropic_children(block, replacements):
    children = replacements.get(block.get("id")) if block.get("type") == "tool_use" else None
    if children is None:
        return [block]
    return [{**block, "id": coalesce_tool_call_id(child), "name": child.function.name,
             "input": json.loads(child.function.arguments)} for child in children]


def _bedrock_children(block, replacements):
    tool = block.get("toolUse")
    children = replacements.get(tool.get("toolUseId")) if isinstance(tool, dict) else None
    if children is None:
        return [block]
    return [{**block, "toolUse": {**tool, "toolUseId": coalesce_tool_call_id(child), "name": child.function.name,
                                 "input": json.loads(child.function.arguments)}} for child in children]
