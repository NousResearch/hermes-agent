"""Normalize local bridge batches before persistence and per-tool execution."""

from copy import deepcopy
import json

from agent.anthropic_message_convert import _sanitize_tool_id
from agent.message_sanitization import deterministic_call_id, uniquify_tool_call_ids
from session_rules.turns import coalesce_tool_call_id
from agent.transports.types import ToolCall
from tools.connectors import is_connector_name
from tools.connectors.gateway.config import MAX_CALLS_PER_DISPATCH
from session_rules.tool_call_entries import TOOL_CALL_NAME, normalize_tool_call_entries


def expand_local_tool_batches(tool_calls: list, *, provider_data: dict | None = None) -> list:
    """Give every local entry the ordinary agent execution and persistence path.

    Registry-only batch dispatch loses the live agent's inline tools, guardrails,
    and per-server concurrency policy. Split the *new* assistant turn instead,
    before it is persisted; never rewrite an earlier conversation message.
    Connector-only batches keep their existing dispatcher and wire shape.
    """
    expanded, replacements = [], {}
    for call in tool_calls:
        if call.function.name != TOOL_CALL_NAME:
            expanded.append(call)
            continue
        try:
            args = call.function.arguments
            entries, error = normalize_tool_call_entries(json.loads(args) if isinstance(args, str) else args)
        except (TypeError, ValueError, AttributeError):
            entries, error = [], True
        if (error or not 1 < len(entries) <= MAX_CALLS_PER_DISPATCH
                or all(is_connector_name(entry["name"]) for entry in entries)):
            # Leave malformed/oversized requests intact for the dispatcher's error.
            expanded.append(call)
            continue
        parent_id = coalesce_tool_call_id(call)
        output_index = getattr(call, "_codex_output_index", None)
        children = []
        for index, entry in enumerate(entries):
            arguments = json.dumps({"calls": [entry]}, ensure_ascii=False)
            if index == 0:
                child = deepcopy(call)
                child.function.arguments = arguments
            else:
                # A new entry must not inherit the parent's Responses item id or
                # provider signature, only its response-local output position.
                # IDs are deterministic for stable replay.
                child = ToolCall(
                    id=deterministic_call_id(TOOL_CALL_NAME, parent_id + arguments, index),
                    name=TOOL_CALL_NAME, arguments=arguments,
                    provider_data={"_codex_output_index": output_index} if type(output_index) is int else None,
                )
            expanded.append(child)
            children.append(child)
        replacements[parent_id] = children
    if provider_data and replacements:
        replace_native_tool_blocks(provider_data, replacements, calls=tool_calls)
    before = [coalesce_tool_call_id(tc) for tc in expanded]
    uniquify_tool_call_ids(expanded)
    if provider_data and replacements:
        # Uniquifying may rename a sibling, not just a child: keep every block paired.
        sync_native_tool_ids(provider_data, before, expanded)
    return expanded


def _match_native_positions(blocks: list, tool_id, original: list[str], *, allow_sanitized: bool) -> list[int] | None:
    """Block indices matching *original* tool IDs verbatim, or sanitized for Anthropic capture."""
    positions = [i for i, block in enumerate(blocks) if tool_id(block) is not None]
    seen = [tool_id(blocks[i]) for i in positions]
    if seen == original:
        return positions
    if allow_sanitized and seen == [_sanitize_tool_id(i) for i in original]:
        return positions
    return None


def sync_native_tool_ids(provider_data: dict, original: list[str], calls: list) -> None:
    """Match the complete pre-repair sequence, including repeated ids, before updating replay."""
    final = [coalesce_tool_call_id(tc) for tc in calls]
    if final == original:
        return
    for key, tool_id in (("anthropic_content_blocks", _anthropic_tool_id),
                         ("bedrock_content_blocks", _bedrock_tool_id)):
        blocks = provider_data.get(key)
        if not isinstance(blocks, list):
            continue
        is_anthropic = key == "anthropic_content_blocks"
        # Anthropic capture stores sanitized ids ([a-zA-Z0-9_-]); calls keep the raw ones.
        positions = _match_native_positions(blocks, tool_id, original, allow_sanitized=is_anthropic)
        if positions is None:
            continue
        updated = blocks.copy()
        for i, new_id in zip(positions, final):
            block = blocks[i]
            target_id = _sanitize_tool_id(new_id) if is_anthropic else new_id
            if tool_id(block) != target_id:
                if is_anthropic:
                    updated[i] = {**block, "id": target_id}
                else:
                    updated[i] = {**block, "toolUse": {**block["toolUse"], "toolUseId": target_id}}
        provider_data[key] = updated


def _unambiguous_sanitized_replacements(replacements: dict) -> dict:
    """Map sanitized IDs to replacement lists only when no two raw keys collide."""
    by_sanitized: dict[str, list] = {}
    counts: dict[str, int] = {}
    for key, children in replacements.items():
        if isinstance(key, str):
            sanitized = _sanitize_tool_id(key)
            counts[sanitized] = counts.get(sanitized, 0) + 1
            by_sanitized[sanitized] = children
    return {k: v for k, v in by_sanitized.items() if counts[k] == 1 and k not in replacements}


def replace_native_tool_blocks(provider_data: dict, replacements: dict, *, calls: list | None = None) -> None:
    """Native providers replay ordered blocks instead of rebuilding them from
    tool_calls. Replace the matching tool block in place, preserving signed
    thinking/text blocks and their order exactly."""
    original = [coalesce_tool_call_id(tc) for tc in calls] if calls is not None else None
    sanitized_fallback = _unambiguous_sanitized_replacements(replacements) if original is None else {}
    for key, tool_id, render in (("anthropic_content_blocks", _anthropic_tool_id, _render_anthropic_children),
                                 ("bedrock_content_blocks", _bedrock_tool_id, _render_bedrock_children)):
        blocks = provider_data.get(key)
        if not blocks:
            continue
        is_anthropic = key == "anthropic_content_blocks"
        positions = (_match_native_positions(blocks, tool_id, original, allow_sanitized=is_anthropic)
                     if original is not None else None)
        if positions is not None and original is not None:
            by_pos = dict(zip(positions, original))
            provider_data[key] = [
                item for idx, block in enumerate(blocks)
                for item in (render(block, replacements[by_pos[idx]])
                             if idx in by_pos and by_pos[idx] in replacements else [block])
            ]
            continue
        lookup = {**sanitized_fallback, **replacements} if is_anthropic else replacements
        updated = []
        for block in blocks:
            bid = tool_id(block)
            updated.extend(render(block, lookup[bid]) if bid in lookup else [block])
        provider_data[key] = updated


def prune_native_tool_blocks(provider_data: dict, emitted: list, kept: list) -> None:
    """Drop the native tool blocks of calls in ``emitted`` but not in ``kept``.

    A guardrail that drops a call (duplicate, delegate cap) leaves it without a
    result, and the native sidecars replay ahead of tool_calls: Converse then
    rejects the turn ("Expected toolResult blocks ... for the following Ids").
    Only blocks naming a dropped call go; thinking/text blocks, signatures,
    unattributable tool blocks and block order are kept exactly.
    """
    emitted_ids = [coalesce_tool_call_id(tc) for tc in emitted]
    kept_ids = {coalesce_tool_call_id(tc) for tc in kept}
    dropped = set(emitted_ids) - kept_ids - {""}
    kept_obj_ids = {id(tc) for tc in kept}
    by_identity = kept_obj_ids <= {id(tc) for tc in emitted} and len(kept_obj_ids) < len(emitted)
    if not dropped and not by_identity:
        return
    kept_sanitized = {_sanitize_tool_id(i) for i in kept_ids}
    anthropic_dropped = ({_sanitize_tool_id(i) for i in dropped} | dropped) - kept_sanitized
    for key, tool_id in (("anthropic_content_blocks", _anthropic_tool_id),
                         ("bedrock_content_blocks", _bedrock_tool_id)):
        blocks = provider_data.get(key)
        if not blocks:
            continue
        is_anthropic = key == "anthropic_content_blocks"
        positions = (_match_native_positions(blocks, tool_id, emitted_ids, allow_sanitized=is_anthropic)
                     if by_identity else None)
        if positions is not None:
            drop_indices = {pos for pos, tc in zip(positions, emitted) if id(tc) not in kept_obj_ids}
            if drop_indices:
                provider_data[key] = [block for idx, block in enumerate(blocks) if idx not in drop_indices]
            continue
        id_drop = anthropic_dropped if is_anthropic else dropped
        if id_drop:
            provider_data[key] = [block for block in blocks if tool_id(block) not in id_drop]


def _anthropic_tool_id(block):
    return block.get("id") if isinstance(block, dict) and block.get("type") == "tool_use" else None


def _bedrock_tool_id(block):
    tool = block.get("toolUse") if isinstance(block, dict) else None
    return tool.get("toolUseId") if isinstance(tool, dict) else None


def _render_anthropic_children(block, children):
    return [{**block, "id": _sanitize_tool_id(coalesce_tool_call_id(child)), "name": child.function.name,
             "input": json.loads(child.function.arguments)} for child in children]


def _render_bedrock_children(block, children):
    tool = block["toolUse"]
    return [{**block, "toolUse": {**tool, "toolUseId": coalesce_tool_call_id(child), "name": child.function.name,
                                 "input": json.loads(child.function.arguments)}} for child in children]
