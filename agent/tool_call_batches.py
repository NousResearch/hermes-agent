"""Normalize local bridge batches before persistence and per-tool execution."""

from copy import deepcopy
import json

from agent.message_sanitization import _repair_tool_call_arguments, deterministic_call_id, uniquify_tool_call_ids
from session_rules.turns import coalesce_tool_call_id
from agent.transports.types import ToolCall
from tools.connectors import is_connector_name
from tools.connectors.gateway.config import MAX_CALLS_PER_DISPATCH
from tools.tool_search_catalog import TOOL_CALL_NAME
from tools.deferral import normalize_tool_call_entries

# 批次元工具名：公告的 "tool_call" ＋ 本地模型把批次信封搞亂時所用的 "calls" 別名
# （其畸形 JSON 由上游 _repair_tool_call_arguments 修復）。
_BATCH_META_TOOL_NAMES = frozenset({TOOL_CALL_NAME, "calls"})


def expand_local_tool_batches(tool_calls: list, *, provider_data: dict | None = None) -> list:
    """Give every local entry the ordinary agent execution and persistence path.

    Registry-only batch dispatch loses the live agent's inline tools, guardrails,
    and per-server concurrency policy. Split the *new* assistant turn instead,
    before it is persisted; never rewrite an earlier conversation message.
    Connector-only batches keep their existing dispatcher and wire shape.
    """
    expanded, replacements = [], {}
    for call in tool_calls:
        if call.function.name not in _BATCH_META_TOOL_NAMES:
            expanded.append(call)
            continue
        try:
            args = call.function.arguments
            if isinstance(args, str):
                try:
                    parsed_args = json.loads(args)
                except json.JSONDecodeError:
                    # 畸形批次信封：先經原生路徑修復再解析（Pass 6 補強中段過早閉合）。
                    parsed_args = json.loads(
                        _repair_tool_call_arguments(args, call.function.name or "?"), strict=False
                    )
            else:
                parsed_args = args
            entries, error = normalize_tool_call_entries(parsed_args)
        except (TypeError, ValueError, AttributeError):
            entries, error = [], True
        if error or all(is_connector_name(entry["name"]) for entry in entries):
            # 真畸形／純連接器批次：原樣保留給 dispatch 層報錯。
            expanded.append(call)
            continue
        # 搞亂的別名（"calls"）：正規化為元工具名，使所有下游路徑（原樣保留的單條目、
        # 展開的子呼叫）皆可 dispatch。
        garbled = call.function.name != TOOL_CALL_NAME
        if garbled:
            call.function.name = TOOL_CALL_NAME
        if not 1 < len(entries) <= MAX_CALLS_PER_DISPATCH:
            # 單條目（或超量）批次原樣保留：將 args 回寫為正規 {"calls": entries} 形式
            # （就地修復畸形 JSON）。
            if garbled:
                call.function.arguments = json.dumps({"calls": entries}, ensure_ascii=False)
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
        replace_native_tool_blocks(provider_data, replacements)
    before = [coalesce_tool_call_id(tc) for tc in expanded]
    uniquify_tool_call_ids(expanded)
    if provider_data and replacements:
        # Uniquifying may rename a sibling, not just a child: keep every block paired.
        sync_native_tool_ids(provider_data, before, expanded)
    return expanded


def sync_native_tool_ids(provider_data: dict, original: list[str], calls: list) -> None:
    """Match the complete pre-repair sequence, including repeated ids, before updating replay."""
    final = [coalesce_tool_call_id(tc) for tc in calls]
    if final == original:
        return
    from agent.anthropic_message_convert import _sanitize_tool_id
    for key, tool_id in (("anthropic_content_blocks", _anthropic_tool_id),
                         ("bedrock_content_blocks", _bedrock_tool_id)):
        blocks = provider_data.get(key)
        if not isinstance(blocks, list):
            continue
        positions = [i for i, block in enumerate(blocks) if tool_id(block) is not None]
        seen = [tool_id(blocks[i]) for i in positions]
        # Anthropic capture stores sanitized ids ([a-zA-Z0-9_-]); calls keep the raw ones.
        if seen != original and seen != [_sanitize_tool_id(i) for i in original]:
            continue
        updated = blocks.copy()
        for i, new_id in zip(positions, final):
            block = blocks[i]
            if tool_id(block) != new_id:
                if key == "anthropic_content_blocks":
                    updated[i] = {**block, "id": new_id}
                else:
                    updated[i] = {**block, "toolUse": {**block["toolUse"], "toolUseId": new_id}}
        provider_data[key] = updated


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
