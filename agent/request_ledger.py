"""Which tool results one model request actually carried, as identifiers only.

``request_record(agent, api_messages)`` reads the messages a main-loop request is about to send (the
OpenAI-format list every wire is converted from) and names each tool result it carries at full size:
the call id, the producing tool, the skill a ``skill_view`` loaded and the connector (MCP server or
hosted app) that served it. Content never leaves this function; the request ledger stores the names.

A result counts for a request only while that request carries its body as first sent. Context
management replaces old bodies in place (the pruned placeholder, the duplicate marker, a one-line
summary or an excerpt): those forms are smaller than the body this agent first sent for the same call
id, so the request no longer counts toward that result. That is the rule that keeps a cleared result
from being charged for every later turn.
"""

from __future__ import annotations

import json
import time
from typing import Any, Iterable, Optional

from persistence.conversation.usage import IncludedResult, RequestRecord

_SKILL_TOOL = "skill_view"
_DEFERRED_BRIDGE = "tool_call"
_HOSTED_CONNECTOR_PREFIX = "connectors__"
_MCP_TOOLSET_PREFIX = "mcp-"
_PARKED_MCP_PREFIX = "mcp__"  # a parked MCP tool reached through the deferred bridge: mcp__<server>__<tool>


def _carried_size(content: Any) -> int:
    """Characters of a tool message body (text parts of a multimodal list count; images do not)."""
    if isinstance(content, str):
        return len(content)
    if isinstance(content, list):
        return sum(len(part.get("text") or "") for part in content if isinstance(part, dict))
    return 0


def _arguments(raw: Any) -> dict:
    if isinstance(raw, dict):
        return raw
    try:
        parsed = json.loads(raw) if isinstance(raw, str) else None
    except (json.JSONDecodeError, TypeError):
        return {}
    return parsed if isinstance(parsed, dict) else {}


def _connector_of(tool_name: str) -> str:
    """The connector that serves *tool_name*: a hosted app's name, an MCP server's name, else ``''``."""
    for prefix in (_HOSTED_CONNECTOR_PREFIX, _PARKED_MCP_PREFIX):
        if tool_name.startswith(prefix):
            return tool_name[len(prefix):].split("__", 1)[0]
    try:
        from tools.registry import registry
        toolset = registry.get_toolset_for_tool(tool_name) or ""
    except Exception:  # health: allow BLE001 -- attribution is best-effort; an unloaded registry names no connector
        return ""
    return toolset[len(_MCP_TOOLSET_PREFIX):] if toolset.startswith(_MCP_TOOLSET_PREFIX) else ""


def _bridged_connector(args: dict) -> str:
    """A deferred-bridge call's connector when every call it batches is served by the same one."""
    calls = args.get("calls")
    names = [c.get("name") for c in calls if isinstance(c, dict)] if isinstance(calls, list) else [args.get("name")]
    connectors = {_connector_of(n) for n in names if isinstance(n, str) and n}
    return connectors.pop() if len(connectors) == 1 else ""


def _describe_call(name: str, raw_args: Any) -> tuple[str, str]:
    """``(skill, connector)`` of one assistant tool call."""
    args = _arguments(raw_args)
    if name == _SKILL_TOOL:
        skill = args.get("name")
        return (skill.strip() if isinstance(skill, str) else ""), ""
    if name == _DEFERRED_BRIDGE:
        return "", _bridged_connector(args)
    return "", _connector_of(name)


def _call_index(messages: Iterable[dict]) -> dict[str, tuple[str, str, str]]:
    """``call id -> (tool name, skill, connector)`` from the assistant tool calls in *messages*."""
    index: dict[str, tuple[str, str, str]] = {}
    for msg in messages:
        if not isinstance(msg, dict) or msg.get("role") != "assistant":
            continue
        for call in msg.get("tool_calls") or ():
            if not isinstance(call, dict) or not call.get("id"):
                continue
            fn = call.get("function") or {}
            raw_name = fn.get("name")
            name = raw_name if isinstance(raw_name, str) else ""
            index[call["id"]] = (name, *_describe_call(name, fn.get("arguments")))
    return index


def included_results(first_sizes: dict[str, int], messages: list[dict]) -> tuple[IncludedResult, ...]:
    """The tool results *messages* carry at full size. *first_sizes* is the caller's memo of the body
    size each call id was first sent with; it gains newcomers and drops ids no longer carried."""
    calls = _call_index(messages)
    carried: list[IncludedResult] = []
    seen: set[str] = set()
    for msg in messages:
        if not isinstance(msg, dict) or msg.get("role") != "tool":
            continue
        call_id = msg.get("tool_call_id")
        if not isinstance(call_id, str) or not call_id or call_id in seen:
            continue
        seen.add(call_id)
        size = _carried_size(msg.get("content"))
        if size < first_sizes.setdefault(call_id, size):
            continue  # replaced in place by a smaller stand-in: no longer the result
        tool_name, skill, connector = calls.get(call_id, (msg.get("tool_name") or "", "", ""))
        carried.append(IncludedResult(call_id, tool_name or "", skill, connector))
    for gone in set(first_sizes) - seen:
        del first_sizes[gone]
    return tuple(carried)


def request_record(agent: Any, messages: Optional[list[dict]]) -> RequestRecord:
    """The request-ledger detail of the main-loop request *agent* just sent with *messages*."""
    memo = getattr(agent, "_request_result_sizes", None)
    if not isinstance(memo, dict):
        memo = agent._request_result_sizes = {}
    return RequestRecord(recorded_at=time.time(), results=included_results(memo, list(messages or ())))
