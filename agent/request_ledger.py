"""Which tool results one model request actually carried, as identifiers only.

``request_record(api_messages)`` reads the messages a main-loop request is about to send (the
OpenAI-format list every wire is converted from) and names each tool result it carries: the call id,
the producing tool, the skill a ``skill_view`` loaded, the connector (MCP server or hosted app) that
served it, and the size of the body carried. Content never leaves this function; the request ledger
stores the names and the size.

Every name is bounded before it is recorded, because a managed worker journals the record and the
owner's receipt refuses the whole usage write over one bad field (``_valid_request`` in
``persistence/sqlite/workers/_receipt.py``), which would wedge that worker's every later write. A name
longer than :data:`_FIELD_MAX` or holding a non-printable character is left blank (a call id like that
drops its result), a skill is named only when ``skill_view`` did not report a failure (the argument of
a failed call names nothing it loaded), and naming stops at :data:`_RESULTS_MAX` results or
:data:`_METADATA_BUDGET` encoded bytes. The request's counters, route and cost are recorded either way.

What a request carried is read from the final provider payload, not the message list: a result
counts only when the wire carries its call id (a native Responses checkpoint or a conversion can
drop it) and its body there is not a placeholder its owner wrote (an evicted screenshot, the pruned
output: :func:`carried_as_sent`), and not one the send path retired (its latched retire set). The
store's size rule stays behind that for history summaries and excerpts carried in place.

Naming the results is an explicit opt-in (``privacy.local_request_attribution`` in the profile's own
config.yaml, default off): with it off every request still records its counters, route and cost, and
its detail names no result. The answer is read per call from the config of the profile the call runs
in (a scoped home under the multiplex gateway, the worker's own home in a managed worker), and only a
literal ``true`` turns it on.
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
_FIELD_MAX = 512  # the owner receipt's bound on each name (persistence/sqlite/workers/_receipt.py)
_RESULTS_MAX = 4096  # the owner receipt's bound on results per request
_METADATA_BUDGET = 512 * 1024  # encoded bytes of names per request, well inside the 4 MiB journal and receipt


def _identifier(value: Any) -> str:
    """*value* as a recordable name: a printable string of at most :data:`_FIELD_MAX` characters, else ``''``."""
    return value if isinstance(value, str) and len(value) <= _FIELD_MAX and value.isprintable() else ""


def _reports_failure(content: Any) -> bool:
    """Whether a tool body is a JSON object reporting failure (``success`` false or a non-empty ``error``)."""
    if not isinstance(content, str) or not content.lstrip().startswith("{"):
        return False
    try:
        body = json.loads(content)
    except ValueError:
        return False
    return isinstance(body, dict) and (body.get("success") is False or bool(body.get("error")))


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


def included_results(messages: list[dict]) -> tuple[IncludedResult, ...]:
    """Each tool result *messages* carry, once per call id, with the size of the body carried."""
    calls = _call_index(messages)
    carried: list[IncludedResult] = []
    seen: set[str] = set()
    budget = _METADATA_BUDGET
    for msg in messages:
        if not isinstance(msg, dict) or msg.get("role") != "tool":
            continue
        call_id = _identifier(msg.get("tool_call_id"))
        if not call_id or call_id in seen:
            continue
        seen.add(call_id)
        tool_name, skill, connector = calls.get(call_id, (msg.get("tool_name") or "", "", ""))
        if skill and _reports_failure(msg.get("content")):
            skill = ""
        names = (call_id, _identifier(tool_name), _identifier(skill), _identifier(connector))
        budget -= len(json.dumps(names))
        if budget < 0 or len(carried) >= _RESULTS_MAX:
            break
        carried.append(IncludedResult(*names, _carried_size(msg.get("content"))))
    return tuple(carried)


def _wire_tool_bodies(payload: Any) -> Optional[dict[str, Any]]:
    """``wire call id -> body`` of every tool result the final provider payload carries, or ``None``
    when the payload shape is not one this reader knows (the caller then trusts the message list).

    Only a payload that declares tools is read: a tools-free request may flatten tool history into
    plain text (``agent/tool_history_as_text.py``), where no carrier names a call id."""
    if not isinstance(payload, dict) or not (payload.get("tools") or payload.get("toolConfig")):
        return None
    items = payload.get("input")
    if isinstance(items, list):  # Responses: function_call_output items
        return {i.get("call_id"): i.get("output") for i in items
                if isinstance(i, dict) and i.get("type") == "function_call_output" and isinstance(i.get("call_id"), str)}
    messages = payload.get("messages")
    if not isinstance(messages, list):
        return None
    bodies: dict[str, Any] = {}
    for msg in messages:
        if not isinstance(msg, dict):
            continue
        if msg.get("role") == "tool" and isinstance(msg.get("tool_call_id"), str):  # Chat Completions
            bodies.setdefault(msg["tool_call_id"], msg.get("content"))
        elif isinstance(msg.get("content"), list):  # Anthropic: tool_result blocks inside a user turn
            for block in msg["content"]:
                if not isinstance(block, dict):
                    continue
                if block.get("type") == "tool_result" and isinstance(block.get("tool_use_id"), str):
                    bodies.setdefault(block["tool_use_id"], block.get("content"))
                elif isinstance(block.get("toolResult"), dict):  # Bedrock Converse
                    result = block["toolResult"]
                    if isinstance(result.get("toolUseId"), str):
                        bodies.setdefault(result["toolUseId"], result.get("content"))
    return bodies


def _wire_ids(call_id: str) -> tuple[str, ...]:
    """The ids a stored call id can take on a wire, from each converter's own id mapping."""
    from agent.anthropic_message_convert import _sanitize_tool_id
    from agent.codex_responses_adapter import _clamp_responses_call_id, _split_responses_tool_id
    responses_id = _split_responses_tool_id(call_id)[0] or call_id
    return (call_id, _sanitize_tool_id(call_id), _clamp_responses_call_id(responses_id))


def _is_replacement(body: Any) -> bool:
    """Whether a carried body is a context-management stand-in, named by the placeholder its owner wrote."""
    from agent.context_compressor import _PRUNED_TOOL_PLACEHOLDER
    from agent.image_eviction_policy import REPLACEMENT_TEXTS, SCREENSHOT_SUMMARY_PREFIX
    if isinstance(body, str):
        return body == _PRUNED_TOOL_PLACEHOLDER or body.startswith(SCREENSHOT_SUMMARY_PREFIX)
    if isinstance(body, list):
        return any(isinstance(p, dict) and p.get("text") in REPLACEMENT_TEXTS for p in body)
    return False


def carried_as_sent(results: Iterable[IncludedResult], payload: Any, replaced_ids: Iterable[str] = ()) -> tuple[IncludedResult, ...]:
    """The *results* the final provider *payload* actually carries as first sent: a result whose
    call id the payload does not carry (dropped in conversion) or whose body there is a placeholder
    (an evicted screenshot, a cleared output), or that a send-path pass retired (*replaced_ids*), is
    not carried."""
    bodies = _wire_tool_bodies(payload)
    retired = set(replaced_ids)
    kept = []
    for result in results:
        if result.tool_call_id in retired:
            continue
        if bodies is not None:
            wire = next((bodies[w] for w in _wire_ids(result.tool_call_id) if w in bodies), _MISSING)
            if wire is _MISSING or _is_replacement(wire):
                continue
        kept.append(result)
    return tuple(kept)


_MISSING = object()


def attribution_enabled() -> bool:
    """Whether this profile opted in to naming the tool results each request carried (default off)."""
    try:
        from hermes_cli.config import load_config_readonly
        privacy = load_config_readonly().get("privacy")
    except Exception:  # health: allow BLE001 -- an unreadable config is not an opt-in
        return False
    return isinstance(privacy, dict) and privacy.get("local_request_attribution") is True


def request_record(messages: Optional[list[dict]], payload: Any = None, replaced_ids: Iterable[str] = ()) -> RequestRecord:
    """The request-ledger detail of a main-loop request sent with *messages*, recorded now; it names
    the carried results only when the profile opted in (:func:`attribution_enabled`), and only those
    the final provider *payload* carried as first sent (:func:`carried_as_sent`)."""
    results: tuple[IncludedResult, ...] = ()
    if attribution_enabled():
        results = carried_as_sent(included_results(list(messages or ())), payload, replaced_ids)
    return RequestRecord(recorded_at=time.time(), results=results)
