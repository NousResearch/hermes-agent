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

The size is what keeps a cleared result from being charged for every later turn: context management
replaces old bodies in place (the pruned placeholder, the duplicate marker, a one-line summary or an
excerpt), always smaller than the body first sent, and the store skips a result carried smaller than
the body its spans first recorded. The rule lives in the store, so it holds across a resumed process.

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


def attribution_enabled() -> bool:
    """Whether this profile opted in to naming the tool results each request carried (default off)."""
    try:
        from hermes_cli.config import load_config_readonly
        privacy = load_config_readonly().get("privacy")
    except Exception:  # health: allow BLE001 -- an unreadable config is not an opt-in
        return False
    return isinstance(privacy, dict) and privacy.get("local_request_attribution") is True


def request_record(messages: Optional[list[dict]]) -> RequestRecord:
    """The request-ledger detail of a main-loop request sent with *messages*, recorded now; it names
    the carried results only when the profile opted in (:func:`attribution_enabled`)."""
    results = included_results(list(messages or ())) if attribution_enabled() else ()
    return RequestRecord(recorded_at=time.time(), results=results)
