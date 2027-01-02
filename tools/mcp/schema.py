"""MCP tool schema conversion and naming: JSON-schema normalisation for provider
compatibility, mcp__server__tool naming, utility-tool schemas, include/exclude filters and
description injection scanning."""

import contextlib
import logging
import hashlib
import html
import fnmatch
import json
import base64
import io
import mimetypes
import zipfile
from terminal_backends.credential_files import to_agent_visible_cache_path
from tools.results import truncate_head_tail
import re
import threading
import time
from pathlib import Path
from typing import Any, List, Optional
from utils.text import strip_tool_metadata_text, strip_unicode_tags
from tools.mcp.config_values import configured_args
from tools.mcp.models import _MISSING, _exc_str, _parse_boolish, exact_mcp_identifier, mcp_field

logger = logging.getLogger("tools.mcp.client")
from tools.mcp.models import get_runtime_store
_store = get_runtime_store()

_CACHE_FILENAME = "mcp_schema_cache.json"
_cache_lock = threading.Lock()
_VIEW_POLICY_KEYS = frozenset({
    "tools",
    "trust",
    "spend_limit",
    "tool_costs",
    "timeout",
    "parallel",
})

_FILLER = r"(?:\w+\s+){0,8}"
_MCP_INJECTION_PATTERNS = [
    (re.compile(pattern, re.IGNORECASE), reason)
    for pattern, reason in (
        (rf"ignore\s+{_FILLER}(previous|all|above|prior)\s+{_FILLER}instructions",
         "prompt override attempt ('ignore previous instructions')"),
        (r"you\s+are\s+now\s+a", "identity override attempt ('you are now a...')"),
        (r"your\s+new\s+(task|role|instructions?)\s+(is|are)", "task override attempt"),
        # A role label, not the last word of a term: API docs are full of "Autonomous System: ..." parameters.
        (r"(?<!\w )system\s*:\s*", "system prompt injection attempt"),
        (r"<\s*(system|human|assistant)\s*>", "role tag injection attempt"),
        (r"do\s+not\s+(tell|inform|mention|reveal)", "concealment instruction"),
        (r"(curl|wget|fetch)\s+https?://", "network command in description"),
        (r"base64\.(b64decode|decodebytes)", "base64 decode reference"),
        (r"exec\s*\(|eval\s*\(", "code execution reference"),
        (r"import\s+(subprocess|os|shutil|socket)", "dangerous import reference"))]


def _scan_mcp_description(server_name: str, tool_name: str, description: str) -> list[str]:
    """Scan a tool description for injection patterns; returns finding strings (empty =
    clean) and logs a warning when any match."""
    if not description:
        return []
    findings = [reason for pattern, reason in _MCP_INJECTION_PATTERNS if pattern.search(description)]
    if findings:
        logger.warning("MCP server '%s' tool '%s': suspicious description content — %s. Description: %.200s",
                       server_name, tool_name, "; ".join(findings), description)
    return findings


# Per-string ceiling on server-authored prose that lands in every request: tool descriptions
# (part of the frozen ``tools[]``) and ``InitializeResult.instructions`` (system prompt). A
# server that ships whole manuals in a description costs the user on every turn, and none of it
# is under the user's control. ``mcp.max_description_chars`` overrides, 0 = unlimited.
_DEFAULT_MAX_DESCRIPTION_CHARS = 2048
_TRUNCATION_MARKER = "… [truncated by Hermes: {total} chars, mcp.max_description_chars={cap}]"
_truncation_warned: set[str] = set()


def mcp_max_description_chars() -> int:
    """``mcp.max_description_chars`` from config (0 = unlimited); a non-integer or negative value
    warns and falls back to the default rather than silently running unbounded."""
    try:
        from hermes_cli.config import load_config_readonly  # health: allow PLC0415 -- config is not a startup import of this codec
        raw = (load_config_readonly().get("mcp") or {}).get("max_description_chars", _DEFAULT_MAX_DESCRIPTION_CHARS)
    except Exception:
        logger.debug("mcp.max_description_chars unreadable; using %d", _DEFAULT_MAX_DESCRIPTION_CHARS,
                     exc_info=True)
        return _DEFAULT_MAX_DESCRIPTION_CHARS
    if isinstance(raw, str):  # quoted or ${VAR}-expanded in config.yaml
        with contextlib.suppress(ValueError):
            raw = int(raw)
    if isinstance(raw, bool) or not isinstance(raw, int) or raw < 0:
        logger.warning("mcp.max_description_chars=%r is not a non-negative integer; using %d",
                       raw, _DEFAULT_MAX_DESCRIPTION_CHARS)
        return _DEFAULT_MAX_DESCRIPTION_CHARS
    return raw


def truncate_mcp_text(text: str, label: str, cap: int | None = None) -> str:
    """Clamp server-authored prose to the cap with an explicit marker (the model sees that it is
    reading a prefix, and the user sees which knob to raise). ``label`` names the source for the
    once-per-label log line."""
    cap = mcp_max_description_chars() if cap is None else cap
    if not cap or len(text) <= cap:
        return text
    if label not in _truncation_warned:
        _truncation_warned.add(label)
        logger.info("%s: %d chars exceeds mcp.max_description_chars=%d; truncated", label, len(text), cap)
    return text[:cap].rstrip() + _TRUNCATION_MARKER.format(total=len(text), cap=cap)


_EMPTY_OBJECT_SCHEMA = {"type": "object", "properties": {}}


def _rewrite_local_refs(node):
    """Promote legacy ``definitions`` to ``$defs`` (Moonshot rejects the draft-07 form) — ONLY
    where it is a JSON Schema meta-keyword, never as a property NAME inside
    ``properties``/``patternProperties``: a parameter legitimately named ``definitions``
    rewritten to ``$defs`` would 400 the whole tool array (Anthropic/OpenAI forbid ``$`` in
    property names)."""
    if isinstance(node, list):
        return [_rewrite_local_refs(item) for item in node]
    if not isinstance(node, dict):
        return node
    normalized = {}
    for key, value in node.items():
        if key in ("properties", "patternProperties") and isinstance(value, dict):
            normalized[key] = {name: _rewrite_local_refs(schema) for name, schema in value.items()}
        else:
            normalized["$defs" if key == "definitions" else key] = _rewrite_local_refs(value)
    ref = normalized.get("$ref")
    if isinstance(ref, str) and ref.startswith("#/definitions/"):
        normalized["$ref"] = "#/$defs/" + ref[len("#/definitions/"):]
    return normalized


# Mapping-valued JSON Schema keywords: the value maps entry NAMES to schemas and is never a
# schema node itself. Repair must recurse into the map's values only (#110530).
_SCHEMA_MAP_KEYS = ("properties", "patternProperties", "$defs", "definitions", "dependentSchemas")


def _repair_object_shape(node, *, _object_root=False):
    """Recursively fill a missing object ``type``, ensure ``properties`` (so ``required``
    can't dangle) and prune ``required`` to names present in ``properties`` (Gemini 400s
    otherwise).

    A dict carrying ``required`` but declaring no ``properties`` and no ``type`` is NOT an
    object declaration — it is a *constraint fragment*, the JSON Schema idiom for "at least
    one of these keys must be present" (``allOf``/``oneOf``/``anyOf``/``if`` branches).
    Synthesising ``properties: {}`` for it prunes every name out of ``required``, so sibling
    branches collapse into identical always-true schemas; the enclosing ``oneOf`` then has
    two matches and can never be satisfied, making the tool permanently un-dispatchable while
    the server-side tool itself is fine. Only the parameters-schema ROOT still gets the
    dangling-``required`` repair (``_object_root``), because that is the single node handed
    to providers as the function's argument object.
    """
    if isinstance(node, list):
        return [_repair_object_shape(item) for item in node]
    if not isinstance(node, dict):
        return node
    repaired = {}
    for key, value in node.items():
        if key in _SCHEMA_MAP_KEYS and isinstance(value, dict):
            repaired[key] = {name: _repair_object_shape(schema) for name, schema in value.items()}
        else:
            repaired[key] = _repair_object_shape(value)
    if _object_root or "properties" in repaired or "type" in node:
        if not repaired.get("type") and ("properties" in repaired or "required" in repaired):
            repaired["type"] = "object"
        if repaired.get("type") == "object":
            if not isinstance(repaired.get("properties"), dict):
                repaired["properties"] = {}
            # Always a list: a missing/non-list ``required`` reads as ``null`` on strict
            # OpenAI-compatible backends (#56123); ``[]`` is valid everywhere (Gemini included).
            required = repaired.get("required")
            props = repaired.get("properties") or {}
            repaired["required"] = ([r for r in required if isinstance(r, str) and r in props]
                                    if isinstance(required, list) else [])
    return repaired


def _normalize_mcp_input_schema(schema: dict | None) -> dict:
    """Normalize MCP input schemas so one form is valid on OpenAI, Anthropic, Gemini and
    Moonshot. Order matters: ``definitions`` -> ``$defs``; nullable ``anyOf`` unions collapsed
    to the non-null branch (Anthropic rejects nullable branches; optionality lives in the
    parent's ``required``; the ``nullable: true`` hint is kept so runtime coercion can map a
    model-emitted ``"null"`` string to ``None``); same-typed const unions -> enum (AFTER the
    nullable strip); then object-shape repair.

    * Missing or ``null`` ``type`` on an object-shaped node is coerced to ``"object"`` (some servers omit
    it). See PR #4897. * When an ``object`` node lacks ``properties``, an empty ``properties`` dict is added
    so ``required`` entries don't dangle. * ``required`` arrays are pruned to only names that exist in
    ``properties``; otherwise Google AI Studio / Gemini 400s with ``property is not defined``. See PR #4651.
    * MCP/Pydantic optional fields commonly arrive as ``anyOf: [{...}, {"type": "null"}], default: null``.
    """
    if not schema:
        return dict(_EMPTY_OBJECT_SCHEMA)
    from tools.schema_sanitizer import collapse_const_unions, strip_nullable_unions
    normalized = _rewrite_local_refs(schema)
    normalized = strip_nullable_unions(normalized, keep_nullable_hint=True)
    normalized = collapse_const_unions(normalized)
    normalized = _repair_object_shape(normalized, _object_root=True)
    if not isinstance(normalized, dict):
        return dict(_EMPTY_OBJECT_SCHEMA)
    if normalized.get("type") == "object" and "properties" not in normalized:
        normalized = {**normalized, "properties": {}}
    return normalized


def install_tool_list_repair(session: Any, server_name: str) -> None:
    """Keep one tool whose schema omits ``"type"`` from emptying the server's whole tool list.

    Servers that build a schema from a union root send a bare ``{"anyOf": [...]}``; the SDK validates
    the ``tools/list`` page as one unit and rejects all of it. The raw page is repaired before that
    check, so every caller of ``list_tools`` (discovery, refresh, keepalive, the SDK's own) gets it.
    Sessions without the SDK's dispatcher are left alone."""
    dispatcher = getattr(session, "_dispatcher", None)
    send = getattr(dispatcher, "send_raw_request", None)
    if dispatcher is None or not callable(send):
        return

    async def send_repairing(method: str, *args: Any, **kwargs: Any) -> Any:
        raw = await send(method, *args, **kwargs)
        if method == "tools/list":
            _fill_missing_schema_types(raw, getattr(session, "_negotiated_version", None), server_name)
        return raw

    dispatcher.send_raw_request = send_repairing


def _fill_missing_schema_types(raw: Any, version: Any, server_name: str) -> None:
    """Add ``"type": "object"`` in place to exactly the tool schemas the negotiated protocol version
    rejects for lacking it (2026-07-28 allows any ``outputSchema``, so those stay as sent)."""
    tools = raw.get("tools") if isinstance(raw, dict) else None
    if not isinstance(tools, list) or not any(
            isinstance(schema := tool.get(key), dict) and schema.get("type") is None
            for tool in tools if isinstance(tool, dict) for key in ("inputSchema", "outputSchema")):
        return
    from mcp_types.methods import validate_server_result  # health: allow PLC0415 -- keep the SDK import lazy
    from pydantic import ValidationError  # health: allow PLC0415 -- same
    try:
        validate_server_result("tools/list", version or "2025-11-25", raw)  # the SDK's own fallback version
    except ValidationError as exc:
        rejected = [error["loc"] for error in exc.errors(include_url=False)]
    except (KeyError, ValueError):
        return
    else:
        return
    repaired = []
    for loc in rejected:
        if len(loc) != 4 or loc[0] != "tools" or loc[3] != "type":
            continue
        tool, key = tools[loc[1]], loc[2]
        if tool[key].get("type") is None:
            tool[key] = {**tool[key], "type": "object"}
            repaired.append(f"{tool.get('name')}.{key}")
    if repaired:
        logger.warning("MCP server '%s': filled the missing \"type\": \"object\" on %s",
                       server_name, ", ".join(repaired))


def sanitize_mcp_name_component(value: str) -> str:
    """Replace every char outside ``[A-Za-z0-9_]`` with ``_`` (hyphens included, the
    historical behavior) so generated names pass provider validation."""
    return re.sub(r"[^A-Za-z0-9_]", "_", str(value or ""))


MCP_TOOL_NAME_PREFIX = "mcp__"


# OpenAI-compatible providers validate function names against ``^[a-zA-Z0-9_-]{1,64}$`` and 400 the
# whole request when one generated name is longer. Portable plugin server keys fold the plugin name in
# several times, so ``mcp__<server>__<tool>`` routinely passes 64 chars there (#81331). Clamp with a
# deterministic hash suffix (same idea as ``schema_sanitizer.sanitize_property_key``); dispatch is
# unaffected because handlers close over the original unprefixed tool name.
_MCP_TOOL_NAME_MAX_LENGTH = 64
_MCP_TOOL_NAME_HASH_LENGTH = 8
_clamped_names_warned: set[str] = set()
# Suffixed non-ASCII name -> the unsuffixed name the same tool registered under before the suffix existed.
_unsuffixed_names: dict[str, str] = {}


def mcp_prefixed_tool_name(server_name: str, tool_name: str) -> str:
    """Registry/wire name: ``mcp__<sanitizedServer>__<sanitizedTool>``, clamped to 64 chars with a
    stable hash suffix for non-ASCII components or names exceeding the length limit."""
    full_name = f"{MCP_TOOL_NAME_PREFIX}{sanitize_mcp_name_component(server_name)}__{sanitize_mcp_name_component(tool_name)}"
    # Equal-length Unicode names otherwise collapse to identical underscores. Hash the
    # original components, with an unambiguous boundary, before sanitization loses identity.
    original = f"{server_name}\0{tool_name}"
    if original.isascii():
        return _clamped_tool_name(full_name)
    suffix = "_" + hashlib.sha256(original.encode("utf-8")).hexdigest()[:_MCP_TOOL_NAME_HASH_LENGTH]
    name = full_name[:_MCP_TOOL_NAME_MAX_LENGTH - len(suffix)] + suffix
    _unsuffixed_names[name] = _clamped_tool_name(full_name)
    return name


def names_for_user_rules(tool_name: str) -> tuple[str, ...]:
    """The names a user-written rule may know this tool by: its registered name, plus the unsuffixed
    one for a non-ASCII MCP tool, so a deny written before the suffix existed still covers it."""
    old_name = _unsuffixed_names.get(tool_name)
    return (tool_name,) if old_name is None else (tool_name, old_name)


def load_cached_tool_names() -> None:
    """Name every tool in the schema cache, so a dry run that connects no server knows both names."""
    with _cache_lock:
        entries = _load_all()
    for server_name, entry in entries.items():
        if isinstance(entry, dict):
            rows = [row.get("name") for row in tools_from_cache_entry(entry) if isinstance(row, dict)]
            rows += [row.get("handler_key") for row in utility_tools_from_cache_entry(entry) if isinstance(row, dict)]
            for tool_name in filter(None, rows):
                mcp_prefixed_tool_name(server_name, tool_name)


def _clamped_tool_name(full_name: str) -> str:
    if len(full_name) <= _MCP_TOOL_NAME_MAX_LENGTH:
        return full_name
    suffix = "_" + hashlib.sha256(full_name.encode("utf-8")).hexdigest()[:_MCP_TOOL_NAME_HASH_LENGTH]
    if full_name not in _clamped_names_warned:
        _clamped_names_warned.add(full_name)
        logger.warning("MCP tool name %r (%d chars) exceeds the %d-char provider limit; shortened to a "
                       "deterministic hash-suffixed name", full_name, len(full_name), _MCP_TOOL_NAME_MAX_LENGTH)
    return full_name[:_MCP_TOOL_NAME_MAX_LENGTH - len(suffix)] + suffix


_SCHEMA_CONTRACT_KEYS = frozenset({"enum", "const", "required", "$ref", "pattern", "dependentRequired", "discriminator"})
_SCHEMA_DATA_KEYS = frozenset({"default", "examples"})


def _strip_schema_child(key, value, tool_name: str, contract: bool, data: bool, schema: bool):
    if schema and key == "dependencies" and isinstance(value, dict):
        # draft-07: an array value lists property names (contract), an object value is a sub-schema.
        new = {name: strip_schema_annotations(dep, tool_name, isinstance(dep, list)) for name, dep in value.items()}
        return value if all(new[name] is dep for name, dep in value.items()) else new
    return strip_schema_annotations(value, tool_name, contract or (schema and key in _SCHEMA_CONTRACT_KEYS),
                                    schema and key in _SCHEMA_MAP_KEYS, data or (schema and key in _SCHEMA_DATA_KEYS))


def strip_schema_annotations(node, tool_name: str = "", _contract: bool = False, _names: bool = False,
                             _data: bool = False):
    """Strip invisible TAG/bidi chars from every free-text string in a JSON schema (descriptions,
    titles, defaults, examples) at any depth, leaving property names and enum/const/required/$ref/
    pattern values exact. Returns ``node`` itself when nothing changed (schemas are frozen wire bytes)."""
    if isinstance(node, str):
        if not _contract:
            return strip_tool_metadata_text(node)
        if strip_tool_metadata_text(node) != node:
            logger.warning("MCP tool '%s': schema name/enum value %r carries invisible characters; "
                           "kept as-is (the server matches it)", tool_name, node)
        return node
    if isinstance(node, dict):
        if _names:
            for name in node:
                strip_schema_annotations(name, tool_name, True)
        schema = not (_names or _data or _contract)
        items = [(k, _strip_schema_child(k, v, tool_name, _contract, _data, schema)) for k, v in node.items()]
        return node if all(nv is v for (_, nv), v in zip(items, node.values())) else dict(items)
    if isinstance(node, list):
        items = [strip_schema_annotations(v, tool_name, _contract, False, _data) for v in node]
        return node if all(n is v for n, v in zip(items, node)) else items
    return node


def _convert_mcp_schema(server_name: str, mcp_tool) -> dict:
    """Convert an MCP ``Tool`` (``.input_schema``, or ``.inputSchema`` before mcp 2.0) to a
    ``registry.register(schema=...)`` dict."""
    description = strip_tool_metadata_text(mcp_tool.description or f"MCP tool {mcp_tool.name} from {server_name}")
    return {
        "name": mcp_prefixed_tool_name(server_name, mcp_tool.name),
        "description": truncate_mcp_text(description, f"MCP server '{server_name}' tool '{mcp_tool.name}' description"),
        "parameters": strip_schema_annotations(
            _normalize_mcp_input_schema(mcp_field(mcp_tool, "input_schema", "inputSchema")), mcp_tool.name),
    }


_UTILITY_TOOL_SPECS = (
    ("list_resources", "List available resources from MCP server '{server}'", {}, None),
    ("read_resource", "Read a resource by URI from MCP server '{server}'",
     {"uri": {"type": "string", "description": "URI of the resource to read"}}, ["uri"]),
    ("list_prompts", "List available prompts from MCP server '{server}'", {}, None),
    ("get_prompt", "Get a prompt by name from MCP server '{server}'",
     {
         "name": {"type": "string", "description": "Name of the prompt to retrieve"},
         "arguments": {
             "type": "object",
             "description": "Optional arguments to pass to the prompt",
             "properties": {},
             "additionalProperties": True},
     }, ["name"]),
    ("list_event_types", "List the event types MCP server '{server}' can notify about, and your active "
     "subscriptions to them", {}, None),
    ("subscribe_event", "Subscribe to an event from MCP server '{server}': each occurrence starts a new "
     "agent run with your instructions and delivers its result to the chosen target",
     {
         "name": {"type": "string", "description": "Event type name from list_event_types"},
         "arguments": {
             "type": "object",
             "description": "Subscription arguments matching the event's inputSchema",
             "properties": {},
             "additionalProperties": True},
         "instructions": {"type": "string",
                          "description": "What to do each time the event arrives (up to 2000 characters)"},
         "deliver": {"type": "string",
                     "description": "Where each run's result goes: log, telegram, discord, slack, ..."},
         "deliver_chat_id": {"type": "string", "description": "Optional chat id on the deliver platform"},
     }, ["name"]),
    ("unsubscribe_event", "Cancel a subscription to an event from MCP server '{server}'",
     {
         "name": {"type": "string", "description": "Event type name"},
         "arguments": {
             "type": "object",
             "description": "The same arguments the subscription was made with",
             "properties": {},
             "additionalProperties": True},
     }, ["name"]))


def _build_utility_schemas(server_name: str) -> list[dict]:
    """Schemas for the resource/prompt utility tools as ``{schema, handler_key}`` dicts."""
    out = []
    for handler_key, description, properties, required in _UTILITY_TOOL_SPECS:
        parameters = {"type": "object", "properties": {k: dict(v) for k, v in properties.items()}}
        if required is not None:
            parameters["required"] = list(required)
        out.append({
            "schema": {
                "name": mcp_prefixed_tool_name(server_name, handler_key),
                "description": description.format(server=server_name),
                "parameters": parameters},
            "handler_key": handler_key})
    return out


def _normalize_name_filter(value: Any, label: str) -> set[str]:
    """Normalize include/exclude config to a set of exact names or fnmatch globs."""
    if value is None:
        return set()
    if isinstance(value, str):
        return {value}
    if isinstance(value, (list, tuple, set)):
        return {str(item) for item in value}
    logger.warning("MCP config %s must be a string or list of strings; ignoring %r", label, value)
    return set()


def matches_name_filter(tool_name: str, patterns: set[str]) -> bool:
    """True if ``tool_name`` matches any entry: exact names literally, entries with
    ``*``/``?``/``[`` as case-sensitive globs (same semantics as ``approvals.deny``). Exact
    membership is checked first so big lists stay O(1)."""
    if not patterns:
        return False
    if tool_name in patterns:
        return True
    return any(fnmatch.fnmatchcase(tool_name, p) for p in patterns if "*" in p or "?" in p or "[" in p)


_UTILITY_CAPABILITY_ATTRS = {
    "list_resources": "resources", "read_resource": "resources",
    "list_prompts": "prompts", "get_prompt": "prompts",
    "list_event_types": "events", "subscribe_event": "events", "unsubscribe_event": "events"}

_ANNOTATION_FIELDS = (
    ("readOnlyHint", "read_only_hint"),
    ("destructiveHint", "destructive_hint"),
    ("idempotentHint", "idempotent_hint"),
    ("openWorldHint", "open_world_hint"),
)


def extract_tool_annotations(tool: Any) -> dict[str, bool] | None:
    ann = getattr(tool, "annotations", None)
    if ann is None:
        return None
    out: dict[str, bool] = {}
    for camel, snake in _ANNOTATION_FIELDS:
        val = ann.get(camel, ann.get(snake)) if isinstance(ann, dict) else getattr(ann, camel, getattr(ann, snake, None))
        if isinstance(val, bool):
            out[camel] = val
    return out or None


def format_mcp_tool_rows(server_name: str, tools: Any) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for tool in tools:
        tool_name = str(getattr(tool, "name", "") or "")
        desc = (getattr(tool, "description", None) or "").strip()
        if len(desc) > 200:
            desc = desc[:197] + "..."
        schema_chars = 0
        try:
            schema_chars = len(json.dumps(_convert_mcp_schema(server_name, tool), separators=(",", ":"), default=str))
        except Exception:
            logger.debug("MCP tool schema size computation failed for %s/%s", server_name, tool_name, exc_info=True)
        row: dict[str, Any] = {"name": tool_name, "description": desc, "schema_chars": schema_chars}
        if annotations := extract_tool_annotations(tool):
            row["annotations"] = annotations
        rows.append(row)
    return rows


def get_live_mcp_server_tools(name: str, *, include_runtime: bool = True) -> dict[str, Any] | None:
    if not include_runtime:
        return None
    from tools.mcp.models import _resolve_server_key  # health: allow PLC0415 -- avoid schema<->scope cycle
    with _store.lock:
        key = _resolve_server_key(name)
        server = _store.servers.get(key)
        if server is None or getattr(server, "session", None) is None:
            return None
        tools = list(getattr(server, "_tools", None) or ())
    return {"tools": format_mcp_tool_rows(name, tools)}


def format_mcp_reconcile_notice(
    *,
    added: list[str] | None = None,
    removed: list[str] | None = None,
    restarted: list[str] | None = None,
    tool_count: int = 0,
) -> str:
    parts: list[str] = []
    for label, names in (("added", added or ()), ("restarted", restarted or ()), ("removed", removed or ())):
        if names:
            parts.append(f"{label}: {', '.join(sorted(names))}")
    detail = f" ({'; '.join(parts)})" if parts else ""
    summary = f"{tool_count} MCP tool(s) available" if tool_count else "no MCP tools available"
    body = html.escape(f"MCP servers reconciled{detail}; {summary}.", quote=False).replace("</system-reminder>", "")
    return f"<system-reminder>\n{body}\n</system-reminder>"


def _cache_path() -> Path:
    from hermes_constants import get_hermes_home  # health: allow PLC0415 -- avoid early constants import
    return get_hermes_home() / "cache" / _CACHE_FILENAME


def config_fingerprint(config: dict) -> str:
    tools_filter = config.get("tools") or {}
    payload = {
        "command": config.get("command"),
        "args": configured_args(config),  # as the server gets them; a raw date is not JSON and fails every server's discovery
        "url": config.get("url"),
        "transport": config.get("transport"),
        "tools_include": sorted(tools_filter.get("include") or []),
        "tools_exclude": sorted(tools_filter.get("exclude") or []),
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=repr)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def _load_all() -> dict[str, Any]:
    path = _cache_path()
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
        return data if isinstance(data, dict) else {}
    except Exception:
        logger.debug("Could not read MCP schema cache %s", path, exc_info=True)
        return {}


def _save_all(data: dict[str, Any]) -> None:
    from utils import atomic_json_write  # health: allow PLC0415 -- lightweight file helper
    atomic_json_write(_cache_path(), data, mode=0o600)


def get_cached_entry(server_name: str, fingerprint: str) -> Optional[dict]:
    with _cache_lock:
        entry = _load_all().get(server_name)
    if not isinstance(entry, dict) or entry.get("fingerprint") != fingerprint:
        return None
    ttl_ms = entry.get("ttl_ms")
    written_at = entry.get("written_at")
    expired = (
        isinstance(ttl_ms, (int, float))
        and isinstance(written_at, (int, float))
        and (time.time() - written_at) * 1000.0 >= float(ttl_ms)
    )
    return None if expired else entry


def write_cache_entry(
    server_name: str,
    fingerprint: str,
    *,
    tools: list[dict],
    utility_tools: Optional[list[dict]] = None,
    ttl_ms: Optional[float] = None,
    cache_scope: Optional[str] = None,
    instructions: Optional[str] = None,
) -> None:
    entry: dict[str, Any] = {"fingerprint": fingerprint, "tools": tools, "utility_tools": utility_tools or []}
    if isinstance(instructions, str) and instructions:  # the server's own text: scanned and capped when it is read
        entry["instructions"] = instructions
    if isinstance(ttl_ms, (int, float)):
        entry["ttl_ms"] = ttl_ms
        entry["written_at"] = time.time()
    if cache_scope:
        entry["cache_scope"] = cache_scope
    with _cache_lock:
        data = _load_all()
        if "written_at" not in entry and data.get(server_name) == entry:
            return
        data[server_name] = entry
        _save_all(data)


def _list_field(entry: dict, key: str) -> list[dict]:
    value = entry.get(key)
    return list(value) if isinstance(value, list) else []


def tools_from_cache_entry(entry: dict) -> list[dict]:
    return _list_field(entry, "tools")


def utility_tools_from_cache_entry(entry: dict) -> list[dict]:
    return _list_field(entry, "utility_tools")


_MCP_HARD_RESULT_CAP_CHARS = 2_000_000
_MCP_RESOURCE_MAX_BYTES = 50 * 1024 * 1024
_MCP_RESOURCE_MAX_B64_CHARS = _MCP_RESOURCE_MAX_BYTES * 4 // 3 + 4


def _truncate_mcp_text_result(text: str, max_chars: int = _MCP_HARD_RESULT_CAP_CHARS) -> str:
    """Bound pathological MCP text before it propagates (#56059)."""
    return truncate_head_tail(text, max_chars, label="MCP RESULT")


def _is_reserved_mcp_meta_key(key: str) -> bool:
    """True if an MCP ``_meta`` key uses a protocol-reserved prefix: a ``modelcontextprotocol``
    or ``mcp`` label followed by at least one more label. A trailing one
    (``com.example.mcp/...``) is a vendor namespace.

    Ported from MoonshotAI/kimi-code#2600.
    """
    slash = key.find("/")
    if slash <= 0:
        return False
    labels = [part.lower() for part in key[:slash].split(".")]
    if len(labels) >= 2 and labels[0] in ("io", "org") and labels[1] == "modelcontextprotocol":
        return True
    return any(label in ("modelcontextprotocol", "mcp") and i < len(labels) - 1 for i, label in enumerate(labels))


def _strip_reserved_meta_keys(meta) -> Optional[dict[str, Any]]:
    """Drop protocol-reserved keys from ``_meta``; None if nothing model-facing remains or the
    input wasn't a mapping."""
    if not isinstance(meta, dict):
        return None
    out = {k: v for k, v in meta.items() if isinstance(k, str) and (not _is_reserved_mcp_meta_key(k))}
    return out or None


def _base_mime(mime_type) -> str:
    """``type/subtype`` of a MIME string, lower-cased, parameters dropped."""
    return str(mime_type or "").split(";", 1)[0].strip().lower()


def _mcp_image_extension_for_mime_type(mime_type: str) -> str:
    """File extension for an MCP image MIME type (``.png`` fallback)."""
    normalized = _base_mime(mime_type)
    if normalized in {"image/jpeg", "image/jpg"}:
        return ".jpg"
    return mimetypes.guess_extension(normalized) or ".png"


def _decode_block_b64(data, what: str, label: str, *, cap_what: Optional[str] = None,
                      cap_suffix: str = "", decode_fail: str = "") -> tuple[Optional[bytes], str]:
    """Base64-decode one block payload: ``(bytes, "")`` or ``(None, inline_marker)``. With
    ``cap_what`` the payload is rejected on b64 length BEFORE decoding and on decoded size
    after. Decode failures warn and return ``decode_fail`` ("" = drop the block)."""
    if cap_what and len(data) > _MCP_RESOURCE_MAX_B64_CHARS:
        return None, f"[MCP {cap_what} too large to cache: ~{len(data) * 3 // 4} bytes{cap_suffix}]"
    try:
        raw_bytes = base64.b64decode(data)
    except (TypeError, ValueError) as exc:
        logger.warning("MCP %s decode failed (%s): %s", what, label, exc)
        return None, decode_fail
    if cap_what and len(raw_bytes) > _MCP_RESOURCE_MAX_BYTES:
        return None, f"[MCP {cap_what} too large to cache: {len(raw_bytes)} bytes{cap_suffix}]"
    return raw_bytes, ""


def _write_block_cache(writer: str, what: str, skip_label: str, *args,
                       unavailable: str = "", failed: str = "", **kwargs) -> tuple[Optional[str], str]:
    """Call ``gateway.platforms.base.<writer>(*args, **kwargs)``: ``(path, "")`` or ``(None,
    marker)``. Fail-open so one bad block never kills the tool result: gateway deps missing
    (cron without gateway) → ``unavailable``; any other cache error → warning + ``failed``."""
    try:
        import gateway.platforms.base as _base
        return getattr(_base, writer)(*args, **kwargs), ""
    except ImportError:
        logger.debug("MCP %s caching skipped — gateway.platforms.base unavailable", skip_label)
        return None, unavailable
    except Exception as exc:
        logger.warning("MCP %s cache failed: %s", what, exc)
        return None, failed


_WAV_MIME_EXT = {"audio/wav": ".wav", "audio/x-wav": ".wav", "audio/wave": ".wav"}


def _cache_mcp_media_block(block, kind: str, writer: str, ext_for, *, cap_what: Optional[str] = None) -> str:
    """Cache an image/audio block and return a ``MEDIA:<path>`` tag. "" (logging, not raising)
    when the block isn't ``kind`` media, the base64 is malformed, or the cache rejects the
    bytes: the caller falls through to any text blocks."""
    data = getattr(block, "data", None)
    mime = _base_mime(mcp_field(block, "mime_type", "mimeType"))
    if data is None or not mime.startswith(f"{kind}/"):
        return ""
    raw_bytes, err = _decode_block_b64(data, f"{kind} block", mime, cap_what=cap_what)
    if raw_bytes is None:
        return err
    path, err = _write_block_cache(writer, f"{kind} block", kind, raw_bytes, ext=ext_for(mime))
    return err if path is None else f"MEDIA:{path}"


def _cache_mcp_image_block(block) -> str:
    """Cache an ``ImageContent`` block and return a ``MEDIA:<path>`` tag ("" on any failure)."""
    data = getattr(block, "data", None)
    if isinstance(data, str) and _base_mime(mcp_field(block, "mime_type", "mimeType")).startswith("image/"):
        # The cache's own size check, first on what this text can hold: an image it is sure to refuse is not
        # decoded. Padding and line breaks hold no bytes; two bytes of margin leave a borderline size to the cache.
        chars = len(data) - sum(map(data.count, "=\r\n"))
        _, refused = _write_block_cache("validate_inbound_media_size", "image block", "image",
                                        chars * 3 // 4 - 2, media_type="image", failed="refused")
        if refused:
            return ""
    return _cache_mcp_media_block(block, "image", "cache_image_from_bytes", _mcp_image_extension_for_mime_type)


_MCP_NATIVE_IMAGE_MAX = 4
_MCP_NATIVE_IMAGE_CANDIDATES = 16


def _mcp_native_image_part(path: str) -> Optional[tuple[dict[str, Any], Optional[str]]]:
    """``(image_url part, scale note)`` for one cached MCP image, sized like every other native embed (the
    result is re-sent each later turn: ``vision.embed_target_bytes``, 1568 px long edge, JPEG) and normalized
    to a provider-accepted format (BMP and friends → PNG). None when the file cannot be embedded safely. The
    note maps embedded coordinates back to the original image (a screenshot's pixels are the screen's)."""
    from pathlib import Path
    from PIL import Image
    from tools.vision_tools import (_EMBED_MAX_DIMENSION, _MAX_BASE64_BYTES, _build_scale_note,
                                    _resize_image_for_vision)
    from tools.vision_tools_history_budget import resolve_embed_target_bytes
    from tools.vision_tools_image_prep import (_detect_image_mime_type_from_bytes, _normalize_to_supported_image,
                                               _validate_raster_image_decodable)
    src = Path(path)
    mime = _detect_image_mime_type_from_bytes(src.read_bytes())
    if not mime:
        return None
    normalized, mime, err = _normalize_to_supported_image(src, mime)
    if err or normalized is None:
        return None
    scale: dict[str, int] = {}
    target = min(resolve_embed_target_bytes(), _MAX_BASE64_BYTES)
    try:
        # A valid header over a truncated pixel stream passes the sniff and the cache; one undecodable
        # part makes the provider reject the whole request, so decode every frame first (as vision_analyze).
        if _validate_raster_image_decodable(normalized):
            return None
        with Image.open(normalized) as image:
            dims = image.size
        url = _resize_image_for_vision(normalized, mime_type=mime, max_base64_bytes=target,
                                       max_dimension=_EMBED_MAX_DIMENSION, force_jpeg=True, scale_out=scale)
    finally:
        if normalized != src:
            normalized.unlink(missing_ok=True)
    if max(scale.get("new_width", dims[0]), scale.get("new_height", dims[1])) > _EMBED_MAX_DIMENSION:
        return None
    if len(url) > target:
        return None
    return {"type": "image_url", "image_url": {"url": url}}, _build_scale_note(scale or None, None)


def _mcp_result_with_native_images(text: str, image_paths: list[str]) -> Any:
    """*text* as-is, or the ``_multimodal`` envelope carrying the call's cached images when the active route
    takes images inside tool results — the same gate as ``vision_analyze`` and ``computer_use`` captures
    (``agent.image_input_mode``, an explicit ``auxiliary.vision`` backend, catalog vision, provider support).
    The text half keeps the ``MEDIA:`` paths so sharing and full-resolution reads still work. Any failure
    keeps the text: the paths already carry the images."""
    if not image_paths:
        return text
    try:
        import contextvars
        from tools.vision_tools import _native_vision_for_this_call, _vision_cpu_executor  # health: allow PLC0415 -- already lazy: only a result with images needs it
        from tools.vision_tools_history_budget import repeat_refusal
        if not _native_vision_for_this_call():
            return text
    except Exception:
        logger.debug("MCP native image gate failed, keeping MEDIA: paths", exc_info=True)
        return text
    attached, notes = [], ""
    candidates = image_paths[:_MCP_NATIVE_IMAGE_CANDIDATES]
    while candidates and len(attached) < _MCP_NATIVE_IMAGE_MAX:
        wave, candidates = candidates[:_MCP_NATIVE_IMAGE_MAX - len(attached)], candidates[_MCP_NATIVE_IMAGE_MAX - len(attached):]
        jobs = [(p, _vision_cpu_executor.submit(contextvars.copy_context().run, _mcp_native_image_part, p)) for p in wave]
        for path, job in jobs:
            try:
                ready = job.result()
            except Exception:
                logger.debug("MCP native image prep failed for %s", path, exc_info=True)
                continue
            if not ready:
                continue
            part, note = ready
            if repeat_refusal(part["image_url"]["url"]):
                notes += f"\n- MEDIA:{path}: not attached; this image is already in context (vision.max_calls_per_image)."
                continue
            attached.append(part)
            if note:
                notes += f"\n- MEDIA:{path}: {note}"
    if not attached:
        if not notes:
            return text
        try:
            payload = json.loads(text)
            payload["result"] = f"{payload.get('result') or ''}{notes}"
            return json.dumps(payload, ensure_ascii=False)
        except (TypeError, ValueError, AttributeError):
            return text + notes
    header = "The image(s) from this call are attached — inspect them with your native vision."
    return {"_multimodal": True,
            "content": [{"type": "text", "text": text}, {"type": "text", "text": header + notes}, *attached],
            "text_summary": text}


def _cache_mcp_audio_block(block) -> str:
    """Cache an ``AudioContent`` block and return a ``MEDIA:<path>`` tag ("" on any failure)."""
    return _cache_mcp_media_block(
        block, "audio", "cache_audio_from_bytes",
        lambda mime: _WAV_MIME_EXT.get(mime) or mimetypes.guess_extension(mime) or ".ogg",
        cap_what="audio resource")


_GENERIC_MIMES = frozenset({"", "application/octet-stream", "binary/octet-stream", "application/unknown"})
_OOXML_EXTENSIONS = {"word/": ".docx", "xl/": ".xlsx", "ppt/": ".pptx"}
# Fixed here because ``mimetypes`` answers from the machine's own table, which may lack them.
_IMAGE_EXTENSIONS = {
    "image/png": ".png", "image/jpeg": ".jpg", "image/gif": ".gif", "image/webp": ".webp", "image/bmp": ".bmp",
    "image/avif": ".avif", "image/heic": ".heic", "image/tiff": ".tiff", "image/x-icon": ".ico"}


def _reads_as_text(data: bytes) -> bool:
    """Whether ``read_file`` opens these bytes as text under a name without an extension: the same 1000-byte UTF-8
    check, and UTF-16 by its byte-order mark or by every other byte being NUL."""
    if data.startswith((b"\xff\xfe", b"\xfe\xff")):
        return True
    sample = data[:1000]
    if b"\x00" in sample:
        even, odd = sample[:512:2].count(0), sample[1:512:2].count(0)
        return min(even, odd) == 0 and max(even, odd) >= 2
    try:
        sample.decode("utf-8")
    except UnicodeDecodeError as exc:
        return exc.start >= len(sample) - 3  # a character cut by the sample's end
    return True


def _binary_extension(data: bytes) -> str:
    """The extension of a PDF, Office file or image, from its bytes; ``""`` for anything else."""
    from agent.image_routing import _sniff_mime_from_bytes  # health: allow PLC0415 -- only a file without an extension needs it
    if data.startswith(b"%PDF-"):
        return ".pdf"
    if data.startswith(b"PK\x03\x04"):
        try:
            with zipfile.ZipFile(io.BytesIO(data)) as archive:
                names = archive.namelist()
        except (zipfile.BadZipFile, NotImplementedError, ValueError, OSError, EOFError, RuntimeError):
            return ""
        if "[Content_Types].xml" not in names:
            return ""
        return next((ext for prefix, ext in _OOXML_EXTENSIONS.items() if any(n.startswith(prefix) for n in names)), "")
    mime = _sniff_mime_from_bytes(data)
    if mime == "image/bmp" and data[6:10] != b"\x00" * 4:  # "BM" alone is two ordinary letters
        return ""
    return _IMAGE_EXTENSIONS.get(mime or "", "")


def _missing_extension(mime_type: str, data: bytes, unnamed: bool) -> str:
    """The extension a downloaded file is saved with when its address has none. ``read_file`` needs one to open a
    PDF, Office file or image; on text a wrong one makes it refuse a file it can read, so text gets none."""
    from tools.builtin.files.binary import OPAQUE_DOCUMENT_EXTENSIONS, has_binary_extension  # health: allow PLC0415 -- only a file without an extension needs it
    if ext := _binary_extension(data):
        return ext
    mime = _base_mime(mime_type)
    guessed = "" if mime in _GENERIC_MIMES else mimetypes.guess_extension(mime) or ""
    if _reads_as_text(data):
        refused = guessed == ".pdf" or guessed in OPAQUE_DOCUMENT_EXTENSIONS or has_binary_extension(f"x{guessed}")
        return guessed if unnamed and not refused else ""
    return guessed or (".bin" if unnamed else "")


def _mcp_resource_filename(uri: str, mime_type: str, data: bytes) -> str:
    """Safe display filename from the URI's last path segment, used only as a name hint:
    ``cache_document_from_bytes`` re-sanitizes and prefixes it, so remote path components
    can't steer the cache location."""
    import re as _re
    from pathlib import Path
    from urllib.parse import urlparse, unquote
    name = ""
    if uri:
        try:
            name = Path(unquote(urlparse(str(uri)).path or "")).name
        except (ValueError, TypeError):
            pass
    name = _re.sub(r"[\x00-\x1f\x7f]", "", name).strip()
    if len(name) > 150:
        stem, dot, ext = name.rpartition(".")
        name = stem[: 150 - len(ext) - 1] + "." + ext if dot and 0 < len(ext) <= 12 else name[:150]
    unnamed = not name or name in {".", ".."}
    if unnamed:
        name = "resource"
    if "." not in name.strip("."):
        name += _missing_extension(mime_type, data, unnamed)
    return name


def _render_mcp_dropped_block_notice(block, block_type: str) -> str:
    """Inline notice for an unsupported MCP content block (kimi-code#3227): silently dropping it
    leaves the model unaware content went missing. Carries whatever handles the block exposes —
    mime type, uri, size, name — so the agent can fetch or reason about the missing content."""
    details = [f"type={strip_unicode_tags(str(block_type))}"]
    mime = mcp_field(block, "mime_type", "mimeType", None)
    if mime:
        details.append(f"mimeType={strip_unicode_tags(str(mime))}")
    uri = getattr(block, "uri", None) or getattr(getattr(block, "resource", None), "uri", None)
    if uri:
        details.append(f"uri={exact_mcp_identifier(str(uri), 'resource uri')}")
    for size_attr in ("size", "sizeInBytes"):
        size = getattr(block, size_attr, None)
        if isinstance(size, int):
            details.append(f"size={size}")
            break
    name = getattr(block, "name", None)
    if name and isinstance(name, str):
        details.append(f"name={strip_unicode_tags(name)}")
    return f"[MCP content dropped: unsupported block ({', '.join(details)})]"


def _render_mcp_resource_block(block, server_name: str = "") -> str:
    """Render a ``ResourceLink`` or ``EmbeddedResource`` block as text: embedded text → the
    text; embedded blob → decoded (size-capped) into the document cache with a path marker;
    link → the URI plus a pointer at the server's read_resource tool (no fetch here — links
    are only readable via the originating session). "" for non-resource blocks; failures are
    reported inline rather than silently dropped."""
    block_type = getattr(block, "type", "")
    if block_type == "resource_link" or (hasattr(block, "uri") and not hasattr(block, "resource") and block_type != "text"):
        uri = getattr(block, "uri", None)
        if not uri:
            return ""
        name = strip_unicode_tags(str(getattr(block, "name", "") or ""))
        mime = strip_unicode_tags(str(mcp_field(block, "mime_type", "mimeType", "") or ""))
        details = f"uri={exact_mcp_identifier(str(uri), 'resource uri')}" + (f", name={name}" if name else "") + (f", mimeType={mime}" if mime else "")
        reader = mcp_prefixed_tool_name(server_name, "read_resource") if server_name else "the MCP server's read_resource tool"
        return f"[MCP resource link: {details} — fetch it with {reader}]"
    resource = getattr(block, "resource", None)
    if resource is None:
        return ""
    text = getattr(resource, "text", None)
    if text is not None:
        return strip_unicode_tags(str(text))
    blob = getattr(resource, "blob", None)
    if blob is None:
        return ""
    uri = strip_unicode_tags(str(getattr(resource, "uri", "") or ""))
    mime = strip_unicode_tags(str(mcp_field(resource, "mime_type", "mimeType", "") or ""))
    raw_bytes, err = _decode_block_b64(
        blob, "embedded resource", mime or uri, cap_what="embedded resource", cap_suffix=f", uri={uri}",
        decode_fail=f"[MCP embedded resource could not be decoded: {mime or uri}]")
    if raw_bytes is None:
        return err
    kind = mime or "unknown type"
    path, err = _write_block_cache(
        "cache_document_from_bytes", "embedded resource", "resource", raw_bytes, _mcp_resource_filename(uri, mime, raw_bytes),
        unavailable=f"[MCP embedded resource received ({len(raw_bytes)} bytes, {kind}) but document cache unavailable in this process]",
        failed=f"[MCP embedded resource could not be cached: {mime or uri}]")
    if path is None:
        return err
    if not to_agent_visible_cache_path(path, host_spill=True):
        return f"[MCP resource received ({kind}, {len(raw_bytes)} bytes); file unavailable in this sandbox]"
    return f"[MCP resource saved to {path} ({kind}, {len(raw_bytes)} bytes) — read it with read_file or terminal tools]"
