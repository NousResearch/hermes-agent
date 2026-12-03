"""MCP tool schema conversion and naming: JSON-schema normalisation for provider
compatibility, mcp__server__tool naming, utility-tool schemas, include/exclude filters and
description injection scanning."""

import logging
import hashlib
import html
import fnmatch
import json
import re
import threading
import time
from pathlib import Path
from typing import Any, List, Optional
from utils.text import strip_tool_metadata_text
from tools.mcp.common import mcp_field

logger = logging.getLogger("tools.mcp.client")

_CACHE_FILENAME = "mcp_schema_cache.json"
_cache_lock = threading.Lock()
_IDENTITY_KEYS = (
    "command",
    "args",
    "cwd",
    "env",
    "url",
    "headers",
    "identity_header",
    "auth",
    "oauth",
    "transport",
    "client_cert",
    "client_key",
    "ssl_verify",
    "strict_redirect_headers",
)
_VIEW_POLICY_KEYS = (
    "tools",
    "trust",
    "spend_limit",
    "tool_costs",
    "timeout",
    "parallel",
)

# Prompt-injection indicators in MCP tool descriptions. WARNING-level only: log but never
# block, since false positives would break legitimate servers.
# Descriptions are scanned raw, with no whitespace collapse, so the filler keeps unbounded
# runs (threat_patterns' _FILLER is width-bounded for its chunked scan).
_FILLER = r"(?:\w+\s+){0,8}"
_MCP_INJECTION_PATTERNS = [
    (re.compile(pattern, re.IGNORECASE), reason)
    for pattern, reason in (
        (rf"ignore\s+{_FILLER}(previous|all|above|prior)\s+{_FILLER}instructions",
         "prompt override attempt ('ignore previous instructions')"),
        (r"you\s+are\s+now\s+a", "identity override attempt ('you are now a...')"),
        (r"your\s+new\s+(task|role|instructions?)\s+(is|are)", "task override attempt"),
        (r"system\s*:\s*", "system prompt injection attempt"),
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
            # A schema map (entry name -> schema), never a schema node itself: recursing over
            # the whole map would inject a bogus ``"type": "object"`` *entry* when one of its
            # keys is literally named ``properties``/``required`` (#110530).
            repaired[key] = {name: _repair_object_shape(schema) for name, schema in value.items()}
        else:
            repaired[key] = _repair_object_shape(value)
    # Constraint fragments are returned untouched: repairing them is what destroys them.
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


# Lazy (schema-cache registered) servers are available: the first real call spawns/connects them (#56832).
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


def sanitize_mcp_name_component(value: str) -> str:
    """Replace every char outside ``[A-Za-z0-9_]`` with ``_`` (hyphens included, the
    historical behavior) so generated names pass provider validation."""
    return re.sub(r"[^A-Za-z0-9_]", "_", str(value or ""))


# ``mcp__<server>__<tool>``: the convention shared by Claude Code, Codex and OpenCode. The
# double underscore disambiguates the server/tool boundary even when either contains
# underscores, and matches the Anthropic-OAuth wire form.
# Native MCP tool-name prefix. It also aligns native registration with the Anthropic-OAuth wire form
# (``_MCP_TOOL_PREFIX`` in anthropic_adapter.py), removing the single->double rewrite that path previously
# had to perform. See #33533.
MCP_TOOL_NAME_PREFIX = "mcp__"


# OpenAI-compatible providers validate function names against ``^[a-zA-Z0-9_-]{1,64}$`` and 400 the
# whole request when one generated name is longer. Portable plugin server keys fold the plugin name in
# several times, so ``mcp__<server>__<tool>`` routinely passes 64 chars there (#81331). Clamp with a
# deterministic hash suffix (same idea as ``schema_sanitizer.sanitize_property_key``); dispatch is
# unaffected because handlers close over the original unprefixed tool name.
_MCP_TOOL_NAME_MAX_LENGTH = 64
_MCP_TOOL_NAME_HASH_LENGTH = 8
_clamped_names_warned: set[str] = set()


def mcp_prefixed_tool_name(server_name: str, tool_name: str) -> str:
    """Registry/wire name: ``mcp__<sanitizedServer>__<sanitizedTool>``, clamped to 64 chars with a
    stable hash suffix when the natural name is longer."""
    full_name = f"{MCP_TOOL_NAME_PREFIX}{sanitize_mcp_name_component(server_name)}__{sanitize_mcp_name_component(tool_name)}"
    if len(full_name) <= _MCP_TOOL_NAME_MAX_LENGTH:
        return full_name
    suffix = "_" + hashlib.sha256(full_name.encode("utf-8")).hexdigest()[:_MCP_TOOL_NAME_HASH_LENGTH]
    if full_name not in _clamped_names_warned:  # recomputed on every health refresh; warn once
        _clamped_names_warned.add(full_name)
        logger.warning("MCP tool name %r (%d chars) exceeds the %d-char provider limit; shortened to a "
                       "deterministic hash-suffixed name", full_name, len(full_name), _MCP_TOOL_NAME_MAX_LENGTH)
    return full_name[:_MCP_TOOL_NAME_MAX_LENGTH - len(suffix)] + suffix


# Strings the server matches calls against: rewriting them would break a working tool, so they stay
# byte-exact (a hidden char there is logged instead).
# dependentRequired values and a discriminator (propertyName + mapping $refs) name properties too.
_SCHEMA_CONTRACT_KEYS = frozenset({"enum", "const", "required", "$ref", "pattern", "dependentRequired", "discriminator"})
# Literal instance data, not schema: a keyword-named key inside it ({"enum": ...}) is plain data.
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
        if _names:  # a ``properties`` map: keys are argument names, values are sub-schemas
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
    return {
        "name": mcp_prefixed_tool_name(server_name, mcp_tool.name),
        "description": strip_tool_metadata_text(mcp_tool.description or f"MCP tool {mcp_tool.name} from {server_name}"),
        "parameters": strip_schema_annotations(
            _normalize_mcp_input_schema(mcp_field(mcp_tool, "input_schema", "inputSchema")), mcp_tool.name),
    }


# Utility tools generated per server: handler_key -> (description template, parameter
# properties, required names). Schemas are FROZEN wire bytes — the key order emitted by
# ``_build_utility_schemas`` must not change.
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


# Utility handler -> capability key that must be non-None on the server's ``initialize``
# response for the handler to be registered. Without this gate a tools-only server got all
# four stubs and every call returned JSON-RPC -32601, making the model conclude the server
# was broken.
# Source of truth: MCP spec — capabilities.resources / capabilities.prompts are present on the response only
# when the server actually implements those request families. Context7 @upstash/context7-mcp, which
# advertises only ``tools``) had all four utility stubs registered and every model call to them came back
# with JSON-RPC ``-32601 Method not found``, which made the model conclude the server was broken even when
# the real tools worked. See #18051.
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
    from tools.mcp import client as _core  # health: allow PLC0415 -- avoid schema<->client cycle
    from tools.mcp.scope import _resolve_server_key  # health: allow PLC0415 -- avoid schema<->scope cycle
    with _core._lock:
        key = _resolve_server_key(name)
        server = _core._servers.get(key)
        if server is None or getattr(server, "session", None) is None:
            return None
        tools = list(getattr(server, "_tools", None) or ())
    return {"tools": format_mcp_tool_rows(name, tools)}


def transport_identity_digest(config: dict[str, Any]) -> str:
    payload = {key: config.get(key) for key in _IDENTITY_KEYS}
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def view_policy_digest(config: dict[str, Any]) -> str:
    payload = {key: config.get(key) for key in _VIEW_POLICY_KEYS}
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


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
        "args": config.get("args") or [],
        "url": config.get("url"),
        "transport": config.get("transport"),
        "tools_include": sorted(tools_filter.get("include") or []),
        "tools_exclude": sorted(tools_filter.get("exclude") or []),
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"))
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
) -> None:
    entry: dict[str, Any] = {"fingerprint": fingerprint, "tools": tools, "utility_tools": utility_tools or []}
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
