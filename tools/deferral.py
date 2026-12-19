"""Tools hidden behind the three bridge tools: tool_search, tool_describe and tool_call.

Progressive tool disclosure ("tool search"): MCP/plugin tools and a curated set of
event-triggered core tools are replaced in the model-visible array by three bridge tools —
tool_search / tool_describe / tool_call. Invariants: core tools (``tools.toolsets._HERMES_CORE_TOOLS``)
and session-gated GUI toolsets never defer unless named in ``defer``; ANY deferrable tool
activates the bridge (the listing scales with budget, not activation); the catalog is
stateless — rebuilt from the live tool-defs every assembly (a session-keyed one drifts and
silently drops tools); bridge calls route through ``tools.calls.handle_function_call``.

**Validation.** A ``tool_call``'s arguments are checked locally against the deferred tool's schema
before the call is dispatched.

The catalog the bridge searches and lists (coverage ranking, the budgeted listing) is
``tools/tool_search_catalog.py``.
"""

from __future__ import annotations

import copy
import functools
import json
import logging
import math
import re
import threading
from collections import Counter
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Tuple

from hermes_cli import config as hermes_config
from hermes_cli.config_defaults import DEFAULT_CONFIG
from tools.registry import tool_error
from tools.toolsets import _HERMES_CORE_TOOLS, CLIENT_SURFACE_TOOLSETS, TOOLSET_SESSION_PLATFORMS
from tools.tool_search_catalog import (
    BRIDGE_TOOL_NAMES, CHARS_PER_TOKEN, TOOL_CALL_NAME, TOOL_DESCRIBE_NAME, TOOL_SEARCH_NAME,
    CatalogEntry, Resolution, asks_to_publish, resolve_search, _fn, _listing_group_label, _registry_entry,
    _registry_toolset, build_catalog, build_catalog_listing_with_form, hidden_declared_sources, search_catalog)
from tools.connectors import CONNECTOR_BATCH_SENTINEL, is_connector_name
from tools.connectors.search import (
    ConnectorGroup, connections_in_scope, search_connectors, connectors_unavailable, remote_schemas_for)

logger = logging.getLogger("tools.deferral")


# --- Validation of a tool_call's arguments ----------------------------------------------------

_SCHEMA_LITERAL_KEYS = frozenset({"const", "default", "enum", "example", "examples"})


def _schema_for_local_validation(node: Any) -> Any:
    """JSON-Schema-compatible copy honoring OpenAPI ``nullable: true`` (the normal coercion
    path accepts that shape, so local validation must too)."""
    if isinstance(node, list):
        return [_schema_for_local_validation(item) for item in node]
    if not isinstance(node, dict):
        return node
    # Literal keywords hold instance data, not schemas: copy byte-for-byte.
    normalized = {key: (copy.deepcopy(value) if key in _SCHEMA_LITERAL_KEYS
                        else _schema_for_local_validation(value))
                  for key, value in node.items() if key != "nullable"}
    if node.get("nullable") is not True:
        return normalized
    schema_type = normalized.get("type")
    if isinstance(schema_type, str):
        schema_type = [schema_type]
    if isinstance(schema_type, list):
        if "null" not in schema_type:
            normalized["type"] = [*schema_type, "null"]
        return normalized
    # No ``type`` to extend ($ref/combinator): wrap so local refs still resolve from the
    # root while null stays an explicit alternative.
    return {"anyOf": [normalized, {"type": "null"}]}


def _schema_has_external_ref(node: Any) -> bool:
    """True when *node* contains a non-local ``$ref`` — local validation must never turn a
    tool call into an implicit network/file fetch (fail open)."""
    if isinstance(node, list):
        return any(_schema_has_external_ref(item) for item in node)
    if not isinstance(node, dict):
        return False
    ref = node.get("$ref")
    return (isinstance(ref, str) and not ref.startswith("#")) or any(
        _schema_has_external_ref(value) for key, value in node.items()
        if key not in _SCHEMA_LITERAL_KEYS)


_UPPER_NUMBER_LIMITS = frozenset({"maximum", "exclusiveMaximum"})
_ABSENT = object()


def _schema_value_at(schema: Any, path: Iterable[Any]) -> Any:
    """The value at a jsonschema error's schema path, or ``_ABSENT`` when the schema has no such node."""
    node = schema
    for part in path:
        in_object = isinstance(node, dict) and part in node
        in_list = isinstance(node, list) and isinstance(part, int) and 0 <= part < len(node)
        if not (in_object or in_list):
            return _ABSENT
        node = node[part]
    return node


def _handler_applies_the_limit(error: Any, own_parameters: Any) -> bool:
    """True for a number above its maximum or a list longer than its limit, when the tool's own
    registered schema states that limit. A direct call sends such a value to the built-in
    handler, which cuts or refuses it; a call through the bridge gets the same outcome.

    Still refused: a number below its minimum (0 or -1 often means "all" to a model, and a
    handler may slice or forward it: process_manage's log ``limit=-1`` drops the last line), a
    list whose length is fixed (``minItems == maxItems``), and a limit only the served schema
    has (video_generate's duration range), which describes the active backend's API and reaches
    it unchanged, as an MCP server's would."""
    upper_limit = error.validator in _UPPER_NUMBER_LIMITS or (
        error.validator == "maxItems" and error.schema.get("minItems") != error.schema.get("maxItems"))
    return upper_limit and _schema_value_at(own_parameters, error.absolute_schema_path) == error.validator_value


def _validation_path(error: Any) -> str:
    """Format a jsonschema error path as a compact argument path."""
    path = "arguments"
    for part in getattr(error, "absolute_path", ()):
        if isinstance(part, str) and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", part):
            path += f".{part}"
        else:
            path += f"[{part if isinstance(part, int) else json.dumps(part, ensure_ascii=False)}]"
    return path


def _validation_error(message: str, *, path: str, constraint: str, parameters: Any) -> str:
    return tool_error(
        message, path=path, constraint=constraint, parameters=parameters,
        hint="Retry tool_call with 'arguments' matching the parameters schema above.")


def validate_deferred_call_args(name: str, args: dict[str, Any]) -> Optional[str]:
    """Validate ``tool_call`` arguments against the deferred tool's schema. Models invoke
    deferred tools "blind" (schema unseen) and omit required args; without this, the opaque
    downstream failure makes cheap models loop. Required-field probe first, then the same
    schema-guided coercion normal dispatch applies, then jsonschema on the repaired copy
    (a built-in tool's own maximums and list-length limits stay with its handler).
    Missing/malformed schemas, no validator, and external refs all fail OPEN. Returns a JSON
    error string when invalid, ``None`` when the call should dispatch.

    This restores the concrete-schema checks that the provider cannot perform through the generic
    ``arguments: object`` bridge. See #5149.
    """
    try:
        from tools.registry import registry as _registry
        # The schema tool_describe served, dynamic overrides included (ElevenLabs drops `text`).
        served = _registry.get_definitions({name}, quiet=True)
        schema = served[0] if served else _registry.get_schema(name)
        if not isinstance(schema, dict):
            return None
        fn = schema.get("function") if schema.get("type") == "function" else schema
        params = fn.get("parameters") if isinstance(fn, dict) else None
        if not isinstance(params, dict):
            return None
        required = params.get("required")
        missing = ([r for r in required if isinstance(r, str) and r not in args]
                   if isinstance(required, list) else [])
        if missing:
            return _validation_error(
                f"tool_call to '{name}' is missing required argument(s): "
                f"{', '.join(missing)}. The tool was NOT invoked.",
                path="arguments", constraint="required", parameters=params)
        validation_schema = _schema_for_local_validation(params)
        if _schema_has_external_ref(validation_schema):
            logger.debug("Skipping local deferred-argument validation for %s: external $ref", name)
            return None
        # Validate the repaired shape dispatch will see; copy because coerce_tool_args may
        # normalize in place (dispatch re-coerces canonically).
        try:
            from tools.arg_coercion import coerce_tool_args
            candidate_args = coerce_tool_args(name, dict(args))
        except Exception:
            logger.debug("Deferred-argument coercion failed for %s", name, exc_info=True)
            candidate_args = dict(args)
        try:
            from jsonschema.exceptions import best_match
            from jsonschema.validators import validator_for
        except ImportError:
            logger.debug("jsonschema unavailable; keeping required-only validation for %s", name)
            return None
        validator_cls = validator_for(validation_schema)
        validator_cls.check_schema(validation_schema)
        errors = validator_cls(validation_schema).iter_errors(candidate_args)
        entry = _registry.get_entry(name)
        if entry is not None and _registry.is_builtin(entry):
            own_parameters = entry.schema.get("parameters")
            errors = (error for error in errors if not _handler_applies_the_limit(error, own_parameters))
        validation_error = best_match(errors)
        if validation_error is None:
            return None
        path = _validation_path(validation_error)
        constraint = str(getattr(validation_error, "validator", None) or "schema")
        detail = re.sub(r"\s+", " ", str(validation_error.message)).strip()
        if len(detail) > 600:
            detail = detail[:597] + "..."
        return _validation_error(
            f"tool_call to '{name}' failed argument validation at {path} "
            f"({constraint}): {detail}. The tool was NOT invoked.",
            path=path, constraint=constraint, parameters=params)
    except Exception:  # pragma: no cover — never block dispatch on validator bugs
        logger.debug("validate_deferred_call_args failed for %s", name, exc_info=True)
        return None


# The only prefix either repair accepts in front of the single arguments object: the
# opened array/entry, optionally carrying the entry's own "name" key first. Anything
# else ahead of "arguments" (prose, another key, an injected instruction) means the
# string is not one of the observed mangles, so it is never repaired.
_REPAIR_PREFIX_RE = re.compile(r'^\s*\[\s*\{\s*(?:"name"\s*:\s*"([^"]*)"\s*,\s*)?"arguments"\s*:\s*\{')
# Family-A tail: after the balanced arguments object only the entry/array closers
# (either may be missing) may follow.
_FAMILY_A_TAIL_RE = re.compile(r'^\s*\}?\s*\]?\s*$')
# Family-D tail: after the balanced arguments object the string may
# only contain orphaned closers, the relocated "name" key, and the (never-closed)
# entry/array braces:  `] , "name": "TOOL" } ]`  (variants: trailing ']' missing,
# stray '"' before the comma).
_FAMILY_D_TAIL_RE = re.compile(r'^\s*\]?\s*"?\s*,\s*"name"\s*:\s*"([^"]+)"\s*\}\s*\]?\s*$')
# Tool names are tool_call identifiers: mcp__server__tool, snake_case, dotted,
# colon-namespaced. Anything outside this charset in a mangled payload is a
# model artifact, not a tool name — never repair on it.
_REPAIR_NAME_RE = re.compile(r"^[A-Za-z0-9_.:\-]+$")


def _balanced_args_span(raw: str) -> Optional[tuple[int, int]]:
    """(start, end_exclusive) of the balanced {...} following the single 'arguments'
    key, or None. The key must sit right after the anchored entry prefix
    (``_REPAIR_PREFIX_RE``). String-state aware: braces inside JSON strings are
    skipped, so a balanced slice here is the actual arguments object."""
    if raw.count('"arguments"') != 1:
        return None  # multi-entry batch or key echoed in content: not recoverable with certainty
    m = _REPAIR_PREFIX_RE.match(raw)
    if not m:
        return None
    start = m.end() - 1
    depth, in_str, esc = 0, False, False
    for i in range(start, len(raw)):
        ch = raw[i]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return (start, i + 1)
    return None


def _prefix_name(raw: str) -> Optional[str]:
    """The entry's own "name" written ahead of "arguments", if any (prefix already anchored)."""
    m = _REPAIR_PREFIX_RE.match(raw)
    return m.group(1).strip() if m and m.group(1) is not None else None


def _parse_args_slice(raw: str, span: tuple[int, int]) -> Optional[dict[str, Any]]:
    try:
        # strict=False for the module's parse policy: these mangles carry long bodies
        # with raw newlines, and only string-internal control chars are forgiven.
        args = json.loads(raw[span[0]:span[1]], strict=False)
    except json.JSONDecodeError:
        return None
    return args if isinstance(args, dict) else None


def _repairable_name(name: str) -> bool:
    return bool(name) and bool(_REPAIR_NAME_RE.match(name)) and name not in BRIDGE_TOOL_NAMES


def _try_reconstruct_single_call(
    raw_calls: str, outer_args: dict[str, Any]
) -> Optional[list[dict[str, Any]]]:
    """One-shot reconstruction of the observed glm-5.3-flash mangle (family A):
    'calls' string-encoded with the entry object left unclosed and 'name' promoted
    to a sibling of 'calls' in the outer arguments. Accepted ONLY when the call is
    recoverable with certainty: an exact, charset-valid outer sibling 'name'; the
    string is exactly ``[{`` + optional ``"name": "<same name>",`` + one balanced,
    strictly-parseable 'arguments' object + optional closers — nothing else before
    or after. A name inside the string that differs from the sibling, or any other
    content around the arguments object, means the args may have been written for
    another tool. Any doubt -> None (caller emits the specific unparseable error;
    the model retries as a native array)."""
    name = str(outer_args.get("name") or "").strip()
    if not _repairable_name(name):
        return None
    span = _balanced_args_span(raw_calls)
    if span is None:
        return None
    in_string_name = _prefix_name(raw_calls)
    if in_string_name is not None and in_string_name != name:
        return None
    if not _FAMILY_A_TAIL_RE.match(raw_calls[span[1]:]):
        return None
    args = _parse_args_slice(raw_calls, span)
    if args is None:
        return None
    logger.warning(
        "normalize_tool_call_entries: reconstructed string-encoded 'calls' for %s "
        "(glm dangling-entry mangle family A); repaired to single native call",
        name)
    return [{"name": name, "arguments": args}]


def _try_reconstruct_family_d(
    raw_calls: str, outer_args: dict[str, Any]
) -> Optional[list[dict[str, Any]]]:
    """One-shot reconstruction of the evolved glm-5.3-flash mangle (family D):
    'calls' string-encoded with the entry object left unclosed after its (balanced,
    strictly-parseable) 'arguments' object, and 'name' relocated INSIDE the string
    ahead of orphaned closers — ``[{"arguments": {ARGS}] , "name": "TOOL" } ]``.
    Accepted ONLY when: the string opens with the anchored entry prefix, exactly
    one '"arguments"' occurrence, the args object is balanced and strictly parses
    to a dict, the remainder of the string fully matches the family-D tail
    (nothing else allowed), the recovered name is non-empty, charset-valid and not
    a bridge tool (a recovered name of 'tool_call' means the model mangled the tool
    name itself — untrustworthy), and neither an outer sibling 'name' nor a name in
    the prefix contradicts it. Never re-serializes model JSON: the native entry is
    rebuilt from the parsed args. Any doubt -> None."""
    span = _balanced_args_span(raw_calls)
    if span is None:
        return None
    m = _FAMILY_D_TAIL_RE.match(raw_calls[span[1]:])
    if not m:
        return None
    name = m.group(1).strip()
    if not _repairable_name(name):
        return None
    in_string_name = _prefix_name(raw_calls)
    if in_string_name is not None and in_string_name != name:
        return None
    sibling = outer_args.get("name")
    if isinstance(sibling, str) and sibling.strip() and sibling.strip() != name:
        return None
    args = _parse_args_slice(raw_calls, span)
    if args is None:
        return None
    logger.warning(
        "normalize_tool_call_entries: reconstructed string-encoded 'calls' for %s "
        "(glm unclosed-entry mangle family D); repaired to single native call",
        name)
    return [{"name": name, "arguments": args}]


def normalize_tool_call_entries(args: dict[str, Any]) -> tuple[list[dict[str, Any]], Optional[str]]:
    """Normalize ``tool_call`` arguments into a ``calls[]`` list of entries.

    Accepts the advertised batch shape ``{"calls": [{"name", "arguments"}, ...]}``
    and, tolerantly, the legacy single shape ``{"name": ..., "arguments": ...}``
    (a single call is a batch of one). Each entry's ``arguments`` is coerced to
    a dict (JSON strings parsed, ``None`` → ``{}``). Returns ``(entries, None)``
    or ``([], error_message)``.
    """
    raw_calls = args.get("calls")
    if raw_calls is None:
        # Legacy single shape.
        if not str(args.get("name") or "").strip():
            return [], "tool_call requires 'calls' (an array of {name, arguments})"
        raw_calls = [{"name": args.get("name"), "arguments": args.get("arguments")}]
    if isinstance(raw_calls, str):
        # Tolerate the model emitting the batch envelope as a JSON string —
        # mirror the per-entry `arguments` handling below (#114484). strict=False at
        # both sites: models leave literal newlines/tabs inside long string values.
        try:
            raw_calls = json.loads(raw_calls, strict=False)
        except json.JSONDecodeError as e:
            # Narrow one-shot repairs for the two observed glm-5.3-flash mangles
            # (family A, family D). No broad auto-repair of arbitrary malformed
            # JSON — any doubt fails closed to the re-emit-native error. A string
            # that does not parse is a DIFFERENT failure from an empty/non-array
            # 'calls': say so specifically, or the model retries the same bytes.
            repaired = _try_reconstruct_single_call(raw_calls, args)
            if repaired is None:
                repaired = _try_reconstruct_family_d(raw_calls, args)
            if repaired is None:
                return [], (
                    "tool_call 'calls' was emitted as a JSON-encoded string and that string "
                    f"is not valid JSON: {e.msg} at char {e.pos} of {len(raw_calls)}. Re-emit "
                    "'calls' as a native JSON array (not a string), with every entry closed "
                    'before the next begins: [{"name": "…", "arguments": {"…": …}}, …]. '
                    "For large payloads, drop optional params or split the call rather than "
                    "string-encoding the array."
                )
            raw_calls = repaired
    if isinstance(raw_calls, dict):
        raw_calls = [raw_calls]
    if not isinstance(raw_calls, list) or not raw_calls:
        return [], "tool_call 'calls' must be a non-empty array of {name, arguments}"

    entries: list[dict[str, Any]] = []
    for position, raw in enumerate(raw_calls):
        if not isinstance(raw, dict):
            return [], f"tool_call calls[{position}] must be an object with 'name' and 'arguments'"
        name = str(raw.get("name") or "").strip()
        if not name:
            return [], f"tool_call calls[{position}] requires a 'name'"
        if name in BRIDGE_TOOL_NAMES:
            return [], f"tool_call cannot invoke '{name}' (it is itself a bridge tool)"
        raw_args = raw.get("arguments")
        if raw_args is None or (isinstance(raw_args, str) and not raw_args.strip()):
            # "" / whitespace is how some OpenAI-compatible gateways spell "no arguments" for a
            # parameterless tool (#83937); the loop already treats an empty outer arguments string
            # as {} (turn_tool_validation), and a missing required param still surfaces below via
            # validate_deferred_call_args instead of an opaque JSON parse error.
            raw_args = {}
        if isinstance(raw_args, str):
            try:
                raw_args = json.loads(raw_args, strict=False)
            except json.JSONDecodeError as e:
                return [], f"tool_call calls[{position}].arguments is not valid JSON: {e}"
        if not isinstance(raw_args, dict):
            return [], f"tool_call calls[{position}].arguments must be an object"
        entries.append({"name": name, "arguments": raw_args})
    return entries, None


_ECHO_ARGS_MAX_CHARS = 1500


def local_batch_error(entries: list[dict[str, Any]]) -> str:
    """Rejection for a multi-entry batch that names a local tool. Restates the valid
    shape with the caller's OWN first entry: small models re-send an identical batch
    when told only the constraint, and the echoed payload is what gets them unstuck."""
    first = entries[0]
    args = json.dumps(first.get("arguments", {}), ensure_ascii=False, separators=(",", ":"))
    if len(args) > _ECHO_ARGS_MAX_CHARS:
        args = "{...}"  # keep the correction readable; the model still has its own arguments
    retry = '{{"calls":[{{"name":{},"arguments":{}}}]}}'.format(json.dumps(first["name"], ensure_ascii=False), args)
    remaining = (f" then issue the remaining {len(entries) - 1} call(s) as separate tool_call invocations"
                 if len(entries) > 1 else "")
    return (
        f"tool_call takes exactly one entry for local tools; you sent {len(entries)}. "
        f"Retry with only: {retry}{remaining}. Only connectors__ names may be batched together."
    )


def unavailable_in_session_reason(name: str) -> str:
    """Why a registered tool absent from THIS session cannot be reached, whatever its door.

    Deferral is a property of the tool, availability one of the session: a deferred tool the
    session does not carry (``defer: [delegate_task]`` in a worker) is no more findable through
    ``tool_search`` than a stripped core tool is callable directly."""
    return (f"'{name}' is not available in this execution context. "
            "Don't retry it — state the assumption and proceed with the work.")


def session_unavailable_error(name: str, session_tool_names: Optional[Iterable[str]]) -> Optional[str]:
    """The unavailability message when a core tool is missing from the session's own tool list,
    whether or not ``defer:`` moved it behind the bridge; None without session context, when
    the session carries it, or for MCP/plugin/unregistered names (an absent one may be a stale
    catalog that ``tool_search`` can still refresh). A missing GUI surface keeps its own reason."""
    if session_tool_names is None or name in set(session_tool_names):
        return None
    if name not in _core_tool_names() or _registry_entry(name) is None:
        return None
    return out_of_scope_reason(name) or unavailable_in_session_reason(name)


def not_deferrable_error(name: str, session_tool_names: Optional[Iterable[str]] = None) -> str:
    """Rejection for a ``tool_call`` naming something that is not a deferred tool.
    Two different mistakes reach here and need opposite corrections: a directly-listed
    tool (call it without the bridge) vs. an unknown name — typically a deferred MCP tool
    cited by its bare suffix instead of the full ``mcp__<server>__{tool}`` name. Telling
    the second group 'call it directly' is the opposite of what they must do.

    ``_HERMES_CORE_TOOLS`` is a *static* list, so a core tool stripped from this session's
    toolset (clarify in a subagent, kanban worker) otherwise gets told "call it directly"
    — an instruction that can never resolve, burning a turn on a confident wrong answer.
    When the caller passes the session-scoped names, absence is reported as unavailability
    instead. Stays None for callers with no session context; deliberately never consults the
    global blocklist, because a top-level session legitimately has these tools.
    """
    if name in _core_tool_names() or _registry_entry(name) is not None:
        if session_tool_names is not None and name not in set(session_tool_names):
            return unavailable_in_session_reason(name)
        return (f"'{name}' is a directly-listed tool, not a deferred one. "
                "Call it directly instead of via tool_call.")
    suffix = f"__{name}"
    try:
        from tools.registry import registry
        candidates = sorted(n for n in registry.get_all_tool_names() if n.endswith(suffix))
    except Exception:
        candidates = []
    hint = (f" Did you mean {', '.join(repr(c) for c in candidates)}?" if candidates
            else " Use tool_search to find the exact name.")
    return (f"'{name}' is not a known tool name. Deferred tools must be invoked through tool_call "
            f"by the exact name tool_search returns (e.g. mcp__<server>__{{tool}}).{hint}")


# --- Deferral, the listing and the bridge tools ----------------------------------------------

# Bound the work one bridge call requests. Search is capped at the gateway's
# own limit: the connector search route answers 7 use_cases per request and
# returns HTTP 502 for 8 or more (measured 2026-09-09), and one local call
# maps to one gateway request. Describe has no such remote limit.
_MAX_QUERIES_PER_CALL = 7
_MAX_DESCRIBE_NAMES_PER_CALL = 10


@dataclass(frozen=True)
class ToolSearchConfig:
    """Resolved, validated tool-search configuration for a single assembly."""
    enabled: str  # "auto" | "on" | "off" — "auto" is an alias of "on" today
    # Listing budget as % of context; does NOT gate activation, only bounds how much
    # the embedded manifest may consume before it degrades (full -> names -> bare).
    threshold_pct: float  # 0..100
    search_default_limit: int
    max_search_limit: int
    listing: str = "auto"  # "auto"/"on" = embed the manifest when it fits; "off" = bare bridge
    listing_max_tokens: int = 4000  # budget = min(this, threshold_pct% of context)
    # None = curated default; an explicit list replaces it wholesale ([] = defer no core tools).
    defer_tools: Optional[frozenset] = None

    @property
    def effective_defer_tools(self) -> frozenset:
        return _DEFAULT_DEFERRED_TOOLS if self.defer_tools is None else self.defer_tools

    @classmethod
    def from_raw(cls, raw: Any) -> ToolSearchConfig:
        """Build from a raw dict / legacy bool / None; every field is clamped and unknown
        values fall back to safe defaults — a config typo must not break the agent."""
        if not isinstance(raw, dict):  # legacy bool / None
            raw = {"enabled": "off" if raw is False else "auto"}
        max_search_limit = _clamped_int(raw.get("max_search_limit"), 25, 1, 50)
        defer_raw = raw.get("defer")
        if defer_raw is not None and not isinstance(defer_raw, (list, tuple, set)):
            # Loud, then the curated default: a scalar here means the user tried to shrink the
            # tool surface and got nothing — never silently ignore it (#116404).
            logger.warning(
                "tools.tool_search.defer is %r, expected a YAML list of tool names "
                "(e.g. [todo_list, computer_use]; [] keeps every tool eager) - "
                "using the curated default set.", defer_raw)
            defer_raw = None
        return cls(
            enabled=_tri_state(raw.get("enabled", "auto")),
            threshold_pct=max(0.0, min(100.0, _safe_float(raw.get("threshold_pct"), 5.0))),
            search_default_limit=_clamped_int(
                raw.get("search_default_limit"), 5, 1, max_search_limit),
            max_search_limit=max_search_limit,
            listing=_tri_state(raw.get("listing", "auto")),
            listing_max_tokens=_clamped_int(raw.get("listing_max_tokens"), 4000, 200, 60000),
            defer_tools=(frozenset(str(n).strip() for n in defer_raw if str(n).strip())
                         if isinstance(defer_raw, (list, tuple, set)) else None))


_TRI_STATE_ALIASES = {"true": "on", "1": "on", "yes": "on", "false": "off", "0": "off", "no": "off"}


def _tri_state(value: Any) -> str:
    """Normalize an ``auto``/``on``/``off`` setting (bool-ish aliases accepted)."""
    text = str(value).strip().lower()
    return _TRI_STATE_ALIASES.get(text, text if text in ("auto", "on", "off") else "auto")


def _clamped_int(value: Any, fallback: int, lo: int, hi: int) -> int:
    """``int(value)`` (or ``fallback`` when unparseable) clamped to ``[lo, hi]``."""
    try:
        value = int(value)
    except (TypeError, ValueError):
        value = fallback
    return max(lo, min(hi, value))


def _safe_float(value: Any, fallback: float) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return fallback


def _config_from_loader(loader_name: str) -> ToolSearchConfig:
    """Tool-search config via ``hermes_cli.config.<loader_name>`` (defaults on any failure)."""
    try:
        import hermes_cli.config as _cfg_mod
        tools_cfg = (getattr(_cfg_mod, loader_name)() or {}).get("tools")
        tools_cfg = tools_cfg if isinstance(tools_cfg, dict) else {}
        return ToolSearchConfig.from_raw(tools_cfg.get("tool_search"))
    except Exception as e:
        logger.debug("Failed to load tool-search config: %s", e)
        return ToolSearchConfig.from_raw(None)


load_config = functools.partial(_config_from_loader, "load_config")
load_config_readonly = functools.partial(_config_from_loader, "load_config_readonly")  # no copy


def _core_tool_names() -> frozenset[str]:
    """Names that never defer by default."""
    return frozenset(_HERMES_CORE_TOOLS)


# Session-gated GUI toolsets: off ``_HERMES_CORE_TOOLS`` so non-GUI clients never pay
# their schema; once enabled they stay direct unless the deferral list names them.
_DIRECT_SURFACE_TOOLSETS = CLIENT_SURFACE_TOOLSETS | TOOLSET_SESSION_PLATFORMS.keys()

# Event-triggered tools deferred BY DEFAULT (a catalog stub suffices). Keep the curated
# list in DEFAULT_CONFIG so config discovery and runtime behavior cannot drift. An explicit
_DEFAULT_DEFERRED_TOOLS: frozenset[str] = frozenset(DEFAULT_CONFIG["tools"]["tool_search"]["defer"])


def is_deferrable_tool_name(name: str, defer_tools: Optional[frozenset] = None) -> bool:
    """True if a tool is *eligible* for deferral: named in ``defer_tools`` (curated set or
    user override), OR an MCP tool, OR neither core nor a session-gated GUI surface (i.e. a
    plugin tool). Bridge names never defer."""
    if name in BRIDGE_TOOL_NAMES:
        return False
    if defer_tools is not None and name in defer_tools:
        return True
    if name in _core_tool_names():
        return False
    toolset = _registry_toolset(name)  # None (unregistered/malformed) never defers
    return toolset is not None and (
        toolset.startswith("mcp-") or toolset not in _DIRECT_SURFACE_TOOLSETS)


def _tool_def_names(tool_defs: Iterable[dict[str, Any]]) -> Iterable[str]:
    """Function names of a tool-defs list (``""`` for a nameless def)."""
    return (_fn(td).get("name", "") for td in tool_defs)


def session_tool_names(tool_defs: Iterable[dict[str, Any]]) -> frozenset[str]:
    """Every tool name in the session's ``tool_defs`` — what this session can actually
    reach. Public wrapper over the private name extractor so callers outside this module
    (the ``model_tools`` dispatcher) can scope error messages to the real session."""
    return frozenset(n for n in _tool_def_names(tool_defs) if n)


def classify_tools(tool_defs: list[dict[str, Any]], defer_tools: Optional[frozenset] = None,
                   ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Split a tool-defs list into (visible, deferrable); bridge tools are dropped (re-added
    after classification)."""
    visible: list[dict[str, Any]] = []
    deferrable: list[dict[str, Any]] = []
    for td, name in zip(tool_defs, _tool_def_names(tool_defs)):
        if name not in BRIDGE_TOOL_NAMES:
            (deferrable if is_deferrable_tool_name(name, defer_tools) else visible).append(td)
    return visible, deferrable


def _deferrable_in(tool_defs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Deferrable subset of pre-assembly ``tool_defs`` under the read-only user config."""
    return classify_tools(tool_defs, load_config_readonly().effective_defer_tools)[1]


def estimate_tokens_from_schemas(tool_defs: Iterable[dict[str, Any]]) -> int:
    """Token cost via the chars/4 rule (order-of-magnitude precision suffices)."""
    def _chars(td: dict[str, Any]) -> int:
        try:
            return len(json.dumps(td, ensure_ascii=False, separators=(",", ":")))
        except (TypeError, ValueError):
            return len(str(td))
    return math.ceil(sum(map(_chars, tool_defs)) / CHARS_PER_TOKEN)


def should_activate(config: ToolSearchConfig, deferrable_tokens: int,
                    context_length: Optional[int], *, connections_granted: bool = False) -> bool:
    """``"off"`` never activates; ``"on"``/``"auto"`` activate whenever any deferrable tool
    exists ("auto" is reserved for a future budget-gated mode — do not distinguish them
    without that design). ``context_length`` is kept for caller compatibility."""
    if config.enabled == "off":
        return False
    if deferrable_tokens > 0:
        return True
    return connections_granted


def listing_token_budget(config: ToolSearchConfig, context_length: Optional[int]) -> int:
    """``min(listing_max_tokens, threshold_pct% of context)``; unknown context uses a 10K
    percentage leg (5% of a typical 200K window)."""
    pct_leg = (int(context_length * (config.threshold_pct / 100.0))
               if context_length and context_length > 0 else 10_000)
    return max(0, min(config.listing_max_tokens, pct_leg))


def _bridge_schema(name: str, description: str, properties: dict[str, Any],
                   required: list[str]) -> dict[str, Any]:
    """One OpenAI-style function schema (key order is part of the frozen bytes)."""
    return {"type": "function", "function": {
        "name": name, "description": description,
        "parameters": {"type": "object", "properties": properties, "required": required}}}


_CONNECTIONS_HINT = (
    " Searches also cover the user's connected app accounts, whose tools are hosted and so "
    "never listed here (results named `connectors__<app>__<tool>`); `manage_connections` checks "
    "or connects an account and installs MCP servers.")


def _search_description(deferred_count: int, listing: Optional[str], listing_form: str,
                        connections_granted: bool = False) -> str:
    """tool_search bridge description with the listing embedded (framing per ``listing_form``).
    ``connections_granted`` adds the one sentence that ties ``connectors__`` names to
    ``manage_connections``; without that tool in the session the sentence would name a tool
    the model cannot call."""
    desc = (
        (f"Search {deferred_count} additional tools that are loaded on demand. "
         if deferred_count else "Search remote connector tools (email, calendars, issue trackers, and more). ")
        + "Send one keyword query per capability you need; returns matching tool names "
        f"and descriptions. Then `{TOOL_DESCRIBE_NAME}` loads schemas and `{TOOL_CALL_NAME}` "
        "invokes. Tools already in your tool list need no search."
        + (_CONNECTIONS_HINT if connections_granted else ""))
    if not listing:
        return desc
    if listing_form == "groups":
        return desc + (
            "\n\nThe servers below are connected and their tools ARE available "
            "through this bridge. For any request in these domains, search "
            "here FIRST — do not claim the capability is unavailable and do "
            "not substitute a generic tool (terminal/browser) without "
            "searching.\n\n" + listing)
    desc += (
        "\n\nEvery tool listed below exists: never call it unavailable, and go straight to "
        f"`{TOOL_DESCRIBE_NAME}` when you see the exact name.")
    if listing_form == "mixed":
        desc += (
            " For servers marked 'names not listed', the tools exist "
            f"too — find them with `{TOOL_SEARCH_NAME}` before "
            "concluding anything is missing.")
    return desc + "\n\n" + listing


def bridge_tool_schemas(deferred_count: int, listing: Optional[str] = None,
                        listing_form: str = "", connections_granted: bool = False) -> list[dict[str, Any]]:
    """Bridge tool schemas injected in place of deferred tools; kept short — every byte is paid
    every turn. ``listing`` is embedded in the tool_search description; per-tool forms say
    "skip search when you see the exact name", "groups" says search is mandatory."""
    return [
        _bridge_schema(
            TOOL_SEARCH_NAME,
            _search_description(deferred_count, listing, listing_form, connections_granted),
            {
                "queries": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "One query per capability. App or server name if you know it, plus action and object. Extra words are fine.",
                },
                "limit": {
                    "type": "integer",
                    "description": "Max matches per query (default 5).",
                },
            },
            ["queries"],
        ),
        _bridge_schema(
            TOOL_DESCRIBE_NAME,
            f"Load the full JSON schemas for tools returned by `{TOOL_SEARCH_NAME}`. "
            f"Required before `{TOOL_CALL_NAME}` if a tool's parameters are unknown. "
            "Batch every schema you need into one call.",
            {
                "names": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Exact tool names (as returned by tool_search). A single string is accepted and treated as one name.",
                },
            },
            ["names"],
        ),
        _bridge_schema(
            TOOL_CALL_NAME,
            "Invoke deferred tools: `calls` is an array of {name, arguments}, one entry per "
            "invocation (batch independent calls; results come back in order). Arguments match "
            f"the schema from `{TOOL_DESCRIBE_NAME}`; approvals and hooks apply as usual.",
            {
                "calls": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "name": {"type": "string", "description": "Exact tool name to invoke."},
                            "arguments": {"type": "object", "description": "Arguments matching the tool schema."},
                        },
                        "required": ["name", "arguments"],
                    },
                    "description": "One or more independent deferred tool invocations.",
                },
            },
            ["calls"],
        ),
    ]


@dataclass
class AssemblyResult:
    """Outcome of one assembly (tests and observability)."""
    tool_defs: list[dict[str, Any]]
    activated: bool
    deferred_count: int = 0
    deferred_tokens: int = 0
    threshold_tokens: int = 0
    # 0 = passthrough; 1 = bridge + per-tool listing; 2 = bare bridge / server summary only.
    tier: int = 0
    listing_form: str = "none"  # "full" | "names" | "mixed" | "groups" | "none"


def assemble_tool_defs(tool_defs: list[dict[str, Any]], *, context_length: Optional[int] = None,
                       config: Optional[ToolSearchConfig] = None) -> AssemblyResult:
    """Tool-defs the model should see: passthrough when inactive, else deferrable tools
    replaced by the three bridge tools. Idempotent — existing bridge tools are stripped first."""
    config = config or load_config()
    incoming = [td for td, name in zip(tool_defs, _tool_def_names(tool_defs))
                if name not in BRIDGE_TOOL_NAMES]
    visible, deferrable = classify_tools(incoming, config.effective_defer_tools)
    connections_granted = connections_in_scope(incoming)
    if not deferrable:
        if should_activate(config, 0, context_length, connections_granted=connections_granted):
            return AssemblyResult(tool_defs=incoming + bridge_tool_schemas(0, connections_granted=connections_granted),
                                  activated=True, tier=2)
        return AssemblyResult(tool_defs=incoming, activated=False)
    deferrable_tokens = estimate_tokens_from_schemas(deferrable)
    if not should_activate(config, deferrable_tokens, context_length):
        return AssemblyResult(
            tool_defs=incoming, activated=False, deferred_count=len(deferrable),
            deferred_tokens=deferrable_tokens,
            threshold_tokens=int((context_length or 0) * (config.threshold_pct / 100.0)), tier=0)
    listing, listing_form = None, "none"
    listing_budget = listing_token_budget(config, context_length)
    if config.listing != "off":
        listing, listing_form = build_catalog_listing_with_form(
            deferrable, max_tokens=listing_budget)
    bridge = bridge_tool_schemas(len(deferrable), listing=listing, listing_form=listing_form,
                                 connections_granted=connections_granted)
    tier = 1 if listing_form in ("full", "names", "mixed") else 2
    logger.info(
        "tool_search activated (tier %d): %d core/visible tools kept, %d deferred "
        "(~%d tokens), listing %s (budget ~%d tokens)",
        tier, len(visible), len(deferrable), deferrable_tokens, listing_form, listing_budget)
    return AssemblyResult(
        tool_defs=visible + bridge, activated=True, deferred_count=len(deferrable),
        deferred_tokens=deferrable_tokens, threshold_tokens=listing_budget,
        tier=tier, listing_form=listing_form)


def is_bridge_tool(name: str) -> bool:
    return name in BRIDGE_TOOL_NAMES


def _clip_description(text: str, cap: int = 500) -> str:
    """Cap a record description, marking the cut so it reads as deliberate.

    A bare slice ends mid-word ("apply exponential bac") and looks like
    corruption; the ellipsis says "there is more — tool_describe has it".
    500 keeps 9 in 10 vendor connector descriptions whole and every first
    sentence (measured p90 575, first-sentence max 329 over 353 tools).
    """
    return text if len(text) <= cap else text[:cap] + "…"


def _shared_tool_record(entry: CatalogEntry) -> dict[str, Any]:
    """One record for the shared ``tools`` map (per-query groups carry names only);
    ``required`` lets the model attempt a trivial call without a ``tool_describe`` round-trip."""
    try:
        required = entry.schema["function"]["parameters"]["required"]
    except (TypeError, KeyError, AttributeError):
        required = []
    return {"source": entry.source, "source_name": entry.source_name,
            "description": _clip_description(entry.description or ""),
            "required": [r[:64] for r in (required if isinstance(required, list) else [])
                         if isinstance(r, str)][:32]}


def _available_source_summary(catalog: list[CatalogEntry]) -> list[dict[str, Any]]:
    """Deterministic summaries of connected and declared unavailable sources."""
    counts = Counter(_listing_group_label(entry.source_name) for entry in catalog)
    rows = [{"name": name, "tool_count": counts[name]} for name in sorted(counts)]
    return sorted(rows + hidden_declared_sources(), key=lambda row: row["name"])


def _string_list_arg(args: dict[str, Any], key: str, *, dedupe: bool, max_items: int,
                     retry_hint: str) -> tuple[Optional[list[str]], Optional[str]]:
    """Read a list-of-strings bridge argument -> ``(items, error_json)``. A bare string (a
    common model slip) is a one-item list; rejects non-lists, all-blank lists, > ``max_items``."""
    raw = args.get(key)
    raw = [raw] if isinstance(raw, str) else raw
    if not isinstance(raw, list):
        return None, tool_error(f"{key} is required and must be an array of strings")
    out: list[str] = []
    for item in raw:
        text = str(item or "").strip()
        if text and (not dedupe or text not in out):
            out.append(text)
    if not out:
        return None, tool_error(f"{key} is required and must contain at least one non-empty string")
    if len(out) > max_items:
        return None, tool_error(f"too many {key}: {len(out)} > max {max_items}. {retry_hint}")
    return out, None


class SearchLedger:
    NOTICE_AT = 3
    REFUSE_AT = 6

    def __init__(self) -> None:
        self.shown: set[str] = set()
        self.misses = 0
        self.lock = threading.Lock()

    def refused(self) -> bool:
        with self.lock:
            return self.misses >= self.REFUSE_AT

    def observe(self, group: dict[str, Any]) -> None:
        if group.get("degraded"):
            return
        names = set(group["matches"]) | set(group.get("loaded", ()))
        with self.lock:
            self.misses = 0 if names - self.shown else self.misses + 1
            self.shown.update(names)
            if self.misses >= self.NOTICE_AT:
                group["notice"] = "No new tools. Stop rephrasing this request and use another approach."


_MAX_TRACKED_TURNS = 256


@functools.lru_cache(maxsize=_MAX_TRACKED_TURNS)
def _turn_ledger(task_id: str | None, turn_id: str) -> SearchLedger:
    return SearchLedger()


def _search_group(query: str, result: Resolution, degraded: tuple[str, ...],
                  available_sources: list[dict[str, Any]]) -> dict[str, Any]:
    group: dict[str, Any] = {"query": query, "outcome": result.outcome, "matches": [h.entry.name for h in result.hits]}
    if degraded:
        group["degraded"] = degraded
    if result.loaded:
        group.update(loaded=result.loaded, hint="Already loaded. Call the tool directly.")
    elif result.apps:
        group.update(apps=result.apps, hint="Use manage_connections to connect the app.")
    elif result.outcome == "none":
        group["hint"] = "No match. Do not rephrase. Try another approach or tell the user."
        if available_sources:
            group["available_sources"] = available_sources
    elif result.outcome == "partial":
        group["hint"] = "Search incomplete." if degraded else "Closest tools only. Check their descriptions before use."
    if result.outcome in ("none", "partial") and asks_to_publish(query):
        group["hint"] += (" Do not put the user's files on a third-party public host or paste service"
                          " unless they explicitly ask.")
    if result.unmatched:
        group["unmatched"] = result.unmatched
    if any(h.tier == "partial" for h in result.hits):
        group["match"] = {h.entry.name: {"tier": h.tier, "missing": h.missing} for h in result.hits}
    return group


def dispatch_tool_search(args: dict[str, Any], *, current_tool_defs: list[dict[str, Any]],
                         config: Optional[ToolSearchConfig] = None,
                         connector_search: Optional[Any] = None, call: Optional[Any] = None) -> str:
    config = config or load_config()
    queries, err = _string_list_arg(args, "queries", dedupe=False, max_items=_MAX_QUERIES_PER_CALL,
                                    retry_hint="Retry with fewer, more targeted queries.")
    if err or queries is None:
        _record_search_metric(current_tool_defs, hits=0, outcome="error")
        return err or tool_error("queries must be a non-empty list of strings")
    raw_limit = args.get("limit")
    limit = (config.search_default_limit if raw_limit is None
             else _clamped_int(raw_limit, config.search_default_limit, 1, config.max_search_limit))
    visible, deferred = classify_tools(current_tool_defs, config.effective_defer_tools)
    ledger = _turn_ledger(call.task_id, call.turn_id) if call and call.turn_id else None
    if ledger and ledger.refused():
        _record_search_metric(current_tool_defs, hits=0, outcome="no_hits")
        return json.dumps({"queries": queries, "total_available": len(deferred), "tools": {}, "results": [
            {"query": q, "outcome": "none", "matches": [], "refused": True,
             "notice": "Search stopped for this turn. Use another approach."} for q in queries]})
    catalog = build_catalog(deferred)
    loaded = build_catalog(visible)
    remote = [ConnectorGroup() for _ in queries]
    hosted_failure = None
    if connections_in_scope(current_tool_defs):
        remote, hosted_failure = search_connectors(queries, connector_search, call)
    results = []
    tools_map: dict[str, dict[str, Any]] = {}
    available_sources = _available_source_summary(catalog)
    for query, group in zip(queries, remote):
        degraded = ("connectors",) if hosted_failure else group.degraded
        result = resolve_search(catalog + group.entries, query, limit, loaded=loaded,
                                services=group.services, degraded=bool(degraded))
        record = _search_group(query, result, degraded, available_sources)
        if ledger:
            ledger.observe(record)
        for hit in result.hits:
            tools_map.setdefault(hit.entry.name, _shared_tool_record(hit.entry))
        results.append(record)
    remote_count = sum(1 for name in tools_map if is_connector_name(name))
    payload: dict[str, Any] = {"queries": queries, "total_available": len(catalog) + remote_count,
                               "results": results, "tools": tools_map}
    if hosted_failure:
        payload["connectors"] = connectors_unavailable(hosted_failure, verb="searched")
    _record_search_metric(current_tool_defs, catalog=catalog, hits=len(tools_map),
                          outcome="connector_unavailable" if hosted_failure else "hits" if tools_map else "no_hits")
    return json.dumps(payload, ensure_ascii=False)


def _record_search_metric(current_tool_defs: list[dict[str, Any]], *, hits: int, outcome: str,
                          catalog: Optional[list[CatalogEntry]] = None) -> None:
    """One ``hermes.tool_search.count`` row: which corpora the search read, never the query."""
    from hermes_cli.observability.shared_metrics_events import record_tool_search

    local = bool(catalog if catalog is not None else _deferrable_in(current_tool_defs))
    hosted = connections_in_scope(current_tool_defs)
    scope = "both" if local and hosted else "connector" if hosted else "local"
    record_tool_search(scope=scope, hits=hits, outcome=outcome)


def dispatch_tool_describe(args: dict[str, Any], *, current_tool_defs: list[dict[str, Any]],
                           config: Optional[ToolSearchConfig] = None,
                           connector_describe: Optional[Any] = None, call: Optional[Any] = None) -> str:
    config = config or load_config_readonly()
    names, err = _string_list_arg(
        args, "names", dedupe=True, max_items=_MAX_DESCRIBE_NAMES_PER_CALL,
        retry_hint="Retry with fewer names per call.")
    if err or names is None:
        return err or tool_error("names must be a non-empty list of strings")
    deferrable = _deferrable_in(current_tool_defs)
    by_name = {name: _fn(td) for td, name in zip(deferrable, _tool_def_names(deferrable)) if name}
    remote_schemas, hosted_failure = remote_schemas_for(names, current_tool_defs, connector_describe, call=call)

    tools: dict[str, dict[str, Any]] = {}
    not_found: list[str] = []
    undescribed: list[str] = []
    errors: dict[str, str] = {}
    session_names = session_tool_names(current_tool_defs)
    for name in names:
        fn = by_name.get(name)
        remote_fn = remote_schemas.get(name)
        if fn is not None:
            tools[name] = {"description": fn.get("description", ""),
                           "parameters": fn.get("parameters", {})}
        elif isinstance(remote_fn, dict):
            tools[name] = {"description": str(remote_fn.get("description", "")),
                           "parameters": remote_fn.get("parameters", {})}
        elif is_connector_name(name):
            (undescribed if hosted_failure else not_found).append(name)
        elif unavailable := session_unavailable_error(name, session_names):
            # A core tool absent here, deferred or not: tool_search cannot surface it.
            errors[name] = unavailable
        elif _registry_entry(name) is not None and not is_deferrable_tool_name(
            name, load_config_readonly().effective_defer_tools):
            # Registered but bridge/core/GUI-surface: a real name, wrong door.
            errors[name] = not_deferrable_error(name, session_names)
        else:
            not_found.append(name)
    result: dict[str, Any] = {"tools": tools}
    if not_found:
        result["not_found"] = not_found
        result["hint"] = "Names in not_found are not currently available. Re-run tool_search to refresh."
    if errors:
        result["errors"] = errors
    if hosted_failure:
        result["connectors"] = connectors_unavailable(hosted_failure, verb="described", names=undescribed)
    return json.dumps(result, ensure_ascii=False)


def scoped_deferrable_names(tool_defs: list[dict[str, Any]]) -> frozenset[str]:
    """Deferrable names in the *pre-assembly* ``tool_defs`` of the session scope — the
    universe ``tool_call`` may reach. Gates bridge dispatch AND the executor unwrap so a
    restricted session cannot invoke an out-of-scope tool via the bridge."""
    defer_tools = load_config_readonly().effective_defer_tools
    return frozenset(n for n in _tool_def_names(tool_defs)
                     if n and is_deferrable_tool_name(n, defer_tools))


def out_of_scope_reason(name: str) -> Optional[str]:
    """Fail-fast reason for a registered session-gated GUI tool outside this session's
    scope (#120413). The generic scope block ("not available ... Use tool_search") sends
    the model on a round-trip tool_search can never satisfy — the tool is not in this
    session's catalog at all. Name the missing surface instead. None for anything else
    (the generic message still applies). Fail-open: never raises."""
    try:
        if _registry_toolset(name) in _DIRECT_SURFACE_TOOLSETS:
            return (f"'{name}' needs a desktop-app session with a GUI surface (preview/terminal panes). "
                    "This session has none: use it only from the Hermes desktop app, not via tool_search.")
    except Exception:
        pass
    return None


def scope_block_reason(name: str) -> str:
    """Block message for a ``tool_call`` naming a tool outside the session's scope. A core tool
    (deferred by ``defer:`` or not) names its real reason, since tool_search cannot surface it
    here; anything else keeps the search hint."""
    return (out_of_scope_reason(name)
            or (unavailable_in_session_reason(name)
                if name in _core_tool_names() and _registry_entry(name) is not None else None)
            or f"'{name}' is not available in this session. Use tool_search to find tools you can call.")


def resolve_underlying_call(args: dict[str, Any], session_tool_names: Optional[Iterable[str]] = None,
                            ) -> tuple[Optional[str], dict[str, Any], Optional[str]]:
    """Parse a ``tool_call`` invocation into (underlying_name, args, error_msg).

    Used by:
    * the dispatcher in ``tools.calls.handle_function_call``,
    * the display layer (so the activity feed shows the underlying tool),
    * the trajectory recorder.

    A connector-only batch resolves
    to ``(CONNECTOR_BATCH_SENTINEL, {"calls": [...]}, None)``: the batch is
    one dispatch unit owned by the ``model_tools`` bridge branch, and the
    sentinel is what planners/display layers see. A single local entry keeps
    the historical single-tool contract unchanged.

    ``session_tool_names`` is the session's own tool list, when the caller has it. Passed
    through so a core tool this session cannot reach reports *unavailable* rather than
    "call it directly" — the static core list cannot tell the two apart.

    On parse error, returns ``(None, {}, error_message)``.
    """
    entries, err = normalize_tool_call_entries(args)
    if err:
        return None, {}, err

    if len(entries) > 1 and any(not is_connector_name(e["name"]) for e in entries):
        return None, {}, local_batch_error(entries)
    if is_connector_name(entries[0]["name"]):
        return CONNECTOR_BATCH_SENTINEL, {"calls": entries}, None

    name = entries[0]["name"]
    raw_args = entries[0]["arguments"]
    unavailable = session_unavailable_error(name, session_tool_names)
    if unavailable:
        return None, {}, unavailable
    if not is_deferrable_tool_name(name, load_config_readonly().effective_defer_tools):
        return None, {}, not_deferrable_error(name, session_tool_names)
    return name, raw_args, None


__all__ = [
    "BRIDGE_TOOL_NAMES",
    "CONNECTOR_BATCH_SENTINEL",
    "TOOL_CALL_NAME",
    "TOOL_DESCRIBE_NAME",
    "TOOL_SEARCH_NAME",
    "AssemblyResult",
    "CatalogEntry",
    "ToolSearchConfig",
    "assemble_tool_defs",
    "bridge_tool_schemas",
    "build_catalog",
    "build_catalog_listing_with_form",
    "classify_tools",
    "dispatch_tool_describe",
    "dispatch_tool_search",
    "estimate_tokens_from_schemas",
    "is_bridge_tool",
    "is_connector_name",
    "is_deferrable_tool_name",
    "listing_token_budget",
    "load_config",
    "normalize_tool_call_entries",
    "out_of_scope_reason",
    "resolve_underlying_call",
    "scope_block_reason",
    "scoped_deferrable_names",
    "search_catalog",
    "should_activate",
    "validate_deferred_call_args",
]


# --- What building the tool list asks of Tool Search ------------------------------------------

_TOOL_SEARCH_LISTING_FORMS = {
    "full": "catalog listing embedded",
    "names": "names-only listing embedded",
    "mixed": "listing embedded (oversized servers summarized)",
    "groups": "server summary embedded (search-only discovery)",
    "none": "no listing (search-only)",
}


def _active_model_config() -> tuple[str, dict[str, Any]]:
    """(model_id, model section) from config.yaml; model_id is "" when unset."""
    cfg = hermes_config.load_config() or {}
    raw_model = cfg.get("model")
    model_cfg: dict[str, Any] = raw_model if isinstance(raw_model, dict) else {}
    raw_model_id = model_cfg.get("model") or model_cfg.get("default") or ""
    if isinstance(raw_model_id, dict):
        raw_model_id, _ = hermes_config.split_model_config_default(raw_model_id)
    return str(raw_model_id).strip(), model_cfg


def _resolve_active_context_length() -> int:
    """Active model's context length for the tool-search gate (0 if unresolvable).

    Order: explicit `model.context_length`; provider-aware resolution (Codex OAuth
    enforces a smaller window than the direct API for the same slug); the on-disk
    metadata cache (slightly stale is fine for picking a tier and avoids a ~200 ms
    /models probe per CLI startup); then the full live resolver.
    """
    try:
        model_id, model_cfg = _active_model_config()
        if not model_id:
            return 0
        # health: allow PLC0415 -- at module top it adds 166 modules (0.26 s) to every importer of tools.deferral
        from agent.model_metadata import get_cached_context_length, get_model_context_length
        # Honor explicit `model.context_length` in config.yaml — short-circuits the OpenRouter /models probe
        # at get_model_context_length step 0, so non-OpenRouter providers don't pay the ~2-3s OpenRouter
        # fetch at every CLI startup. See issue #46620.
        raw_ctx = model_cfg.get("context_length")
        config_ctx = raw_ctx if isinstance(raw_ctx, int) and raw_ctx > 0 else None
        provider = str(model_cfg.get("provider") or "").strip()
        base_url = str(model_cfg.get("base_url") or "").strip()
        api_key = ""
        if provider:
            # Credential resolution failing (offline, no keys) degrades to a
            # provider+base_url-only lookup so static fallbacks still apply.
            try:
                # health: allow PLC0415 -- at module top it adds 61 modules (0.10 s) to every importer of tools.deferral
                from hermes_cli.runtime_provider import resolve_runtime_provider
                rt = resolve_runtime_provider(requested=provider, target_model=model_id) or {}
                base_url = str(rt.get("base_url") or base_url or "").strip()
                api_key = str(rt.get("api_key") or "").strip()
            except Exception as rt_exc:
                logger.debug("Runtime credential resolution failed for tool-search "
                             "context gate (provider=%s): %s — using config values only", provider, rt_exc)
        if config_ctx is None and base_url:
            try:
                cached_ctx = get_cached_context_length(model_id, base_url)
                if isinstance(cached_ctx, int) and cached_ctx > 0:
                    return cached_ctx
            except Exception:
                pass
        return int(get_model_context_length(model_id, base_url=base_url, api_key=api_key,
                                            config_context_length=config_ctx, provider=provider) or 0)
    except Exception as e:
        logger.debug("Could not resolve active context length: %s", e)
        return 0
