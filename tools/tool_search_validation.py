"""Local argument validation for ``tool_call`` against a deferred tool's schema."""

from __future__ import annotations

import copy
import json
import logging
import re
from typing import Any, Dict, Iterable, List, Optional, Tuple

from tools.registry import tool_error
from tools.tool_search_catalog import BRIDGE_TOOL_NAMES, _registry_entry

logger = logging.getLogger("tools.tool_search")

_SCHEMA_LITERAL_KEYS = frozenset({"const", "default", "enum", "example", "examples"})

_ITEM_ENVELOPE_KEYS = ("item",)


def _unwrap_item_envelope(value: Any) -> Tuple[Any, bool]:
    """Unwrap a single-key dict whose only entry looks like ``{"item": <scalar>}``.

    Frontier LLMs (esp. Anthropic/Codex/Responses-style tool-call parsing) occasionally emit
    a JSON-shaped response_item envelope (``{"item": <value>}``) where the schema declares a
    bare scalar (e.g. ``urls: string``) — and the same pattern slipped into array positions as
    ``[{...}]`` because each list element was wrapped individually. Unwrap aggressively when
    the envelope is unambiguous (single key whose name is in ``_ITEM_ENVELOPE_KEYS`` and whose
    value is not itself dict-shaped with the same key).
    """
    if not isinstance(value, dict) or len(value) != 1:
        return value, False
    [(key, inner)] = value.items()
    if key not in _ITEM_ENVELOPE_KEYS:
        return value, False
    if isinstance(inner, dict) and len(inner) == 1 and next(iter(inner)) in _ITEM_ENVELOPE_KEYS:
        return value, False
    return inner, True


def _repair_item_envelopes(value: Any, _seen: Optional[set] = None) -> Tuple[Any, bool]:
    """Recursively unwrap ``{"item": <x>}`` envelopes inside arrays and replace single-item scalars.

    Returns ``(new_value, changed)``. The repair is intentionally idempotent and narrow: it
    only fires when the input shape is unambiguously malformed. Safe against user data because
    ``{"item": X}`` is not a recognised JSON Schema shape for any built-in or registered tool.
    """
    if _seen is None:
        _seen = set()
    oid = id(value)
    if oid in _seen:
        return value, False
    _seen.add(oid)
    changed = False
    if isinstance(value, dict):
        out = {}
        for key, val in value.items():
            new_val, child_changed = _repair_item_envelopes(val, _seen)
            # Unwrap a top-level scalar mapped into {"item": <scalar>}.
            if not child_changed:
                unwrapped, did = _unwrap_item_envelope(val)
                if did:
                    new_val = unwrapped
                    changed = True
            elif child_changed:
                changed = True
            out[key] = new_val
        return (out if changed else value), changed
    if isinstance(value, list):
        any_changed = False
        repaired: List[Any] = []
        for item in value:
            # Unwrap a list element whose only key is the envelope.
            if isinstance(item, dict):
                unwrapped, did = _unwrap_item_envelope(item)
                if did:
                    repaired.append(unwrapped)
                    any_changed = True
                    continue
            new_item, child_changed = _repair_item_envelopes(item, _seen)
            if child_changed:
                any_changed = True
            repaired.append(new_item)
        return (repaired if any_changed else value), any_changed
    return value, False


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
            from model_tools import coerce_tool_args
            candidate_args = coerce_tool_args(name, dict(args))
        except Exception:
            logger.debug("Deferred-argument coercion failed for %s", name, exc_info=True)
            candidate_args = dict(args)
        # Frontier LLMs occasionally emit ``{"item": <scalar>}`` envelopes where the
        # schema declares a bare scalar or array element; that's the JSON shape of an
        # OpenAI Responses / Anthropic tool-result item, not a tool-call argument. Repair
        # before jsonschema validation so the call matches the registered schema.
        try:
            repaired_args, _changed = _repair_item_envelopes(candidate_args)
            if _changed:
                logger.debug(
                    "tool_call to %r: repaired item-envelope args %r -> %r",
                    name, candidate_args, repaired_args,
                )
                candidate_args = repaired_args
        except Exception:  # pragma: no cover — never block on a repair bug
            logger.debug("Item-envelope repair failed for %s", name, exc_info=True)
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
        # mirror the per-entry `arguments` handling below (#114484).
        try:
            raw_calls = json.loads(raw_calls)
        except json.JSONDecodeError as e:
            return [], f"tool_call 'calls' is not valid JSON: {e}"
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
                raw_args = json.loads(raw_args)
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
    from tools.tool_search import _core_tool_names, out_of_scope_reason  # late: imports this module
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
    from tools.tool_search import _core_tool_names  # late: tool_search imports this module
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
