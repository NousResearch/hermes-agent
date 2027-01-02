"""Tool-argument type coercion: repair string-typed values the model emitted against a tool's JSON Schema.

Models emit "42" for integers, "true" for booleans, JSON-encoded strings for
arrays/objects (also nested inside containers), bare scalars where an array
is expected (wrapped in a one-element list), and ``null``, ``{}`` or ``""`` for
optional fields they mean to leave unset (dropped so the tool default applies).
Coercion is schema-guided and conservative: originals are kept whenever a repair
is not unambiguous.
"""

import json
import logging
import re
from decimal import Decimal, InvalidOperation
from typing import Any, Dict, Iterable

from tools.registry import registry
from tools.schema_sanitizer import lift_root_union_properties, resolve_local_schema_ref

# Logger name kept as "model_tools": these messages were always emitted under
# that name and log-based tooling filters on it.
logger = logging.getLogger("model_tools")

_LEAKED_TOOL_ARG_CLOSER_PATTERN = re.compile(
    r"</(?P<tag>arg_value|parameter)>>?(?P<trailing_ws>\s*)$", re.IGNORECASE
)


def _strip_leaked_tool_arg_closer(key: str, value: Any, schema: dict, root_schema: dict) -> Any:
    """Remove a trailing tool-argument closer from a string ``path``/``command`` unless its opener is unclosed."""
    if key not in ("path", "command") or not isinstance(value, str) or not _schema_accepts_kind(schema, "string", root_schema):
        return value
    match = _LEAKED_TOOL_ARG_CLOSER_PATTERN.search(value)
    if match is None:
        return value

    tag = match.group("tag")
    prefix = value[:match.start()]
    opening_pattern = re.compile(rf"<\s*{tag}\b[^>]*>", re.IGNORECASE)
    closing_pattern = re.compile(rf"</\s*{tag}\s*>", re.IGNORECASE)
    if len(opening_pattern.findall(prefix)) > len(closing_pattern.findall(prefix)):
        return value

    logger.debug("coerce_tool_args: stripped leaked trailing tool-argument closer")
    return prefix + match.group("trailing_ws")


def coerce_tool_args(tool_name: str, args: dict[str, Any]) -> dict[str, Any]:
    """Coerce string-typed args to their JSON-Schema types; originals kept on failure."""
    if not args or not isinstance(args, dict):
        return args

    schema = registry.get_schema(tool_name)
    registered = (schema or {}).get("parameters") or {}
    # Same shape the model saw: arguments of a root union sit in ``properties``.
    parameters = lift_root_union_properties(registered)[0]
    properties = parameters.get("properties")
    if not properties:
        return args

    # The model saw the SANITIZED schema (provider-illegal property keys were
    # renamed); map those keys back to the registry's wire names first.
    try:
        from tools.schema_sanitizer import unrename_tool_args
        args = unrename_tool_args(parameters, args)
    except Exception:  # pragma: no cover — never break dispatch
        pass

    entry = registry.get_entry(tool_name)
    strict = entry is not None and entry.strict_args
    _drop_unset_placeholders(tool_name, args, properties if strict else (), parameters)

    for key, value in list(args.items()):
        prop_schema = properties.get(key)
        if not isinstance(prop_schema, dict):  # unknown name, or a ``true`` schema
            continue
        prop_schema = resolve_local_schema_ref(prop_schema, parameters)
        value = args[key] = _strip_leaked_tool_arg_closer(key, value, prop_schema, parameters)
        # A union argument is repaired only where no alternative takes the string as sent ("00123").
        lifted = key not in (registered.get("properties") or {})
        if lifted and isinstance(value, str) and _schema_accepts_kind(prop_schema, "string", parameters):
            continue
        keep_strings = strict or lifted
        expected = prop_schema.get("type") or _union_branch_types(prop_schema, parameters)
        if strict and isinstance(expected, list) and "null" in expected:
            non_null = [kind for kind in expected if kind != "null"]
            if len(non_null) == 1:
                expected = non_null[0]
        if strict and isinstance(value, (list, dict)):
            args[key] = _normalize_json_strings_for_schema(value, prop_schema, parameters, keep_strings=True)
            continue
        if strict and (not isinstance(value, str) or expected not in ("integer", "array")):
            continue
        is_container = isinstance(value, (list, tuple))

        # Bare non-list value for an array schema. Strings go through
        # _coerce_value first so a JSON-encoded array is parsed and a nullable
        # "null" becomes None (not ["null"]). None itself is preserved: the tool's
        # own default handling decides between "omit" and "empty list".
        if expected == "array" and value is not None and not is_container:
            if isinstance(value, str):
                coerced = _coerce_value(value, expected, schema=prop_schema)
                if coerced is not value:
                    args[key] = _normalize_json_strings_for_schema(
                        coerced, prop_schema, parameters, keep_strings=keep_strings
                    )
                    continue
                trimmed = value.strip()
                if trimmed.startswith(("[", "{")) and not _parses_as_json(trimmed):
                    # A container-shaped string that fails to parse is a malformed
                    # emission, not a scalar: wrapping it in [value] would hand the
                    # tool a valid one-element list and smuggle the bad payload past
                    # its own guards. Keep the original string so the tool rejects it.
                    logger.warning("coerce_tool_args: %s.%s looks like a JSON container "
                                   "string but could not be parsed — keeping the original "
                                   "string for the tool to reject.", tool_name, key)
                    continue
                args[key] = [value]
                logger.info("coerce_tool_args: wrapped bare string in list for %s.%s", tool_name, key)
                continue
            args[key] = [value]
            logger.info("coerce_tool_args: wrapped bare %s in list for %s.%s", type(value).__name__, tool_name, key)
            continue

        if not isinstance(value, str):
            # Native container: still normalize JSON-encoded elements/sub-fields.
            if (expected == "array" and is_container) or (expected == "object" and isinstance(value, dict)):
                args[key] = _normalize_json_strings_for_schema(
                    value, prop_schema, root_schema=parameters, keep_strings=keep_strings
                )
            continue
        if not expected and not _schema_allows_null(prop_schema):
            continue
        coerced = _coerce_value(value, expected, schema=prop_schema)
        if coerced is not value:
            args[key] = coerced
            if isinstance(coerced, (list, tuple, dict)):
                args[key] = _normalize_json_strings_for_schema(
                    coerced, prop_schema, root_schema=parameters, keep_strings=keep_strings
                )

    return args


# Optional number fields whose handler reads a blank as "clear this setting", not as "unset".
_BLANK_CLEARS = {"cronjob_manage": ("repeat", "jitter_seconds")}


def _drop_unset_placeholders(tool_name: str, args: dict[str, Any], keep: Iterable[str], parameters: dict) -> None:
    """Remove the optional arguments, *keep* aside, whose value only says "unset", so the tool's own default applies."""
    required = parameters["required"] if isinstance(parameters.get("required"), list) else ()
    kept = (*keep, *required, *_BLANK_CLEARS.get(tool_name, ()))
    for key, value in list(args.items()):
        prop_schema = resolve_local_schema_ref(parameters["properties"].get(key), parameters)
        if key in kept or not isinstance(prop_schema, dict) or not prop_schema:
            continue
        expected = prop_schema.get("type") or _union_branch_types(prop_schema, parameters)
        if _is_unset_placeholder(value, prop_schema, expected):
            del args[key]
            logger.debug("coerce_tool_args: dropped %r placeholder for optional %s.%s", value, tool_name, key)


def _is_unset_placeholder(value: Any, schema: dict, expected: str | list | None) -> bool:
    """True when *value* is how a model that fills every optional slot spells "unset" (#72036), and
    *schema* provably rejects it, so passing it on can only break the handler.

    ``""`` where only numbers or booleans fit (*expected*, so unions count); ``null``, or ``{}`` for a
    non-object, at a bare single-type property. Compositions, ``nullable`` and an enum naming ``null``
    may accept ``null``, and an object field may mean ``{}``: those keep the value.
    """
    if isinstance(value, str):
        types = {expected} if isinstance(expected, str) else set(expected or ())
        return not value.strip() and bool(types & _SCALAR_TYPES) and not types & {"string", "object"}
    if value is not None and value != {}:
        return False
    if not isinstance(expected, str) or expected == "null" or schema.get("nullable") is True:
        return False
    if any(key in schema for key in ("anyOf", "oneOf", "allOf", "const")) or None in (schema.get("enum") or ()):
        return False
    return value is None or expected != "object"


def _union_branch_types(schema: dict, root_schema: Any) -> str | list | None:
    """Branch types of a type-less ``anyOf``/``oneOf`` property as the equivalent ``type`` list.

    A union with no top-level ``type`` (terminal ``notify: anyOf[boolean, array]``, a
    non-nullable MCP ``Union[bool, list[str]]``) otherwise yields ``expected=None`` and
    its string-typed values reach the handler uncoerced (#123345). Desugaring to a type
    list reuses the type-list machinery unchanged, so ``anyOf[X, Y]`` coerces exactly
    like ``type: [X, Y]``. Returns ``None`` (leave the value alone) when a branch has
    no plain scalar type (nested union, dangling/cyclic ``$ref``) or any branch accepts
    ``string``: the string is then already valid and must not be reinterpreted.
    """
    for union_key in ("anyOf", "oneOf"):
        branches = schema.get(union_key)
        if not isinstance(branches, list) or not branches:
            continue
        types: list[str] = []
        for branch in branches:
            branch_type = resolve_local_schema_ref(branch, root_schema).get("type") if isinstance(branch, dict) else None
            if not isinstance(branch_type, str) or branch_type == "string":
                return None
            types.append(branch_type)
        unique = list(dict.fromkeys(types))
        return unique[0] if len(unique) == 1 else unique
    return None


def _schema_accepts_kind(
    schema: Any,
    kind: str,
    root_schema: Any = None,
    seen_schema_ids: frozenset[int] = frozenset(),
) -> bool:
    """True when *schema* permits JSON type *kind* via ``type`` or any anyOf/oneOf/allOf branch."""
    if not isinstance(schema, dict):
        return False
    if id(schema) in seen_schema_ids:
        return False
    # Track this branch only: a recursive union must not hide its other alternatives.
    seen_schema_ids = seen_schema_ids | {id(schema)}
    if root_schema is None:
        root_schema = schema
    schema = resolve_local_schema_ref(schema, root_schema)
    t = schema.get("type")
    if t == kind or (isinstance(t, list) and kind in t):
        return True
    return any(isinstance(branches := schema.get(union_key), list) and any(_schema_accepts_kind(b, kind, root_schema, seen_schema_ids) for b in branches)
               for union_key in ("anyOf", "oneOf", "allOf"))


def _normalize_json_strings_for_schema(
    value: Any,
    schema: Any,
    root_schema: Any = None,
    *,
    keep_strings: bool = False,
) -> Any:
    """Recursively parse JSON-encoded strings where the schema expects array/object.

    Schema-guided: a string is only parsed when its schema position expects a
    container, so legitimate JSON-looking ``type: string`` fields survive.
    ``keep_strings`` (strict tools) also leaves a string alone when a union accepts both.
    Returns the same object when nothing changed (identity = cheap no-op check).

    Ported from cline/cline#11803, adapted to hermes-agent's coercion layer.
    """
    if not isinstance(schema, dict):
        return value
    if root_schema is None:
        root_schema = schema
    schema = resolve_local_schema_ref(schema, root_schema)

    if isinstance(value, str):
        if keep_strings and _schema_accepts_kind(schema, "string", root_schema):
            return value
        trimmed = value.strip()
        expects_array = _schema_accepts_kind(schema, "array", root_schema)
        expects_object = _schema_accepts_kind(schema, "object", root_schema)
        if not ((expects_array and trimmed.startswith("[")) or (expects_object and trimmed.startswith("{"))):
            # A nested scalar ("2" for an integer sub-field) follows the top-level rule.
            expected = schema.get("type") or _union_branch_types(schema, root_schema)
            types = {expected} if isinstance(expected, str) else set(expected or ())
            if keep_strings or not types & _SCALAR_TYPES or "string" in types:
                return value
            return _coerce_value(value, expected, schema=schema)
        try:
            parsed = json.loads(trimmed)
        except (ValueError, TypeError):
            return value
        if not ((isinstance(parsed, list) and expects_array) or (isinstance(parsed, dict) and expects_object)):
            return value
        value = parsed

    if isinstance(value, list):
        items_schema = schema.get("items")
        if not isinstance(items_schema, dict):
            return value
        out = [
            _normalize_json_strings_for_schema(
                item, items_schema, root_schema=root_schema, keep_strings=keep_strings
            )
            for item in value
        ]
        return out if any(n is not o for n, o in zip(out, value)) else value

    if isinstance(value, dict):
        props = schema.get("properties")
        if not isinstance(props, dict):
            return value
        out = dict(value)
        for k, prop_schema in props.items():
            if k in value and isinstance(prop_schema, dict):
                out[k] = _normalize_json_strings_for_schema(
                    value[k], prop_schema, root_schema=root_schema, keep_strings=keep_strings
                )
        return out if any(out[k] is not v for k, v in value.items()) else value

    return value


def _coerce_value(value: str, expected_type, schema: dict | None = None):
    """Coerce string *value* to *expected_type* (str or union list); original on failure."""
    if _schema_allows_null(schema) and value.strip().lower() == "null":
        return None

    if isinstance(expected_type, list):
        # A string the fragment already accepts needs no repair — else the next member always won
        # ("00123" -> 123, "1.10" -> 1.1, "false" -> False). One its enum/const/pattern/length
        # rejects still tries the other members ("1" -> 1 for enum [1, 2]), and a JSON-encoded list or
        # object is still unpacked when the union allows that container.
        if "string" in expected_type and _string_meets_constraints(value, schema):
            container = {"[": "array", "{": "object"}.get(value.strip()[:1])
            expected_type = [container] if container in expected_type else []
        return next((r for t in expected_type if (r := _coerce_value(value, t, schema=schema)) is not value), value)

    coercer = _SCALAR_COERCERS.get(expected_type)
    if coercer is not None:
        return coercer(value)
    return None if expected_type == "null" and value.strip().lower() == "null" else value


def _string_meets_constraints(value: str, schema: dict | None) -> bool:
    """True when string *value* passes the fragment's string-applicable keywords (enum, const,
    pattern, minLength, maxLength). A pattern Python cannot compile cannot justify a repair: it passes."""
    if not isinstance(schema, dict):
        return True
    if isinstance(schema.get("enum"), list) and value not in schema["enum"]:
        return False
    if "const" in schema and schema["const"] != value:
        return False
    if isinstance(schema.get("minLength"), int) and len(value) < schema["minLength"]:
        return False
    if isinstance(schema.get("maxLength"), int) and len(value) > schema["maxLength"]:
        return False
    pattern = schema.get("pattern")
    if isinstance(pattern, str):
        try:
            return re.search(pattern, value) is not None
        except re.error:
            return True
    return True


def _schema_allows_null(schema: dict | None) -> bool:
    """True when a JSON Schema fragment explicitly permits null."""
    if not isinstance(schema, dict):
        return False
    schema_type = schema.get("type")
    if schema_type == "null" or (isinstance(schema_type, list) and "null" in schema_type):
        return True
    if schema.get("nullable") is True:
        return True
    return any(isinstance(variants := schema.get(union_key), list)
               and any(isinstance(v, dict) and v.get("type") == "null" for v in variants)
               for union_key in ("anyOf", "oneOf"))


def _may_accept_string(schema: Any, root_schema: Any, seen_schema_ids: frozenset[int] = frozenset()) -> bool:
    """False only when *schema* rules every string out. Fails open: a branch with no ``type``,
    ``const`` or ``enum`` of its own, or one that recurses, accepts strings."""
    if not isinstance(schema, dict) or id(schema) in seen_schema_ids:
        return schema is not False
    seen_schema_ids = seen_schema_ids | {id(schema)}
    schema = resolve_local_schema_ref(schema, root_schema)
    kind = schema.get("type")
    if kind is not None and "string" not in (kind if isinstance(kind, list) else [kind]):
        return False
    if "const" in schema and not isinstance(schema["const"], str):
        return False
    if isinstance(choices := schema.get("enum"), list) and not any(isinstance(c, str) for c in choices):
        return False
    return all(rule(_may_accept_string(b, root_schema, seen_schema_ids) for b in branches)
               for key, rule in (("anyOf", any), ("oneOf", any), ("allOf", all))
               if isinstance(branches := schema.get(key), list))


def looks_like_broken_json(value: Any) -> bool:
    """True for text that opens like a JSON array or object and does not parse."""
    return isinstance(value, str) and value.strip().startswith(("[", "{")) and not _parses_as_json(value.strip())


def broken_json_arg_error(parameters: Any, args: Any) -> str | None:
    """Why a call is refused when a top-level argument whose schema wants an array or object
    (and never a string) arrived as text that opens like JSON but does not parse.

    Providers pass a malformed structured argument on as a string. A downstream "must be an
    object" / "operations[0] needs an 'action'" never says the TEXT is broken, so the model
    resends the same text. Names the parse error and its offset only, never the payload."""
    properties = parameters.get("properties") if isinstance(parameters, dict) else None
    if not isinstance(properties, dict) or not isinstance(args, dict):
        return None
    for key, value in args.items():
        spec = properties.get(key)
        if not isinstance(spec, dict) or not looks_like_broken_json(value):
            continue
        kinds = [k for k in ("array", "object") if _schema_accepts_kind(spec, k, parameters)]
        if not kinds or _may_accept_string(spec, parameters):
            continue
        try:
            json.loads(value.strip())
        except ValueError as exc:
            expected = " or ".join(f"a JSON {k}" for k in kinds)
            return (f"{key} must be {expected}, but the text sent for it is not valid JSON ({exc}). "
                    f"Fix the JSON syntax and send {key} as a native {' or '.join(kinds)}, not a quoted string.")
    return None


def _parses_as_json(value: str) -> bool:
    """True when *value* is well-formed JSON (any kind); False on parse failure."""
    try:
        json.loads(value)
        return True
    except (ValueError, TypeError):
        return False


def _coerce_json(value: str, expected_python_type: type):
    """json.loads *value* when the schema expects array/object; original string on mismatch."""
    name = expected_python_type.__name__
    try:
        parsed = json.loads(value)
    except (ValueError, TypeError) as exc:
        logger.warning("coerce_tool_args: failed to parse string as JSON for expected type %s: %s", name, exc)
        return value
    if isinstance(parsed, expected_python_type):
        logger.debug("coerce_tool_args: coerced string to %s via json.loads", name)
        return parsed
    logger.warning("coerce_tool_args: JSON-parsed value is %s, expected %s — skipping coercion",
                   type(parsed).__name__, name)
    return value


def _coerce_number(value: str, integer_only: bool = False):
    """Parse *value* as a number; original string on failure, inf/nan, or decimals when integer_only.

    Integer literals are parsed with ``int`` directly so large integers (Discord
    snowflakes, Telegram ids) keep full precision: a ``float`` round-trip silently
    corrupts values beyond 2**53. This guards integer branches newly coerced through
    type-less unions (#123345) and also fixes the pre-existing precision loss for a
    plain ``type: integer`` (which already corrupted large ids on main). The set of
    accepted strings is unchanged — ``float`` already accepted underscores and
    unicode digits.
    """
    try:
        return int(value.strip())
    except (ValueError, OverflowError):
        pass
    try:
        f = float(value)
    except (ValueError, OverflowError):
        return value
    if f != f or f in (float("inf"), float("-inf")):
        return value  # not JSON-serializable
    if f == int(f):
        # The float may have rounded ("9007199254740993e0") or underflowed ("1e-500") onto an
        # integer: return an int only when the literal itself is that exact integer.
        exact = _exact_integer(value)
        if exact is not None:
            return exact
    return value if integer_only else f


def _exact_integer(value: str) -> int | None:
    """The integer *value* spells exactly (``"1e3"``, ``"2.0"``), or ``None`` when it is not one."""
    try:
        d = Decimal(value.strip())
    except InvalidOperation:
        return None
    return int(d) if d.is_finite() and d == d.to_integral_value() else None


def _coerce_boolean(value: str):
    """Parse "true"/"false" (case-insensitive); original string otherwise."""
    return {"true": True, "false": False}.get(value.strip().lower(), value)


_SCALAR_TYPES = {"integer", "number", "boolean"}

# JSON-Schema scalar/container type -> coercer; "null" and unions are handled in _coerce_value.
_SCALAR_COERCERS = {
    "integer": lambda v: _coerce_number(v, integer_only=True),
    "number": _coerce_number,
    "boolean": _coerce_boolean,
    "array": lambda v: _coerce_json(v, list),
    "object": lambda v: _coerce_json(v, dict),
}
