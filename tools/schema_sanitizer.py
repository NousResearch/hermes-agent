"""Sanitize tool JSON schemas for strict LLM backends. llama.cpp's grammar converter fails on
``{"type": "object"}`` without ``properties``, bare-string schemas and ``type`` arrays; Anthropic
rejects nullable ``anyOf`` at the top of ``input_schema``; Fireworks rejects ``default`` beside
``$ref``; Codex rejects top-level combinators. Walks a deep copy and fixes only those shapes.
Legacy boolean ``required`` flags are removed from schema positions, lifting property-level
``true`` flags into the parent's required-name list; literal defaults/consts are not schemas."""

from __future__ import annotations

import copy
import json
import logging
import re
from typing import Any, Callable
from urllib.parse import unquote

logger = logging.getLogger(__name__)

# Anthropic (and Bedrock/Vertex/Azure fronting it) reject property keys not matching this; one bad
# key anywhere in the tools array 400s the request (Cloudflare's MCP ships 61).
_PROP_KEY_RE = re.compile(r"^[a-zA-Z0-9_.-]{1,64}$")
_PROP_KEY_BAD_CHARS = re.compile(r"[^a-zA-Z0-9_.-]")
_UNION_KEYS = ("anyOf", "oneOf")
_UNION_META_KEYS = ("title", "description", "default", "examples")  # copied onto replacements


def _empty_object() -> dict:
    return {"type": "object", "properties": {}, "required": []}


def _rewrite(schema: Any, fn: Callable[[dict], Any]) -> Any:
    """Bottom-up map over a schema tree: lists/dicts recurse, then *fn* sees each dict."""
    if isinstance(schema, list):
        return [_rewrite(item, fn) for item in schema]
    if not isinstance(schema, dict):
        return schema
    return fn({k: _rewrite(v, fn) for k, v in schema.items()})


def sanitize_property_key(key: str) -> str:
    """Deterministically map an arbitrary property key to a conforming one."""
    return _PROP_KEY_BAD_CHARS.sub("_", key)[:64] or "param"


def _rename_property_keys(props: dict, path: str) -> dict[str, str]:
    """{original_key: conforming_key} for one properties dict (identity entries omitted).
    Deterministic (insertion order, numeric suffixes on collision) so the model-visible schema
    and the dispatch-time reverse map from the registry's original schema agree."""
    renames: dict[str, str] = {}
    taken = {k for k in props if _PROP_KEY_RE.match(k)}
    for key in (k for k in props if not _PROP_KEY_RE.match(k)):
        base = sanitize_property_key(key)
        candidate, i = base, 2
        while candidate in taken:
            candidate, i = base[: 64 - len(f"_{i}")] + f"_{i}", i + 1
        taken.add(candidate)
        renames[key] = candidate
        logger.debug("schema_sanitizer[%s]: renamed property key %r -> %r "
                     "(provider key-pattern compat)", path, key, candidate)
    return renames


# RFC 6901: an array index is "0" or a number without leading zeros; "~" escapes only "~0" and "~1".
_POINTER_INDEX = re.compile(r"0|[1-9][0-9]*")
_BAD_POINTER_ESCAPE = re.compile(r"~(?![01])")


def _local_ref_target(schema: dict, root_schema: Any) -> dict | None:
    """The node itself that *schema*'s document-local ``$ref`` points at, or None (no ref, remote, dangling)."""
    ref = schema.get("$ref")
    if not isinstance(ref, str) or not ref.startswith("#"):
        return None
    # A $ref is a URI reference: percent-decode the fragment, then read it as a JSON Pointer.
    pointer = unquote(ref[1:])
    if pointer and not pointer.startswith("/"):
        return None  # a plain-name anchor such as "#Address", not a pointer
    target: Any = root_schema
    for raw_token in pointer.split("/")[1:]:
        if _BAD_POINTER_ESCAPE.search(raw_token):
            return None
        token = raw_token.replace("~1", "/").replace("~0", "~")
        if isinstance(target, dict) and token in target:
            target = target[token]
        elif isinstance(target, list) and _POINTER_INDEX.fullmatch(token) and int(token) < len(target):
            # Path refs can pass through arrays, e.g. zod-to-json-schema's "#/properties/a/anyOf/0".
            target = target[int(token)]
        else:
            return None
    return target if isinstance(target, dict) else None


def resolve_local_schema_ref(schema: Any, root_schema: Any, seen_refs: set[str] | None = None) -> Any:
    """Follow a document-local ``$ref`` in *schema* against *root_schema*, for dispatch-time
    decisions (argument coercion, key unrenaming). Remote, malformed or dangling refs come back
    unchanged; sibling keywords are kept, and the referenced schema wins where they conflict."""
    if not isinstance(schema, dict) or not isinstance(root_schema, dict):
        return schema
    seen = seen_refs or set()
    target = _local_ref_target(schema, root_schema)
    if target is None or (ref := schema["$ref"]) in seen:
        return schema

    resolved = resolve_local_schema_ref(target, root_schema, seen | {ref})
    siblings = {key: value for key, value in schema.items() if key != "$ref"}
    if not siblings or not isinstance(resolved, dict):
        return resolved
    combined = dict(resolved)
    for key, value in siblings.items():
        combined.setdefault(key, value)
    return combined


_ROOT_COMBINATOR_KEYS = ("allOf", "anyOf", "oneOf")
_ROOT_COMBINATOR_REF = re.compile(r"#/(?:allOf|anyOf|oneOf)/")


def _as_const(sub: Any) -> Any:
    """A single-value ``enum`` (older pydantic ``Literal``) spelled as the equivalent ``const``."""
    enum = sub.get("enum") if isinstance(sub, dict) else None
    if not isinstance(enum, list) or len(enum) != 1 or "const" in sub:
        return sub
    return {**{key: value for key, value in sub.items() if key != "enum"}, "const": enum[0]}


def _argument_set(variants: dict[str, list], required: list[str]) -> str:
    """``action="get", id``: one alternative's required names, fixed values inline."""
    parts = []
    for name in required:
        subs = [_as_const(sub) for sub in variants.get(name, ())]
        fixed = len(subs) == 1 and isinstance(subs[0], dict) and "const" in subs[0]
        parts.append(f"{name}={json.dumps(subs[0]['const'])}" if fixed else name)
    return ", ".join(parts)


def _collect_arguments(node: Any, root: dict, seen: frozenset[int] = frozenset()
                       ) -> tuple[dict[str, list], list[str], list[str]]:
    """``({name: [schema, ...]}, required names, argument sets)`` of an object schema, combinators at
    any depth included. A name the node declares itself wins over its branches. A name is required
    when every ``anyOf``/``oneOf`` alternative, or any ``allOf`` part, requires it."""
    node = resolve_local_schema_ref(node, root)
    if not isinstance(node, dict):
        return {}, [], []  # ``true`` accepts anything, so it requires nothing
    own, needs = node.get("properties"), node.get("required")
    own = own if isinstance(own, dict) else {}
    found = {name: [sub] for name, sub in own.items()}
    required = [name for name in needs if isinstance(name, str)] if isinstance(needs, list) else []
    sets: list[str] = []
    for key in _ROOT_COMBINATOR_KEYS:
        raw = node.get(key)
        if not isinstance(raw, list) or not raw or id(raw) in seen:  # seen: a recursive union
            continue
        # Tool arguments are always an object, so a ``null`` alternative is never taken.
        branches = [_collect_arguments(branch, root, seen | {id(raw)}) for branch in raw if not _is_null_branch(branch)]
        for variants, _, _ in branches:
            for name, subs in variants.items():
                if name not in own:
                    known = found.setdefault(name, [])
                    known.extend(sub for sub in subs if sub not in known)
        needed = [names for _, names, _ in branches]
        if key == "allOf":
            required += [name for names in needed for name in names]
            sets += [entry for _, _, nested in branches for entry in nested]
        else:
            required += [name for name in (needed or [[]])[0] if all(name in names for names in needed)]
            if all(needed) and any(variants for variants, _, _ in branches):
                sets += dict.fromkeys(_argument_set(variants, names) for variants, names, _ in branches)
    return found, list(dict.fromkeys(required)), sets


def _ref_as_all_of(node: dict) -> dict:
    """``$ref`` beside its own ``properties``/``required`` as the equivalent ``allOf``: both apply,
    while ``resolve_local_schema_ref`` lets the target win. Siblings stay put, so paths still resolve."""
    if not isinstance(node.get("$ref"), str) or not node.keys() & {"properties", "required"}:
        return node
    rest = {key: value for key, value in node.items() if key != "$ref"}
    parts = rest.get("allOf")
    return {**rest, "allOf": [*(parts if isinstance(parts, list) else []), {"$ref": node["$ref"]}]}


def _move_combinator_refs_to_defs(params: dict, source: dict) -> dict:
    """Repoint every ``$ref`` into a root combinator (zod-to-json-schema writes a reused sub-schema as
    ``#/anyOf/0/properties/filter``) at a copy in ``$defs``: the combinator itself is stripped."""
    names: dict[str, str] = {}
    defs = dict(params["$defs"]) if isinstance(params.get("$defs"), dict) else {}

    def repoint(node: dict) -> dict:
        ref = node.get("$ref")
        if not isinstance(ref, str) or not _ROOT_COMBINATOR_REF.match(ref):
            return node
        if ref not in names:
            target = resolve_local_schema_ref({"$ref": ref}, source)
            if target.get("$ref") == ref:
                return node  # dangling in the server's own schema
            name = sanitize_property_key(ref[2:].replace("/", "_"))
            while name in defs:
                name += "_"
            names[ref], defs[name] = name, {}  # registered first: the target may refer to itself
            defs[name] = _rewrite(target, repoint)
        return {**node, "$ref": f"#/$defs/{names[ref]}"}

    defs.update({name: _rewrite(sub, repoint) for name, sub in list(defs.items())})
    out = {**params, "properties": _rewrite(params["properties"], repoint)}
    if defs:
        out["$defs"] = defs
    return out


def lift_root_union_properties(params: Any) -> tuple[Any, list[str]]:
    """Lift the arguments inside a ROOT ``anyOf``/``oneOf``/``allOf`` into root ``properties``.

    Strict backends reject root combinators, so they are stripped; servers that build a schema from
    zod's ``z.union``/``discriminatedUnion`` keep every argument inside the branches, and the model
    saw ``properties: {}``. A name with several schemas becomes an ``anyOf`` (same-typed consts an
    ``enum``). Returns the schema, combinators still in place, plus one entry per alternative's
    argument set when they differ. A schema whose branches add no name comes back as is; the input
    is never mutated."""
    if not isinstance(params, dict) or not any(key in params for key in _ROOT_COMBINATOR_KEYS):
        return params, []
    original, params = params, _rewrite(params, _ref_as_all_of)
    found, required, sets = _collect_arguments(params, params)
    own = params.get("properties")
    own = own if isinstance(own, dict) else {}
    if not found.keys() - own.keys():
        return original, []
    props = {}
    for name, subs in found.items():
        if name not in own:  # a direct ref into the union is resolved, so equal schemas merge
            subs = [resolve_local_schema_ref(sub, params) if isinstance(sub, dict)
                    and _ROOT_COMBINATOR_REF.match(str(sub.get("$ref"))) else sub for sub in subs]
            subs = [sub for i, sub in enumerate(subs) if sub not in subs[:i]]
        props[name] = subs[0] if len(subs) == 1 else collapse_const_unions({"anyOf": [_as_const(s) for s in subs]})
    lifted = {**params, "properties": props, "required": [name for name in required if name in props]}
    return _move_combinator_refs_to_defs(lifted, params), sets if len(sets) > 1 else []


def _with_branches(schema: Any, root: Any, seen: set[int]) -> list[dict]:
    """*schema* and every schema in its combinators, ``$ref``s resolved, each once."""
    if id(schema) in seen:
        return []
    seen.add(id(schema))
    node = resolve_local_schema_ref(schema, root)
    if not isinstance(node, dict):
        return []
    branches = [branch for key in _ROOT_COMBINATOR_KEYS if isinstance(node.get(key), list) for branch in node[key]]
    return [node, *(sub for branch in branches for sub in _with_branches(branch, root, seen))]


def unrename_tool_args(params_schema: Any, args: Any, root_schema: Any = None) -> Any:
    """Map sanitized keys in model-emitted args back to wire names. ``params_schema`` is the
    ORIGINAL registry schema; recurses into objects/array items, following local ``$ref``s and
    union branches (the sanitizer renames keys inside both); unknown keys pass through, and so
    does a key that some branch declares under exactly that name."""
    if not isinstance(args, (dict, list)):
        return args
    root = params_schema if root_schema is None else root_schema
    nodes = _with_branches(params_schema, root, set())
    if isinstance(args, list):
        items = {"anyOf": [node["items"] for node in nodes if isinstance(node.get("items"), dict)]}
        return [unrename_tool_args(items, item, root) for item in args]
    props: dict[str, list] = {}
    for node in nodes:
        for name, sub in node["properties"].items() if isinstance(node.get("properties"), dict) else ():
            props.setdefault(name, []).append(sub)
    reverse = {v: k for k, v in _rename_property_keys(props, "<unrename>").items()}
    return {(orig := reverse.get(key, key)): unrename_tool_args({"anyOf": props.get(orig, [])}, value, root)
            for key, value in args.items()}


def sanitize_tool_schemas(tools: list[dict]) -> list[dict]:
    """Deep-copied ``tools`` (OpenAI format) with sanitized parameter schemas; safe to mutate."""
    return [_sanitize_single_tool(tool) for tool in tools] if tools else tools


def _sanitize_single_tool(tool: dict) -> dict:
    out = copy.deepcopy(tool)
    fn = out.get("function") if isinstance(out, dict) else None
    if not isinstance(fn, dict):
        return out
    params = fn.get("parameters")
    if not isinstance(params, dict):  # missing / non-dict → minimal valid shape
        fn["parameters"] = _empty_object()
        return out
    name = fn.get("name", "<tool>")
    params, argument_sets = lift_root_union_properties(params)
    if argument_sets:  # the strip below drops which arguments go together; say it once here
        hint = "Argument sets (provide one): " + " | ".join(argument_sets)
        fn["description"] = f"{fn.get('description') or ''}\n\n{hint}".lstrip()
    # Draft-07 tuple ``items: [...]`` 400s the whole request on Anthropic (direct or via an
    # aggregator) and Moonshot; every backend probed accepts the 2020-12 ``prefixItems`` spelling.
    top = _sanitize_node(convert_tuple_items_to_prefix_items(params), path=name)
    top = top if isinstance(top, dict) else {}  # guarantee an object with properties on top
    top["type"] = "object"
    if not isinstance(top.get("properties"), dict):
        top["properties"] = {}
    if not isinstance(top.get("required"), list):
        top["required"] = []
    # The recursive pass only handles array-form ``type: [X, "null"]``; collapse anyOf unions
    # here, keeping ``nullable: true`` so ``tools.arg_coercion._schema_allows_null`` still coerces.
    top = strip_nullable_unions(top, keep_nullable_hint=True)
    top = _strip_top_level_combinators(top, path=name)
    fn["parameters"] = _strip_ref_siblings(top)
    return out


_REF_FORBIDDEN_SIBLINGS = frozenset({"default"})  # strict validators reject these beside ``$ref``


def _strip_ref_siblings(node: Any) -> Any:
    """Recursively drop forbidden siblings of ``$ref`` (Fireworks rejects ``default`` there)."""
    def strip(out: dict) -> dict:
        for key in _REF_FORBIDDEN_SIBLINGS if "$ref" in out else ():
            out.pop(key, None)
        return out
    return _rewrite(node, strip)


_TOP_LEVEL_FORBIDDEN_KEYS = ("allOf", "anyOf", "oneOf", "enum", "not")


def _strip_top_level_combinators(params: dict, *, path: str = "<tool>") -> dict:
    """Drop combinators from the TOP level only (Codex rejects them there). What remains of them is
    conditional-required hints (``lift_root_union_properties`` kept the arguments), so validity is
    unchanged (handlers re-validate); nested ones stay."""
    if not isinstance(params, dict):
        return params
    out = dict(params)
    for key in [k for k in _TOP_LEVEL_FORBIDDEN_KEYS if k in out]:
        logger.debug("schema_sanitizer[%s]: stripped top-level %r combinator "
                     "from tool parameters (strict-backend compat)", path, key)
        del out[key]
    return out


def _is_null_branch(item: Any) -> bool:
    return isinstance(item, dict) and item.get("type") == "null"


def _carry_union_meta(outer: dict, replacement: dict, *, skip_default_on_ref: bool) -> None:
    """Copy outer-union metadata onto *replacement* where absent (``default`` is illegal beside
    ``$ref`` on strict backends, hence ``skip_default_on_ref``)."""
    for meta_key in _UNION_META_KEYS:
        if meta_key in outer and meta_key not in replacement and not (
                skip_default_on_ref and meta_key == "default" and "$ref" in replacement):
            replacement[meta_key] = outer[meta_key]


def strip_nullable_unions(schema: Any, *, keep_nullable_hint: bool = True) -> Any:
    """Collapse ``anyOf``/``oneOf`` nullable unions (MCP/Pydantic optional fields) to the single
    non-null branch: Anthropic rejects the null branch and optionality already lives in the parent's
    ``required``. Only when a null branch was dropped AND exactly one non-null branch survives.
    ``keep_nullable_hint`` sets ``nullable: true`` for runtime ``"null"`` → ``None`` coercion."""
    def collapse(stripped: dict) -> Any:
        for key in _UNION_KEYS:
            variants = stripped.get(key)
            if not isinstance(variants, list):
                continue
            non_null = [item for item in variants if not _is_null_branch(item)]
            if len(non_null) == 1 and len(non_null) != len(variants):
                replacement = dict(non_null[0]) if isinstance(non_null[0], dict) else {}
                if keep_nullable_hint:
                    replacement.setdefault("nullable", True)
                _carry_union_meta(stripped, replacement, skip_default_on_ref=True)
                return _rewrite(replacement, collapse)  # the survivor may itself be a union
        return stripped
    return _rewrite(schema, collapse)


_CONST_PRIMITIVE_TYPES: dict[type, str] = {
    bool: "boolean", int: "integer", float: "number", str: "string"}


def _const_branch_type(branch: Any) -> str | None:
    """Primitive JSON-Schema type of a pure ``const`` branch (declared ``type``, if any, must match;
    only ``title``/``description`` may accompany it), else None."""
    if not isinstance(branch, dict) or "const" not in branch \
            or set(branch) - {"const", "type", "title", "description"}:
        return None
    # ``type(value)`` lookup (not isinstance): bool is a subclass of int.
    json_type = _CONST_PRIMITIVE_TYPES.get(type(branch["const"]))
    return json_type if branch.get("type") in (None, json_type) else None


def collapse_const_unions(schema: Any) -> Any:
    """Collapse ``anyOf``/``oneOf`` unions of same-typed consts (Rust/TS MCP servers emit
    ``{"anyOf": [{"const": "red"}, {"const": "green"}]}``) to ``enum``; ported from block/goose
    ``tool_schema_normalize.rs`` (Apache-2.0). Only when EVERY non-null branch is a pure ``const``
    of one primitive type (``bool`` never merges with ``integer``); one ``{"type": "null"}`` branch
    is tolerated as ``nullable: true``. Branch order kept; outer metadata carried; input never
    mutated."""
    def collapse(out: dict) -> Any:
        for key in _UNION_KEYS:
            variants = out.get(key)
            if not isinstance(variants, list) or not variants:
                continue
            null_branches = [i for i in variants if _is_null_branch(i) and "const" not in i]
            const_branches = [item for item in variants if item not in null_branches]
            if len(null_branches) > 1 or not const_branches:
                continue
            branch_types = {_const_branch_type(item) for item in const_branches}
            if len(branch_types) != 1 or None in branch_types:
                continue
            replacement: dict = {
                "type": branch_types.pop(), "enum": [item["const"] for item in const_branches]}
            if null_branches or out.get("nullable") is True:
                replacement["nullable"] = True
            _carry_union_meta(out, replacement, skip_default_on_ref=False)
            return replacement
        return out
    return _rewrite(schema, collapse)


_BARE_TYPE_NAMES = frozenset({"object", "string", "number", "integer", "boolean", "array", "null"})
# Values that are NOT schemas (recursing would treat a required name like "path" as a bare schema).
_NON_SCHEMA_LIST_KEYS = frozenset({"required", "enum", "examples", "dependentRequired"})
_SCHEMA_MAP_KEYS = frozenset({"properties", "$defs", "definitions", "patternProperties", "dependentSchemas"})
_SCHEMA_CHILD_KEYS = frozenset({
    "items", "additionalItems", "additionalProperties", "unevaluatedItems", "unevaluatedProperties",
    "contains", "propertyNames", "not", "if", "then", "else", "anyOf", "oneOf", "allOf", "prefixItems",
})


def _normalize_type_array(value: list, out: dict) -> None:
    """Normalize a ``type: [...]`` array into *out* (llama.cpp and Gemini-via-OpenAI reject arrays).
    Per AI-SDK: one non-null type → ``type: X`` (+ ``nullable`` if ``null`` present); several →
    ``anyOf`` of single-type schemas so EVERY branch survives; none → ``null``/object fallback."""
    has_null = "null" in value
    non_null = [t for t in value if isinstance(t, str) and t != "null"]
    if not non_null:
        out["type"] = "null" if has_null else "object"
        return
    if len(non_null) == 1:
        out["type"] = non_null[0]
    else:
        out["anyOf"] = [{"type": t} for t in non_null]
    if has_null:
        out.setdefault("nullable", True)


normalize_type_array = _normalize_type_array


# JSON-Schema keywords whose values ARE schemas, collections of schemas, or
# maps of name -> schema. ``convert_tuple_items_to_prefix_items`` recurses only
# through these; everything else is instance data and is passed through.
_SUBSCHEMA_KEYS = frozenset({
    "additionalItems", "additionalProperties", "contains", "propertyNames",
    "not", "if", "then", "else", "unevaluatedItems", "unevaluatedProperties",
    "contentSchema",
})
_SUBSCHEMA_LIST_KEYS = frozenset({"allOf", "anyOf", "oneOf", "prefixItems"})
_SUBSCHEMA_MAP_KEYS = frozenset({
    "properties", "patternProperties", "dependentSchemas", "$defs", "definitions",
})


def convert_tuple_items_to_prefix_items(schema: Any) -> Any:
    """Convert draft-07 tuple-form array schemas to draft 2020-12 ``prefixItems``.

    Anthropic's tool-schema validator (direct, or behind OpenRouter) and Moonshot's both reject
    the draft-07 positional form ``items: [schemaA, schemaB]`` (Anthropic: ``input_schema: JSON
    schema is invalid. It must match JSON Schema draft 2020-12``; Moonshot: ``items must be an
    object``) while accepting the equivalent ``prefixItems`` spelling, as do OpenAI and Gemini
    (all verified against the live APIs). At every node this performs the
    exact keyword translation defined by the 2020-12 spec:

      * list-valued ``items`` -> ``prefixItems`` (same sub-schemas, same order)
      * an EMPTY ``items: []`` is dropped rather than translated: it asserts no
        positional constraint, and 2020-12 requires ``prefixItems`` to be a
        non-empty array, so emitting ``prefixItems: []`` would itself be invalid
      * a sibling draft-07 ``additionalItems`` -> ``items`` (its 2020-12 name)
      * if a hand-authored ``prefixItems`` is already present, the redundant
        tuple ``items`` is dropped instead of clobbering it

    Single-schema ``items`` (a dict) and every non-array construct are left
    untouched, so already-valid schemas are never altered.

    Recursion is restricted to schema-valued keywords. Annotation keywords
    such as ``default``, ``const``, ``enum`` and ``examples`` hold literal
    instance data, so a nested ``items`` key inside one is a value rather than
    a schema and is preserved verbatim — rewriting it would silently change a
    tool's default instead of fixing its schema.
    """
    if isinstance(schema, list):
        return [convert_tuple_items_to_prefix_items(item) for item in schema]
    if not isinstance(schema, dict):
        return schema
    out: dict = {}
    tuple_items = isinstance(schema.get("items"), list)
    for key, value in schema.items():
        if key == "items" and tuple_items:
            if "prefixItems" not in schema and value:
                out["prefixItems"] = [convert_tuple_items_to_prefix_items(v) for v in value]
            # An EMPTY tuple ``items: []`` carries no positional constraint, and
            # ``prefixItems`` MUST be a non-empty array, so the keyword is simply
            # dropped rather than emitted empty. A redundant tuple ``items``
            # alongside a hand-authored ``prefixItems`` is dropped for its own
            # reason: not clobbering the hand-authored value.
        elif key == "additionalItems" and tuple_items:
            out["items"] = convert_tuple_items_to_prefix_items(value)
        elif key == "items" or key in _SUBSCHEMA_KEYS:
            out[key] = convert_tuple_items_to_prefix_items(value)
        elif key in _SUBSCHEMA_LIST_KEYS and isinstance(value, list):
            out[key] = [convert_tuple_items_to_prefix_items(v) for v in value]
        elif key in _SUBSCHEMA_MAP_KEYS and isinstance(value, dict):
            out[key] = {
                k: convert_tuple_items_to_prefix_items(v) for k, v in value.items()
            }
        else:
            # Not a schema-valued keyword. Annotation keywords (``default``,
            # ``const``, ``enum``, ``examples``) hold literal instance data, so
            # an ``items`` key inside one is a value, not a schema — rewriting
            # it would corrupt the tool's data. Unknown/vendor keywords are
            # passed through for the same reason. Mirrors the annotation
            # pass-through in ``_sanitize_node`` below.
            out[key] = copy.deepcopy(value) if isinstance(value, (list, dict)) else value
    return out


def _sanitize_node(node: Any, path: str) -> Any:
    """Recursively sanitize a JSON-Schema fragment: bare-string schemas → ``{"type": <value>}``
    (unknown strings → permissive object); object nodes gain ``properties: {}``; ``type`` arrays
    are normalized; property keys are renamed to the provider-safe pattern and ``required``
    follows, with entries missing from ``properties`` pruned.

    - Normalizes ``type: [X, "null"]`` arrays to single ``type: X`` (keeping ``nullable: true`` as a hint),
    and multi-type arrays like ``["number", "string"]`` to an ``anyOf`` of single-type schemas so no branch
    is dropped (ported from anomalyco/opencode#31877). - Recurses into ``properties``, ``items``,
    ``additionalProperties``, ``anyOf``, ``oneOf``, ``allOf``, and ``$defs`` / ``definitions``.
    """
    if isinstance(node, str):
        if node in _BARE_TYPE_NAMES:
            logger.debug("schema_sanitizer[%s]: replacing bare-string schema %r with {'type': %r}",
                         path, node, node)
            return _empty_object() if node == "object" else {"type": node}
        logger.debug("schema_sanitizer[%s]: replacing non-schema string %r "
                     "with empty object schema", path, node)
        return _empty_object()
    if isinstance(node, list):
        return [_sanitize_node(item, f"{path}[{i}]") for i, item in enumerate(node)]
    if not isinstance(node, dict):
        return node
    # Renames computed up front so ``required`` remaps even when it precedes ``properties``.
    props_in = node.get("properties")
    prop_renames = (_rename_property_keys(props_in, f"{path}.properties")
                    if isinstance(props_in, dict) else {})
    out: dict = {}
    for key, value in node.items():
        # JSON Schema ``type`` arrays (e.g. ``["number", "string"]``, common in MCP tool schemas) are
        # rejected by several tool-call backends: * llama.cpp's grammar generator only accepts a singular
        # string type. * Gemini (including OpenAI-compatible gateways proxying to
        # Gemini) rejects the array form outright — plain @ai-sdk/google rewrites it, but the
        # OpenAI-compatible path forwards it verbatim and the backend 400s. Normalize per the SDK's
        # behavior: * single non-null type → ``type: X`` (+ ``nullable: true`` if the array also contained
        # "null"). No data lost. * multiple non-null types → ``anyOf`` of single-type schemas, so EVERY
        # branch survives instead of silently dropping all but the first. ``null`` is lifted into
        # ``nullable: true``. * all-null / empty → ``type: "null"`` (or object fallback). Ported from
        # anomalyco/opencode#31877.
        if key == "type" and isinstance(value, list):
            _normalize_type_array(value, out)
        elif key in _SCHEMA_MAP_KEYS and isinstance(value, dict):
            renames = prop_renames if key == "properties" else {}
            out[key] = {
                renames.get(k, k): _sanitize_node(v, f"{path}.{key}.{renames.get(k, k)}")
                for k, v in value.items()}
        elif key == "dependencies" and isinstance(value, dict):
            out[key] = {k: _sanitize_node(v, f"{path}.{key}.{k}") if isinstance(v, dict)
                        else copy.deepcopy(v) for k, v in value.items()}
        elif key in {"items", "additionalProperties"}:
            # Bool ``additionalProperties`` is valid; bool ``items`` is non-standard but preserved.
            out[key] = value if isinstance(value, bool) else _sanitize_node(value, f"{path}.{key}")
        elif key in _NON_SCHEMA_LIST_KEYS:
            if key == "required" and isinstance(value, bool):
                continue  # Legacy property flags are lifted by the parent below.
            if key == "required" and prop_renames and isinstance(value, list):
                out[key] = [prop_renames.get(r, r) if isinstance(r, str) else r for r in value]
            else:
                out[key] = copy.deepcopy(value) if isinstance(value, (list, dict)) else value
        elif key in _SCHEMA_CHILD_KEYS:
            out[key] = _sanitize_node(value, f"{path}.{key}")
        else:
            # Defaults, consts and extension metadata are literal data, not schemas.
            out[key] = copy.deepcopy(value)
    if isinstance(props_in, dict):
        lifted = [prop_renames.get(k, k) for k, v in props_in.items()
                  if isinstance(v, dict) and v.get("required") is True]
        if lifted:
            required = out.get("required", [])
            required = required if isinstance(required, list) else []
            out["required"] = required + [key for key in lifted if key not in required]
    if out.get("type") == "object":
        if not isinstance(out.get("properties"), dict):
            out["properties"] = {}
        # Always emit a list: ``required: []`` is valid everywhere, while a missing or
        # non-list key reads as ``null`` on strict OpenAI-compatible proxies (#56123).
        required = out.get("required")
        out["required"] = ([r for r in required if isinstance(r, str) and r in out["properties"]]
                           if isinstance(required, list) else [])
    return out


# ---- Reactive strips — only invoked after a backend rejects a schema ----
_STRIP_ON_RECOVERY_KEYS = frozenset({"pattern", "format"})


def _schema_nodes(node: Any):
    """Pre-order walk over schema positions only (yielded before their children, so they may be
    mutated). Map entries (``properties``, ``$defs``...) are property names, never keywords, so a
    property literally named ``format`` or ``pattern`` is a child to visit, not a key to strip."""
    if isinstance(node, list):
        for item in node:
            yield from _schema_nodes(item)
        return
    if not isinstance(node, dict):
        return
    yield node
    for key, value in list(node.items()):
        if (key in _SCHEMA_MAP_KEYS or key == "dependencies") and isinstance(value, dict):
            for child in list(value.values()):
                yield from _schema_nodes(child)
        elif key in _SCHEMA_CHILD_KEYS:
            yield from _schema_nodes(value)


def _reactive_strip(
    tools: list[dict], strip_node: Callable[[dict], int], log_msg: str) -> tuple[list[dict], int]:
    """Apply *strip_node* (-> keywords removed) to every schema node of each tool's parameters, in
    place; OpenAI (``{"function": {"parameters"}}``) and Responses (``{"parameters"}``) formats."""
    stripped = 0
    for tool in tools or ():
        if not isinstance(tool, dict):
            continue
        fn = tool.get("function")
        params = fn.get("parameters") if isinstance(fn, dict) else None
        params = params if isinstance(params, dict) else tool.get("parameters")
        if isinstance(params, dict):
            stripped += sum(strip_node(node) for node in _schema_nodes(params))
    if stripped:
        logger.info(log_msg, stripped)
    return tools, stripped


def strip_pattern_and_format(tools: list[dict]) -> tuple[list[dict], int]:
    """Strip ``pattern``/``format`` in place — reactive, only after llama.cpp's grammar converter
    rejected a schema (its regex engine is a small ECMAScript subset); cloud providers use these as
    prompting hints. Schema positions only, so a property *named* ``pattern`` stays."""
    def _strip(node: dict) -> int:
        hits = [k for k in node if k in _STRIP_ON_RECOVERY_KEYS]
        for k in hits:
            del node[k]
        return len(hits)
    return _reactive_strip(
        tools, _strip,
        "schema_sanitizer: stripped %d pattern/format keyword(s) from "
        "tool schemas (llama.cpp grammar-parse recovery)")


def strip_slash_enum(tools: list[dict]) -> tuple[list[dict], int]:
    """Strip ``enum`` keywords whose string values contain ``/``, in place: xAI's grammar compiler
    rejects them (HTTP 400 before any token) — typically MCP enums of HuggingFace model IDs."""
    def _strip(node: dict) -> int:
        enum_val = node.get("enum")
        if isinstance(enum_val, list) and any(isinstance(v, str) and "/" in v for v in enum_val):
            del node["enum"]
            return 1
        return 0
    return _reactive_strip(
        tools, _strip,
        "schema_sanitizer: stripped %d enum keyword(s) containing '/' "
        "from tool schemas (xAI Responses grammar-compile recovery)")


def _required_edges(node: dict, root: dict):
    """Yield ``(child, is_ref)`` for each link of *node* that Gemini counts as required in a ``$ref`` loop: the
    ``$ref`` itself, a required property, a combinator branch, ``additionalProperties``, non-empty ``items``.
    Optional properties and arrays that may be empty end a loop."""
    target = _local_ref_target(node, root)
    if target is not None:
        yield target, True
    required, min_items = node.get("required"), node.get("minItems")
    for key, value in node.items():
        if key == "properties" and isinstance(value, dict):
            children = [child for name, child in value.items() if isinstance(required, list) and name in required]
        elif key in ("patternProperties", "dependentSchemas", "dependencies") and isinstance(value, dict):
            children = list(value.values())
        elif key in _SCHEMA_CHILD_KEYS and (key != "items" or (isinstance(min_items, (int, float)) and min_items > 0)):
            children = value if isinstance(value, list) else [value]
        else:
            continue
        for child in children:
            if isinstance(child, dict):
                yield child, False


def _nullable(node: dict) -> bool:
    """A schema node whose own ``type`` admits null ends a loop (live: ``type: X, nullable: true`` and
    ``type: [X, "null"]`` pass); Gemini does NOT count a null ``anyOf`` branch or ``nullable`` beside
    a ``$ref``, so those stay required."""
    kind = node.get("type")
    if "$ref" in node or kind is None:
        return False
    return node.get("nullable") is True or kind == "null" or (isinstance(kind, list) and "null" in kind)


def _required_loop_ref(root: dict) -> dict | None:
    """The ``$ref`` node closing a required-only loop anywhere in *root*, or None. Nodes are followed by the
    place a ``$ref`` resolves to, so a loop through ``#/properties/x`` or a nested ``$defs`` is found too."""
    done: set[int] = set()
    for start in _schema_nodes(root):
        path = [(start, False, _required_edges(start, root))]  # (node, reached by $ref, links left)
        open_ids = {id(start)}
        if id(start) in done or _nullable(start):
            continue
        while path:
            node, _, links = path[-1]
            child, is_ref = next(links, (None, False))
            if child is None:
                done.add(id(node))
                open_ids.discard(id(node))
                path.pop()
            elif id(child) in open_ids:
                if is_ref:
                    return node
                # Closed by a plain nesting link: cut the last $ref followed on the way round.
                return next(path[i - 1][0] for i in range(len(path) - 1, 0, -1) if path[i][1])
            elif id(child) not in done and not _nullable(child):
                open_ids.add(id(child))
                path.append((child, is_ref, _required_edges(child, root)))
    return None


def cut_required_ref_loops(tools: list[dict]) -> list[dict]:
    """Gemini rejects the WHOLE request (HTTP 400 "ref loops are only supported if they include
    optional or nullable property values, or a potentially-zero-length array items") when one tool
    schema has a ``$ref`` cycle through required fields only, e.g. a JSON-value type
    ``anyOf: [string, {$ref: self}]``. Cut each such loop's closing ``$ref`` to ``{}`` (any value).
    Tools without a required loop come back as the same objects, so the request bytes and the
    prompt-cache prefix are unchanged."""
    out = tools
    for i, tool in enumerate(tools or ()):
        fn = tool.get("function") if isinstance(tool, dict) else None
        if not isinstance(fn, dict):
            continue
        params = fn.get("parameters")
        if not isinstance(params, dict) or _required_loop_ref(params) is None:
            continue
        fixed = json.loads(json.dumps(params))  # a tree copy: no two places share a node that is cut below
        while (closing := _required_loop_ref(fixed)) is not None:
            logger.debug("schema_sanitizer: cut required $ref loop at %s", closing["$ref"])
            del closing["$ref"]  # only the link: a definition nested beside it may be another parameter's target
        if out is tools:
            out = list(tools)
        out[i] = {**tool, "function": {**fn, "parameters": fixed}}
    return out
