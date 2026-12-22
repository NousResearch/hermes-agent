"""Tool effect policy and replay-only notices for incomplete durable batches."""
import json
import logging
import re
from collections import Counter

logger = logging.getLogger(__name__)

TOOL_SEARCH_NAME = "tool_search"
TOOL_DESCRIBE_NAME = "tool_describe"
TOOL_CALL_NAME = "tool_call"
BRIDGE_TOOL_NAMES = frozenset({TOOL_SEARCH_NAME, TOOL_DESCRIBE_NAME, TOOL_CALL_NAME})
# Legacy tool-name aliases accepted at every dispatch seam (single owner shared with tools/calls.py).
LEGACY_TOOL_ALIASES: dict[str, str] = {
    "todo": "todo_list", "cronjob": "cronjob_manage", "process": "process_manage",
    "tour": "gui_tour", "tip": "show_tip",
}


# Tools whose interrupted/dangling execution is safe to discard because they
# cannot mutate either external state or Hermes session state. Unknown/plugin/
# MCP tools stay effect-capable by default.
NO_EFFECT_TOOL_NAMES = frozenset({
    "read_file", "search_files", "session_search", "skill_view", "skills_list",
    "web_extract", "web_search", "vision_analyze", "browser_snapshot",
    "browser_get_images", "browser_console", "read_terminal", "read_window_below",
    "kanban_show", "kanban_list", "kanban_attachments",
})


def tool_may_have_side_effect(tool_name: str) -> bool:
    return tool_name not in NO_EFFECT_TOOL_NAMES


DANGLING_NOTICES = (
    "[Orphan recovery: this tool may have executed before Hermes stopped; its effect is UNKNOWN. Inspect current state before retrying.]",
    "[Orphan recovery: this read-only tool did not complete and had no effect.]",
)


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


def _balanced_args_span(raw: str) -> tuple[int, int] | None:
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


def _prefix_name(raw: str) -> str | None:
    """The entry's own "name" written ahead of "arguments", if any (prefix already anchored)."""
    m = _REPAIR_PREFIX_RE.match(raw)
    return m.group(1).strip() if m and m.group(1) is not None else None


def _parse_args_slice(raw: str, span: tuple[int, int]) -> dict | None:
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
    raw_calls: str, outer_args: dict
) -> list[dict] | None:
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
    raw_calls: str, outer_args: dict
) -> list[dict] | None:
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


def normalize_tool_call_entries(args: dict) -> tuple[list[dict], str | None]:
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

    entries: list[dict] = []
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


def _call_name(tc) -> str | None:
    from session_rules.turns import _tc_field

    name = _tc_field(_tc_field(tc, "function"), "name")
    return name if isinstance(name, str) and name else None


def _bridged_target_names(tc) -> tuple[str, ...]:
    """Return normalized underlying tool names for a bridged ``tool_call`` invocation."""
    from session_rules.turns import _tc_field

    if _call_name(tc) != TOOL_CALL_NAME:
        return ()
    raw_args = _tc_field(_tc_field(tc, "function"), "arguments")
    args = raw_args
    if isinstance(raw_args, str) and raw_args.strip():
        try:
            args = json.loads(raw_args, strict=False)
        except (ValueError, TypeError):
            return ()
    if not isinstance(args, dict):
        return ()
    entries, err = normalize_tool_call_entries(args)
    if err is not None or not entries:
        return ()
    return tuple(entry["name"] for entry in entries)


def _call_names(tc) -> frozenset[str]:
    """Return all legitimate result tool names for *tc*, including bridged targets and legacy aliases."""
    name = _call_name(tc)
    if not name:
        return frozenset()
    raw = (name, *_bridged_target_names(tc))
    expanded = set(raw)
    for n in raw:
        canon = LEGACY_TOOL_ALIASES.get(n)
        if canon:
            expanded.add(canon)
    return frozenset(expanded)


def _row_tool_name(row) -> str | None:
    name = row.get("tool_name") or row.get("name")
    return name if isinstance(name, str) and name else None


def _matching_call_indices(
    row, call_variant_sets, call_uids=None, *, call_primary_ids=None, call_names=None,
):
    """Return matching call indices for *row* using conjunctive identifier, UID, and name rules.

    1. Identifier eligibility: when a receipt overlaps multiple calls, require full variant
       containment (``variants <= cvs``) so cross-call composites (``call_a|fc_b``) are rejected
       while valid composites (``same|fc_r``) isolate their call; if multiple contained calls
       remain on an external receipt, require identical primary provider IDs so shared secondary
       aliases (``fc_b`` across ``call_a``/``call_b``) stay rejected regardless of UID or name.
    2. Conjunctive occurrence UID consistency: if the receipt carries a durable UID and any
       candidate carries one, retain only matching-UID candidates.
    3. Conjunctive tool-name consistency: if both the receipt and a candidate carry an explicit
       tool name, they must agree (so an inferred UID never turns a read receipt into a write).
    """
    from session_rules.turns import TOOL_CALL_UID, tool_result_id_variants

    raw_id = row.get("tool_call_id")
    variants = tool_result_id_variants(raw_id)
    if not variants:
        return []
    hits = [i for i, cvs in enumerate(call_variant_sets) if variants & cvs]
    if not hits:
        return []
    if isinstance(raw_id, str) and "|" in raw_id:
        parts = [part.strip() for part in raw_id.split("|")]
        if len(parts) != 2 or not parts[0] or not parts[1] or parts[0] == parts[1]:
            return []
        left, right = parts
        if call_primary_ids is not None:
            hits = [
                i for i in hits
                if (
                    call_primary_ids[i] == left
                    and (
                        right in call_variant_sets[i]
                        or (
                            len(call_variant_sets[i]) == 1
                            and not any(right in cvs for j, cvs in enumerate(call_variant_sets) if j != i)
                        )
                    )
                )
            ]
        else:
            hits = [i for i in hits if {left, right} <= call_variant_sets[i]]
        if not hits:
            return []
    if (
        len(hits) > 1
        and not is_projected_orphan(row)
        and call_primary_ids is not None
        and len({call_primary_ids[i] for i in hits}) > 1
    ):
        return []
    res_uid = row.get(TOOL_CALL_UID)
    if isinstance(res_uid, str) and res_uid and call_uids is not None and any(call_uids[i] is not None for i in hits):
        hits = [i for i in hits if call_uids[i] == res_uid]
    elif is_projected_orphan(row) and call_uids is not None:
        uidless_hits = [i for i in hits if call_uids[i] is None]
        if uidless_hits:
            hits = uidless_hits
    res_name = _row_tool_name(row)
    if res_name and call_names is not None:
        canon_res = LEGACY_TOOL_ALIASES.get(res_name, res_name)
        hits = [i for i in hits if not call_names[i] or res_name in call_names[i] or canon_res in call_names[i]]
    if len(hits) > 1 and is_projected_orphan(row):
        exact = [i for i in hits if call_variant_sets[i] == variants]
        if exact:
            hits = exact
    return hits


def tool_run_end(messages, start: int) -> int:
    """Index just past the contiguous ``role == "tool"`` run starting at *start*."""
    end = start
    while end < len(messages):
        row = messages[end]
        if not isinstance(row, dict) or row.get("role") != "tool":
            break
        end += 1
    return end


def trailing_tool_run_start(messages) -> int:
    """Index of the first row in the trailing contiguous ``role == "tool"`` run."""
    start = len(messages or ())
    while start > 0 and isinstance(messages[start - 1], dict) and messages[start - 1].get("role") == "tool":
        start -= 1
    return start


def _real_owned_indices(run, call_variant_sets, call_uids, call_primary_ids, call_names) -> set[int]:
    """Return group indices owned by a real (non-projected) receipt in contiguous tool run *run*."""
    owned: set[int] = set()
    for row in run:
        if not is_projected_orphan(row):
            r_hits = _matching_call_indices(
                row, call_variant_sets, call_uids,
                call_primary_ids=call_primary_ids, call_names=call_names,
            )
            if accepted_call_hits(row, r_hits, call_variant_sets, call_uids, call_names=call_names):
                owned.update(r_hits)
    return owned


def _assign_projected_rows(
    rows, call_variant_sets, call_uids, call_primary_ids, call_names, real_owned: set[int],
) -> dict[int, int]:
    """Compute a deterministic maximum 1-to-1 assignment from projected tool rows to eligible groups.

    Uniquely constrained notices are matched first, then augmenting paths resolve arbitrary overlaps
    so every pass (stray drop, answered check, ordering, wire aliasing) agrees on exact ownership.
    """
    adj: dict[int, list[int]] = {}
    for r_idx, row in enumerate(rows):
        if not is_projected_orphan(row):
            continue
        hits = [
            c for c in _matching_call_indices(
                row, call_variant_sets, call_uids,
                call_primary_ids=call_primary_ids, call_names=call_names,
            )
            if c not in real_owned
        ]
        if accepted_call_hits(row, hits, call_variant_sets, call_uids, call_names=call_names):
            adj[r_idx] = hits
    match_call: dict[int, int] = {}

    def _augment(r_idx: int, seen: set[int]) -> bool:
        for c in adj[r_idx]:
            if c in seen:
                continue
            seen.add(c)
            if c not in match_call or _augment(match_call[c], seen):
                match_call[c] = r_idx
                return True
        return False

    for r_idx in sorted(adj, key=lambda idx: (len(adj[idx]), idx)):
        _augment(r_idx, set())
    return {r_idx: c for c, r_idx in match_call.items()}


def _run_ownership(calls, call_uids, run):
    """Build canonical ownership groups ``(variants, uid, names)`` and resolve real/projected ownership.

    Shared by ``answered_call_indices``, ``ordered_results``, ``drop_stray_tool_results``, and
    ``alias_duplicate_occurrence_wire_ids`` so every pass operates on the exact same vertices.
    """
    from session_rules.turns import coalesce_tool_call_id, tool_call_id_variants

    group_variants: list[frozenset[str]] = []
    group_uids: list[str | None] = []
    group_primary_ids: list[str] = []
    group_names: list[frozenset[str]] = []
    group_members: list[list[int]] = []
    group_by_key: dict[tuple[str | None, frozenset[str], str | None, frozenset[str]], int] = {}
    for idx, tc in enumerate(calls):
        variants = tool_call_id_variants(tc)
        if not variants:
            continue
        pid = coalesce_tool_call_id(tc)
        uid = call_uids[idx] if call_uids is not None else None
        names = _call_names(tc)
        key = (pid, variants, uid, names)
        g_idx = group_by_key.get(key)
        if g_idx is None:
            g_idx = len(group_variants)
            group_by_key[key] = g_idx
            group_variants.append(variants)
            group_uids.append(uid)
            group_primary_ids.append(pid)
            group_names.append(names)
            group_members.append([idx])
        else:
            group_members[g_idx].append(idx)
    real_owned = (
        _real_owned_indices(run, group_variants, group_uids, group_primary_ids, group_names)
        if group_variants else set()
    )
    proj_assign = (
        _assign_projected_rows(run, group_variants, group_uids, group_primary_ids, group_names, real_owned)
        if group_variants else {}
    )
    return group_variants, group_uids, group_primary_ids, group_names, group_members, real_owned, proj_assign


def accepted_call_hits(row, hits, call_variant_sets, call_uids=None, *, call_names=None) -> bool:
    """Return True when *hits* from ``_matching_call_indices`` unambiguously own *row*."""
    if not hits:
        return False
    if len(hits) == 1:
        return True
    if not is_projected_orphan(row) and call_names is not None:
        has_uid = call_uids is not None and any(call_uids[i] is not None for i in hits)
        has_durable_side_effect = bool(row.get("_db_persisted")) and any(
            tool_may_have_side_effect(n) for i in hits for n in call_names[i]
        )
        if (has_uid or has_durable_side_effect) and len({call_names[i] for i in hits}) > 1:
            return False
    if len({(call_variant_sets[i], call_uids[i] if call_uids is not None else None) for i in hits}) == 1:
        return True
    return (
        is_projected_orphan(row) and call_uids is not None
        and len({call_uids[i] for i in hits}) == 1 and call_uids[hits[0]] is not None
    )


def _ordered_pair_owners(
    g_pids: list[str],
    g_vars: list[frozenset[str]],
    g_uids: list[str | None],
    g_names: list[frozenset[str]],
) -> tuple[Counter[tuple[str, str]], Counter[tuple[str, str, str | None, frozenset[str]]]]:
    bare = Counter(
        (g_pids[j], v) for j in range(len(g_vars))
        for v in g_vars[j] if g_pids[j] and v != g_pids[j] and "|" not in v
    )
    typed = Counter(
        (g_pids[j], v, g_uids[j], g_names[j]) for j in range(len(g_vars))
        for v in g_vars[j] if g_pids[j] and v != g_pids[j] and "|" not in v
    )
    return bare, typed


def _unique_pair_secondary(
    pid: str,
    variants: frozenset[str],
    uid: str | None,
    names: frozenset[str],
    pair_owners: Counter[tuple[str, str]],
    typed_pair_owners: Counter[tuple[str, str, str | None, frozenset[str]]],
) -> tuple[str | None, bool]:
    secs = [v for v in sorted(variants) if pid and v != pid and "|" not in v]
    bare_sec = next((v for v in secs if pair_owners[(pid, v)] == 1), None)
    if bare_sec is not None:
        return bare_sec, False
    typed_sec = next((v for v in secs if names and typed_pair_owners[(pid, v, uid, names)] == 1), None)
    return typed_sec, (typed_sec is not None)


def partial_batch_results(calls, *, call_uids=None, answered_indices):
    """Only project missing actions with a unique pairing key or durable occurrence UID group."""
    from session_rules.turns import TOOL_CALL_UID, _DB_PERSISTED_MARKER

    g_vars, g_uids, g_pids, g_names, group_members, _, _ = _run_ownership(calls, call_uids, ())
    owners = Counter(v for vs in g_vars for v in vs)
    primary_owners = Counter(p for p in g_pids if p)
    pair_owners, typed_pair_owners = _ordered_pair_owners(g_pids, g_vars, g_uids, g_names)
    group_target_owners: dict[tuple[str, str | None], Counter[str]] = {}
    for g_idx, members in enumerate(group_members):
        rep = calls[members[0]]
        gkey = (g_pids[g_idx], g_uids[g_idx] if isinstance(g_uids[g_idx], str) and g_uids[g_idx] else None)
        group_target_owners.setdefault(gkey, Counter()).update(_bridged_target_names(rep))
    emitted: set[tuple[str, str | None, str | None, frozenset[str]]] = set()
    for g_idx, members in enumerate(group_members):
        if any(m in answered_indices for m in members):
            continue
        call = calls[members[0]]
        key = g_pids[g_idx]
        uid = g_uids[g_idx]
        has_uid = isinstance(uid, str) and bool(uid)
        name = _call_name(call)
        unique_vars = sorted(v for v in g_vars[g_idx] if owners[v] == 1)
        bare_group_count = sum(
            1 for j in range(len(g_vars))
            if key in g_vars[j]
            and g_uids[j] == uid
            and (not g_names[g_idx] or not g_names[j] or g_names[j] == g_names[g_idx])
            and not any(owners[v] == 1 for v in g_vars[j])
            and _unique_pair_secondary(
                g_pids[j], g_vars[j], g_uids[j], g_names[j], pair_owners, typed_pair_owners,
            )[0] is None
        )
        unique_uid_name = bool(g_names[g_idx]) and sum(
            1 for j in range(len(g_vars))
            if key in g_vars[j] and g_uids[j] == uid and g_names[j] == g_names[g_idx]
        ) == 1
        lone_uidless = (not has_uid) and sum(
            1 for j in range(len(g_vars))
            if key in g_vars[j] and not (isinstance(g_uids[j], str) and g_uids[j])
        ) == 1
        unique_primary = bool(key) and primary_owners[key] == 1
        unique_pair_sec, _ = _unique_pair_secondary(
            key, g_vars[g_idx], uid, g_names[g_idx], pair_owners, typed_pair_owners,
        )
        unique_owner = (
            owners[key] == 1 or has_uid or bool(unique_vars) or unique_primary or bool(unique_pair_sec)
            or bare_group_count == 1 or unique_uid_name or lone_uidless
        )
        notice_id = key
        if key and owners[key] > 1:
            comp = next((v for v in unique_vars if "|" in v), None)
            if comp:
                notice_id = comp
            elif unique_vars:
                notice_id = f"{key}|{unique_vars[0]}"
            elif unique_pair_sec:
                notice_id = f"{key}|{unique_pair_sec}"
            elif unique_primary:
                sec = next((v for v in sorted(g_vars[g_idx]) if v != key and "|" not in v), None)
                if sec:
                    notice_id = f"{key}|{sec}"
        targets = _bridged_target_names(call)
        g_targets = group_target_owners.get((key, uid if has_uid else None), Counter())
        notice_tool_name = next((t for t in targets if g_targets[t] == 1), targets[0]) if targets else name
        cnames = g_names[g_idx]
        dedupe_key = (notice_id, uid if has_uid else None, notice_tool_name, cnames)
        if not notice_id or not unique_owner or dedupe_key in emitted:
            continue
        if name and tool_may_have_side_effect(name):
            emitted.add(dedupe_key)
            notice = {
                "role": "tool", "tool_call_id": notice_id, "tool_name": notice_tool_name,
                "content": DANGLING_NOTICES[0], "effect_disposition": "unknown",
                _DB_PERSISTED_MARKER: True, "_projected_orphan": True,
            }
            if has_uid:
                notice[TOOL_CALL_UID] = uid
            yield notice


def answered_call_indices(messages, start, calls, call_uids=None):
    """Return the set of call indices answered in the contiguous tool run at *start*."""
    end = tool_run_end(messages, start)
    _, _, _, _, group_members, real_owned, proj_assign = _run_ownership(calls, call_uids, messages[start:end])
    matched_groups = real_owned | set(proj_assign.values())
    return {idx for g in matched_groups for idx in group_members[g]}, end - start


def ordered_results(calls, results, *, call_uids=None):
    """Interleave replay notices with the original receipt objects in emission order."""
    g_vars, g_uids, g_pids, g_names, group_members, _, proj_assign = _run_ownership(calls, call_uids, results)

    def position(item):
        r_idx, row = item
        if is_projected_orphan(row):
            g_idx = proj_assign.get(r_idx)
            return group_members[g_idx][0] if g_idx is not None else len(calls)
        hits = _matching_call_indices(
            row, g_vars, g_uids, call_primary_ids=g_pids, call_names=g_names,
        )
        return (
            group_members[hits[0]][0]
            if accepted_call_hits(row, hits, g_vars, g_uids, call_names=g_names)
            else len(calls)
        )

    return [row for _, row in sorted(enumerate(results), key=position)]


PROVISIONAL_FINISH_REASONS = frozenset({"verification_required", "verify_hook_continue"})


def is_projected_orphan(msg) -> bool:
    """True when *msg* is a replay-only synthetic orphan-recovery notice."""
    return isinstance(msg, dict) and bool(msg.get("_projected_orphan"))


def without_projected_orphans(messages):
    """Strip replay-only synthetic orphan notices before durable transcript writes."""
    return [m for m in messages if not is_projected_orphan(m)]


def trailing_tool_run_has_receipt(messages) -> bool:
    """True when the trailing contiguous tool run contains at least one real (non-projected) receipt."""
    start = trailing_tool_run_start(messages)
    return any(not is_projected_orphan(msg) for msg in (messages or ())[start:])


def _batch_span(
    messages: list[dict], start: int, *, merge_run: bool, marker: str, is_codex_interim,
) -> tuple[int, list, list]:
    """Return ``(run_end, calls, call_uids)`` for the durable assistant at *start* (or its mergeable run).

    Mirrors ``_merge_consecutive_assistants``: ``head_finish`` stays the surviving head's finish
    reason across unions and updates only when a provisional head is superseded.
    """
    from session_rules.turns import TOOL_CALL_UIDS, ordered_tool_call_uids

    head_finish = messages[start].get("finish_reason")
    calls = list(messages[start].get("tool_calls") or ())
    call_uids = ordered_tool_call_uids(calls, messages[start].get(TOOL_CALL_UIDS))
    run_end = start
    if not merge_run or is_codex_interim(messages[start]):
        return run_end, calls, call_uids
    n = len(messages)
    while run_end + 1 < n:
        nxt = messages[run_end + 1]
        if not (isinstance(nxt, dict) and nxt.get("role") == "assistant"
                and nxt.get(marker) and not is_codex_interim(nxt)):
            break
        nxt_calls = list(nxt.get("tool_calls") or ())
        nxt_uids = ordered_tool_call_uids(nxt_calls, nxt.get(TOOL_CALL_UIDS))
        if head_finish in PROVISIONAL_FINISH_REASONS:
            calls = nxt_calls
            call_uids = nxt_uids
            head_finish = nxt.get("finish_reason")
        elif nxt_calls:
            calls.extend(nxt_calls)
            call_uids.extend(nxt_uids)
        run_end += 1
    return run_end, calls, call_uids


def project_partial_batches(messages: list[dict], *, include_empty: bool = False) -> tuple[list[dict], int]:
    """Check each durable assistant batch before an assistant fold invalidates its persistence stamp.

    When ``include_empty`` is True (store-read replay only), contiguous mergeable durable assistant
    runs are evaluated together and durable batches with zero matching receipts (including when
    followed only by unrelated stray tool rows) also project UNKNOWN notices for side-effecting
    calls so ``prune_unanswered_tool_calls`` cannot erase a crash-after-dispatch call.
    """
    from session_rules.turns import (
        _DB_PERSISTED_MARKER, _is_codex_interim, tool_call_id_variants, tool_result_id_variants,
    )

    projected = []
    repairs = 0
    cursor = 0
    i = 0
    n = len(messages)
    while i < n:
        msg = messages[i]
        if not (isinstance(msg, dict) and msg.get("role") == "assistant" and msg.get(_DB_PERSISTED_MARKER)
                and (include_empty or msg.get("tool_calls"))):
            i += 1
            continue
        run_end, calls, call_uids = _batch_span(
            messages, i, merge_run=True, marker=_DB_PERSISTED_MARKER, is_codex_interim=_is_codex_interim,
        )
        i = run_end + 1
        if not calls:
            continue
        answered_idx, count = answered_call_indices(messages, run_end + 1, calls, call_uids)
        if (count == 0 and not include_empty) or len(answered_idx) == len(calls):
            continue
        results = messages[run_end + 1:run_end + 1 + count]
        if count > 0 and not include_empty:
            # A stray or live result is not evidence this batch was partially recorded.
            keys = set().union(*(tool_call_id_variants(call) for call in calls))
            if not any(row.get(_DB_PERSISTED_MARKER) and keys & tool_result_id_variants(row.get("tool_call_id"))
                       for row in results):
                continue
        pending = list(partial_batch_results(
            calls, call_uids=call_uids, answered_indices=answered_idx,
        ))
        if pending:
            repairs += len(pending)
            projected.extend(messages[cursor:run_end + 1])
            projected.extend(ordered_results(calls, [*pending, *results], call_uids=call_uids))
            cursor = run_end + 1 + count
    if not repairs:
        return messages, 0
    projected.extend(messages[cursor:])
    return projected, repairs


def project_store_read_batches(messages: list[dict]) -> tuple[list[dict], int]:
    """Store-read repair pass: project UNKNOWN notices even when a durable batch has zero receipts."""
    return project_partial_batches(messages, include_empty=True)


def _retag_tool_call(tc, wire_id: str):
    """Return a shallow wire copy of *tc* with its provider ID set to *wire_id*."""
    if not isinstance(tc, dict):
        return tc
    aliased = {k: v for k, v in tc.items() if k != "response_item_id"}
    aliased["id"] = wire_id
    if "call_id" in aliased:
        aliased["call_id"] = wire_id
    return aliased


def unique_variant_map(pairs) -> dict[str, str]:
    """Map every uniquely-owned call-id variant in ``(variants, target_id)`` pairs to its ``target_id``."""
    counts = Counter(v for variants, _ in pairs for v in variants)
    return {v: target_id for variants, target_id in pairs for v in variants if counts[v] == 1}


def _compute_group_disambiguators(
    g_vars, g_uids, g_pids, g_names, by_primary, group_variant_owners, *, allow_name_disambig: bool,
) -> list[str | None]:
    pair_owners, typed_pair_owners = _ordered_pair_owners(g_pids, g_vars, g_uids, g_names)
    group_disambig: list[str | None] = [None] * len(g_vars)
    for g_idx in range(len(g_vars)):
        uid, pid = g_uids[g_idx], g_pids[g_idx]
        atomic_sec = next(
            (v for v in sorted(g_vars[g_idx]) if v != pid and "|" not in v and group_variant_owners[v] == 1),
            None,
        )
        if atomic_sec is not None:
            group_disambig[g_idx] = atomic_sec
            continue
        pair_sec, needs_name = _unique_pair_secondary(
            pid, g_vars[g_idx], uid, g_names[g_idx], pair_owners, typed_pair_owners,
        )
        if pair_sec is not None:
            group_disambig[g_idx] = (
                f"{pair_sec}_{next(iter(sorted(g_names[g_idx])))}" if needs_name else pair_sec
            )
    for g_list in by_primary.values():
        residual = [g for g in g_list if group_disambig[g] is None]
        if len(residual) < 2:
            continue
        for g_idx in residual:
            uid = g_uids[g_idx]
            has_uid = isinstance(uid, str) and bool(uid)
            if has_uid and sum(1 for j in residual if g_uids[j] == uid) == 1:
                group_disambig[g_idx] = uid[:8]
            elif allow_name_disambig and g_names[g_idx] and sum(
                1 for j in residual if g_uids[j] == uid and g_names[j] == g_names[g_idx]
            ) == 1:
                name_tag = next(iter(sorted(g_names[g_idx])))
                group_disambig[g_idx] = f"{uid[:8]}_{name_tag}" if has_uid else name_tag
    return group_disambig


def _resolve_turn_wire_ids(raw_tcs, g_vars, g_uids, g_pids, g_names, group_members, *, allow_name_disambig: bool):
    """Return ``(final_wire_ids, retagged_groups, new_tcs, msg_changed)`` with collisions normalized."""
    group_variant_owners = Counter(v for vs in g_vars for v in vs)
    by_primary: dict[str, list[int]] = {}
    for g_idx, pid in enumerate(g_pids):
        if pid:
            by_primary.setdefault(pid, []).append(g_idx)
    group_disambig = _compute_group_disambiguators(
        g_vars, g_uids, g_pids, g_names, by_primary, group_variant_owners,
        allow_name_disambig=allow_name_disambig,
    )
    used_wire_ids: set[str] = {v for vs in g_vars for v in vs}
    group_final_wire_ids = [
        (
            raw_tcs[members[0]]["id"]
            if members and isinstance(raw_tcs[members[0]], dict)
            and isinstance(raw_tcs[members[0]].get("id"), str) and raw_tcs[members[0]]["id"]
            else g_pids[g_idx]
        )
        for g_idx, members in enumerate(group_members)
    ]
    retagged_groups: set[int] = set()
    new_tcs = list(raw_tcs)
    msg_changed = False
    for g_idx, members in enumerate(group_members):
        pid = g_pids[g_idx]
        if len(by_primary.get(pid, ())) == 1 and any(group_variant_owners[v] > 1 for v in g_vars[g_idx]):
            # Strip colliding secondary response-item aliases when primary IDs are already
            # distinct so variant-based sanitization preserves both calls in either order.
            for c_idx in members:
                new_tcs[c_idx] = _retag_tool_call(raw_tcs[c_idx], pid)
            group_final_wire_ids[g_idx] = pid
            retagged_groups.add(g_idx)
            msg_changed = True
    for pid, g_list in by_primary.items():
        if len(g_list) < 2:
            continue
        # Keep one group on its original wire ID — preferring an un-disambiguable group so
        # mixed secondary metadata (e.g. write(same, fc_write) + read(same)) preserves both
        # calls in either call ordering.
        keeper = next((g for g in g_list if group_disambig[g] is None), g_list[0])
        for g_idx in g_list:
            disambig = group_disambig[g_idx]
            if g_idx == keeper:
                if any(group_variant_owners[v] > 1 for v in g_vars[g_idx] if v != pid):
                    for c_idx in group_members[g_idx]:
                        new_tcs[c_idx] = _retag_tool_call(raw_tcs[c_idx], pid)
                    group_final_wire_ids[g_idx] = pid
                    retagged_groups.add(g_idx)
                    msg_changed = True
                continue
            if disambig is None:
                continue
            wire_id = f"{pid}__{disambig}"
            suffix = 1
            while wire_id in used_wire_ids:
                wire_id = f"{pid}__{disambig}_{suffix}"
                suffix += 1
            used_wire_ids.add(wire_id)
            group_final_wire_ids[g_idx] = wire_id
            retagged_groups.add(g_idx)
            for c_idx in group_members[g_idx]:
                new_tcs[c_idx] = _retag_tool_call(raw_tcs[c_idx], wire_id)
            msg_changed = True
    return group_final_wire_ids, retagged_groups, new_tcs, msg_changed


def alias_duplicate_occurrence_wire_ids(messages: list[dict]) -> list[dict]:
    """Give colliding same-turn tool-call occurrences distinct wire IDs via their durable occurrence UIDs.

    Runs on the outbound per-request copy before positional pairing and deduplication so neither
    occurrence (nor its UNKNOWN warning / genuine receipt) is dropped. Durable history is never mutated.
    """
    from session_rules.turns import TOOL_CALL_UIDS, ordered_tool_call_uids

    active_calls: tuple[
        list[frozenset[str]], list[str | None], list[str], list[frozenset[str]],
        list[str], set[int], int, dict[int, int],
    ] | None = None
    out: list[dict] = []
    changed = False
    for msg_idx, msg in enumerate(messages):
        role = msg.get("role") if isinstance(msg, dict) else None
        if role == "assistant" and msg.get("tool_calls"):
            # Scope collision tracking to each assistant turn so cross-turn constant IDs
            # (already handled by _dedupe_tool_call_ids once a turn closes) are never renamed.
            raw_tcs = msg.get("tool_calls") or []
            tcs_uids = ordered_tool_call_uids(raw_tcs, msg.get(TOOL_CALL_UIDS))
            run_end = tool_run_end(messages, msg_idx + 1)
            run = messages[msg_idx + 1:run_end]
            g_vars, g_uids, g_pids, g_names, group_members, _, proj_assign = _run_ownership(
                raw_tcs, tcs_uids, run,
            )
            allow_name_disambig = len(run) >= 2 and any(_row_tool_name(r) for r in run)
            group_final_wire_ids, retagged_groups, new_tcs, msg_changed = _resolve_turn_wire_ids(
                raw_tcs, g_vars, g_uids, g_pids, g_names, group_members,
                allow_name_disambig=allow_name_disambig,
            )
            changed = changed or msg_changed
            active_calls = (
                (g_vars, g_uids, g_pids, g_names, group_final_wire_ids, retagged_groups, msg_idx + 1, proj_assign)
                if run else None
            )
            out.append({**msg, "tool_calls": new_tcs} if msg_changed else msg)
        elif role == "tool" and active_calls is not None:
            g_vars, g_uids, g_pids, g_names, final_wire_ids, retagged_groups, run_start, proj_assign = active_calls
            if is_projected_orphan(msg):
                g_idx = proj_assign.get(msg_idx - run_start)
                target_id = final_wire_ids[g_idx] if g_idx is not None else None
            else:
                hits = _matching_call_indices(msg, g_vars, g_uids, call_primary_ids=g_pids, call_names=g_names)
                if accepted_call_hits(msg, hits, g_vars, g_uids, call_names=g_names):
                    g_idx = hits[0]
                    target_id = final_wire_ids[g_idx] if g_idx in retagged_groups else None
                else:
                    target_id = None
            if target_id and msg.get("tool_call_id") != target_id:
                out.append({**msg, "tool_call_id": target_id})
                changed = True
            else:
                out.append(msg)
        else:
            if role in ("user", "assistant"):
                active_calls = None
            out.append(msg)
    return out if changed else messages
