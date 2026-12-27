"""Tool-call occurrence identity for an assistant row: the ``{provider call id: uid}`` map its results pair with.

Standard library and the sibling ``session_rules`` modules only.
"""

from __future__ import annotations

from typing import Any, MutableMapping, Optional

from session_rules.turns import coalesce_tool_call_id, mint_uid, valid_uid_map_value


def pick_uid_candidate(
    entries: list[tuple[Optional[str], frozenset[str], frozenset[str], int, Optional[str]]],
    res_name: Optional[str],
    canon_name: Optional[str],
) -> Optional[str]:
    distinct_names = {c[1] for c in entries if c[1]}
    if res_name:
        matched = [c[0] for c in entries if not c[1] or res_name in c[1] or canon_name in c[1]]
        if len(matched) == 1:
            return matched[0]
        if len(distinct_names) <= 1 and matched:
            return matched[-1]
        non_null = {u for u in matched if u}
        if matched and len(non_null) == 1 and all(u is not None for u in matched):
            return next(iter(non_null))
        return None
    return entries[-1][0] if len(distinct_names) <= 1 else None


def resolve_composite_uid(
    index: MutableMapping[str, Any],
    candidates: list[str],
    left_s: str,
    right_s: str,
    res_name: Optional[str],
    canon_name: Optional[str],
) -> tuple[bool, Optional[str]]:
    seen_keys: set[tuple[Optional[str], frozenset[str], int, Optional[str]]] = set()
    compat: list[tuple[Optional[str], frozenset[str], frozenset[str], int, Optional[str]]] = []
    for variant in candidates:
        entry = index.get(variant)
        if not isinstance(entry, list):
            continue
        for cand in entry:
            c_vars, c_primary = cand[2], cand[4]
            if (c_primary == left_s and right_s in c_vars) or (len(c_vars) == 1 and c_primary == left_s):
                dedup = (cand[0], c_vars, cand[3], c_primary)
                if dedup not in seen_keys:
                    seen_keys.add(dedup)
                    compat.append(cand)
    if not compat:
        return False, None
    max_gen = max(c[3] for c in compat)
    best = [c for c in compat if c[3] == max_gen]
    conj = [c for c in best if c[4] == left_s and right_s in c[2]]
    return True, pick_uid_candidate(conj or best, res_name, canon_name)


def tool_call_uid_map(value: Any, calls: list | tuple = ()) -> dict[str, Any]:
    """Normalize a ``{tool call id: uid}`` map and mint a uid for each of *calls* it does not name yet.

    A kept value is a non-empty string uid, or a list of per-occurrence uids (see ``pack_tool_call_uids``;
    any ``None`` hole from a mixed legacy + UID-bearing fold gets a fresh uid without disturbing the
    existing uids in the other slots). Anything else is dropped, and a non-map starts empty. A new id gets
    one uid: a repeat inside one response shares it, so every result of that response pairs with the same call.
    """
    existing = value if isinstance(value, dict) else {}
    uids = {}
    for k, v in existing.items():
        if isinstance(k, str) and k and valid_uid_map_value(v):
            uids[k] = [mint_uid() if u is None else u for u in v] if isinstance(v, list) else v
    for call in calls:
        if (call_id := coalesce_tool_call_id(call)) and call_id not in uids:
            uids[call_id] = mint_uid()
    return uids
