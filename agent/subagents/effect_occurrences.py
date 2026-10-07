"""Which tool-call occurrences in a saved transcript still have no conclusive result (RUN-036).

A resumed child's effect fence must find every call that may have run without a recorded outcome. Pairing results
to calls by provider id alone is wrong: providers and Hermes reuse ids (deterministic ``call_<hex>`` ids, constant
ids from local servers, folded turns repeating an id), so an old answered call can hide a newer unanswered one.

:func:`pending_calls` walks the history once, in order, and pairs each ``role=tool`` row with ONE call occurrence:

- explicit uid: a result carrying ``_tool_call_uid`` pairs only with an occurrence minted that uid (the assistant
  row's ``_tool_call_uids`` map, list values spelled out per occurrence); a uid naming no open occurrence pairs
  nothing, never falling back to id matching
- legacy (no uid): the nearest preceding assistant row naming any variant of its ``tool_call_id`` owns it (never
  across a user turn)
- several calls left by either rule: the result's uid, tool name and full id decide (``possible_calls``), never its
  position. Equal calls are filled in call order; different calls stay pending until each has a conclusive result
- an ``effect_disposition="unknown"`` result or an executor interrupt marker is never conclusive: it fills its
  slot (so sibling occurrences keep their order) but the occurrence stays pending; a later conclusive result for
  the same occurrence resolves it

Every ambiguity resolves toward "pending": a false pending only costs a readback, a false resolution re-runs an
effect. Nothing here logs or returns arguments beyond the caller's own call dicts.
"""

from __future__ import annotations

import json
from collections import Counter
from typing import Any, Iterator, Optional

from agent.message_metadata import MESSAGE_UID, TOOL_CALL_UID, TOOL_CALL_UIDS
from approval.model_context import without_context_args
from session_rules.tool_result_pairing import possible_calls
from session_rules.tool_outcomes import is_unfinished_tool_result
from session_rules.turns import coalesce_tool_call_id, tool_call_id_variants, tool_result_id_variants

_OPEN, _UNKNOWN, _DONE = "open", "unknown", "done"


class _Occurrence:
    __slots__ = ("base", "call", "call_id", "msg_index", "state", "uid", "variants")

    def __init__(self, call: dict[str, Any], uid: Optional[str], base: str, msg_index: int) -> None:
        self.call = call
        self.uid = uid
        self.call_id = coalesce_tool_call_id(call)
        self.variants = tool_call_id_variants(call)
        self.state = _OPEN
        self.base = base
        self.msg_index = msg_index


def _occurrence_uids(assistant: dict[str, Any], calls: list[Any]) -> list[Optional[str]]:
    """The durable uid of each call in *calls* (``None`` where the row minted none), aligned by position."""
    uids = assistant.get(TOOL_CALL_UIDS)
    if not isinstance(uids, dict):
        return [None] * len(calls)
    seen: Counter = Counter()
    out: list[Optional[str]] = []
    for call in calls:
        call_id = coalesce_tool_call_id(call)
        uid = uids.get(call_id) if call_id else None
        if isinstance(uid, list):
            nth = seen[call_id]
            uid = uid[nth] if nth < len(uid) else None
        seen[call_id] += 1
        out.append(uid if isinstance(uid, str) and uid else None)
    return out


def _is_conclusive(row: dict[str, Any]) -> bool:
    return not is_unfinished_tool_result(row)


def _pick(candidates: list[_Occurrence]) -> Optional[_Occurrence]:
    """First never-paired occurrence, else the first one paired only with an unknown outcome."""
    for state in (_OPEN, _UNKNOWN):
        for occ in candidates:
            if occ.state == state:
                return occ
    return None


def _apply(occ: Optional[_Occurrence], row: dict[str, Any]) -> None:
    if occ is not None and occ.state != _DONE:
        occ.state = _DONE if _is_conclusive(row) else _UNKNOWN


def _differ(calls: list[dict[str, Any]]) -> bool:
    """Whether *calls* are not all equal, by name and arguments as stored. A terminal call's approval context only
    describes it: where one carries some, what the calls run decides, as the fence identifies it."""
    from agent.subagents.effect_fence import _args, _underlying, operation_digest  # health: allow PLC0415 -- the fence imports this module
    if len({json.dumps(call.get("function"), sort_keys=True, default=str) for call in calls}) < 2:
        return False
    runs = [_underlying((call.get("function") or {}).get("name") or "", _args(call)) for call in calls]
    if all(without_context_args(tool, args) == args for run in runs for tool, args in run):
        return True
    return len({tuple(operation_digest(tool, args) for tool, args in run) for run in runs}) > 1


def _settle(candidates: list[_Occurrence], row: dict[str, Any], shared: dict[tuple[int, ...], tuple[list, list]]) -> None:
    """Pair *row* with the one candidate it can answer. Equal calls are interchangeable; a row that different calls
    could own waits in *shared*, since reply order says nothing about which of them it answers."""
    if len(candidates) > 1:
        hits = possible_calls([occ.call for occ in candidates], [occ.uid for occ in candidates], row)
        candidates = [candidates[i] for i in hits]
    if _differ([occ.call for occ in candidates]):
        shared.setdefault(tuple(map(id, candidates)), (candidates, []))[1].append(_is_conclusive(row))
        return
    _apply(_pick(candidates), row)


def _settle_shared(candidates: list[_Occurrence], conclusive: list[bool]) -> None:
    """Only a conclusive reply for every one of *candidates* settles them; anything less could hide the lost one."""
    done = sum(conclusive) >= len(candidates) and all(conclusive)
    for occ in candidates:
        if occ.state != _DONE:
            occ.state = _DONE if done else _UNKNOWN


def _legacy_owner(rows: list[list[_Occurrence]], result_id: Any) -> list[_Occurrence]:
    """The occurrences of the nearest assistant row (since the last user turn) naming *result_id*."""
    variants = tool_result_id_variants(result_id)
    if not variants:
        return []
    for row in reversed(rows):
        named = [occ for occ in row if not variants.isdisjoint(occ.variants)]
        if named:
            return named
    return []


def _collect(history: list[dict[str, Any]]) -> list[_Occurrence]:
    ordered: list[_Occurrence] = []
    by_uid: dict[str, list[_Occurrence]] = {}
    since_user: list[list[_Occurrence]] = []
    shared: dict[tuple[int, ...], tuple[list, list]] = {}
    for msg_index, msg in enumerate(history):
        if not isinstance(msg, dict):
            continue
        role = msg.get("role")
        if role == "user":
            since_user = []
        elif role == "assistant":
            calls = [c for c in (msg.get("tool_calls") or ()) if isinstance(c, dict)]
            row: list[_Occurrence] = []
            msg_uid = msg.get(MESSAGE_UID) if isinstance(msg.get(MESSAGE_UID), str) and msg.get(MESSAGE_UID) else None
            anchor = msg_uid or f"@{msg_index}"
            for call_index, (call, uid) in enumerate(zip(calls, _occurrence_uids(msg, calls))):
                call_id = coalesce_tool_call_id(call)
                base = uid or (f"{msg_uid}:{call_id}" if (msg_uid and call_id) else call_id) or f"anon:{anchor}:{call_index}"
                occ = _Occurrence(call, uid, base, msg_index)
                row.append(occ)
                ordered.append(occ)
                if uid:
                    by_uid.setdefault(uid, []).append(occ)
            if row:
                since_user.append(row)
        elif role == "tool":
            uid = msg.get(TOOL_CALL_UID)
            if isinstance(uid, str) and uid:
                _settle(by_uid.get(uid, []), msg, shared)
            else:
                _settle(_legacy_owner(since_user, msg.get("tool_call_id")), msg, shared)
    for candidates, conclusive in shared.values():
        _settle_shared(candidates, conclusive)
    return ordered


def pending_calls(history: list[dict[str, Any]]) -> Iterator[tuple[dict[str, Any], str]]:
    """``(raw tool-call dict, occurrence uid)`` for each assistant tool call in *history* without a conclusive
    result, in transcript order. The occurrence uid is the call's durable ``_tool_call_uids`` entry when the row
    has one, else its provider call id; a base repeated among the pending occurrences gets ``#<n>`` from its
    second occurrence on, so every yielded uid is distinct within one history."""
    calls = _collect(history or [])
    # Track every emitted uid monotonically so appending later messages (legacy OR explicit UID)
    # can never retroactively shift an earlier occurrence's identity or inherit its approval.
    # Within a single assistant message, reserve that message's explicit durable UIDs so a
    # generated suffix never steals a sibling call's explicit UID.
    used: set[str] = set()
    repeats: Counter[str] = Counter()
    msg_explicit: dict[int, set[str]] = {}
    for occ in calls:
        if occ.uid:
            msg_explicit.setdefault(occ.msg_index, set()).add(occ.uid)
    for occ in calls:
        reserved_here = msg_explicit.get(occ.msg_index, ())
        n = repeats[occ.base] + 1
        candidate = occ.base if n == 1 else f"{occ.base}#{n}"
        while candidate in used or (candidate in reserved_here and occ.uid != candidate):
            n += 1
            candidate = f"{occ.base}#{n}"
        repeats[occ.base] = n
        used.add(candidate)
        if occ.state == _DONE:
            continue
        yield occ.call, candidate
