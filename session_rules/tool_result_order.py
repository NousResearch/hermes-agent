"""The tool-run passes of ``session_rules.turns.repair_message_sequence``: pair every result with a call.

Each pass reads the contiguous tool run that directly follows one assistant row. A result that answers
no call of that row is dropped, a call the run does not answer is pruned, and a run whose results are
out of call order is put back in call order.

The order pass exists because a concurrent batch makes each result durable as soon as it finishes
(``agent.tool_batch_publication``): a fast call that finished before a slow, earlier one is stored
first, so the rows of ``assistant(calls A, B)`` can read ``B, A`` while the live transcript, and so the
request the model saw, said ``A, B``. Replaying the stored order would send a prefix the model never
saw, so the first request after a reload would miss the prompt cache. It moves rows only when every
result in the run pairs with exactly one distinct call; anything ambiguous is left as stored.

``session_rules.turns`` builds its pass table from this module at import, so the turns helpers these
passes share are imported inside each pass.
"""

from __future__ import annotations

from typing import Any, Optional

from session_rules.recovery import immediate_results


def drop_stray_tool_results(messages: list[dict]) -> tuple[list[dict], int]:
    """Pass 1: drop tool results not following a known assistant tool call. Consumes the whole
    alias group (call_id/id/response_item_id/composite) so a duplicate keyed on a sibling
    alias is not replayed to strict providers."""
    from session_rules.turns import _retire_dropped_row, _retire_leading_drops, tool_call_id_variants, tool_result_id_variants

    repairs = 0
    known_tool_ids: dict[str, int] = {}  # alias -> group id; reset by assistant/user turns
    # Pass 1: drop stray tool messages that don't follow a known assistant tool call. A Responses call can
    # have several equivalent spellings (call_id, id, response_item_id, or a composite ``call|item`` id), so
    # consume the whole alias group when one spelling is matched. Alias expansion lives in
    # ``session_rules.turns.tool_call_id_variants`` / ``tool_result_id_variants`` (single policy
    # owner) — which also handles SDK tool_call objects, keeping the dict-or-object tolerance.
    matched_tool_groups: set = set()
    next_tool_group = 0
    filtered: list[dict] = []
    leading: list[dict] = []
    for msg in messages:
        role = msg.get("role") if isinstance(msg, dict) else None
        if role in ("assistant", "user"):
            # An assistant turn starts a new tool-result run; a user turn closes it (later tool
            # messages are orphans).
            known_tool_ids = {}
            matched_tool_groups = set()
            for tc in (msg.get("tool_calls") or []) if role == "assistant" else ():
                variants = tool_call_id_variants(tc)
                if variants:
                    for tc_id in variants:
                        known_tool_ids.setdefault(tc_id, next_tool_group)
                    next_tool_group += 1
        elif role == "tool":
            result_variants = tool_result_id_variants(msg.get("tool_call_id"))
            candidate_groups = {
                known_tool_ids[tc_id] for tc_id in result_variants
                if tc_id in known_tool_ids and known_tool_ids[tc_id] not in matched_tool_groups
            }
            if result_variants and not candidate_groups:
                _retire_dropped_row(filtered, msg, leading)
                repairs += 1
                continue
            if candidate_groups:
                matched_tool_groups.add(min(candidate_groups))
        filtered.append(msg)
    _retire_leading_drops(filtered, leading)
    return filtered, repairs


def prune_unanswered_tool_calls(messages: list[dict]) -> tuple[list[dict], int]:
    """Pass 2: prune tool_calls not answered in the IMMEDIATELY following tool run (a displaced
    result masks the per-call stub pass and strict providers 400). Payload-empty turns are
    dropped; codex interims exempt."""
    from session_rules.turns import (
        _DB_PERSISTED_MARKER, _is_codex_interim, _msg_has_payload, _retire_dropped_row, _retire_leading_drops,
        tool_call_id_variants,
    )

    repairs = 0
    pruned: list[dict] = []
    leading: list[dict] = []
    for i, msg in enumerate(messages):
        if not (
            isinstance(msg, dict) and msg.get("role") == "assistant" and msg.get("tool_calls")
            and not _is_codex_interim(msg)
        ):
            pruned.append(msg)
            continue
        answered, _ = immediate_results(messages, i + 1)
        kept_calls = [tc for tc in msg["tool_calls"] if tool_call_id_variants(tc) & answered]
        if len(kept_calls) != len(msg["tool_calls"]):
            repairs += 1
            if not kept_calls and not _msg_has_payload({k: v for k, v in msg.items() if k != "tool_calls"}):
                # Pruned calls were the only payload; drop the turn (empty assistant messages 400).
                _retire_dropped_row(pruned, msg, leading)
                continue
            if kept_calls:
                msg["tool_calls"] = kept_calls
            else:
                msg.pop("tool_calls", None)
            # tool_calls is part of the persisted row; rewriting it on a stamped dict stales the
            # marker, so pop it or the flush scan skips the dict and the DB keeps the old calls.
            msg.pop(_DB_PERSISTED_MARKER, None)
        pruned.append(msg)
    _retire_leading_drops(pruned, leading)
    return pruned, repairs


def _call_slots(assistant: dict, run: list[dict]) -> Optional[list[int]]:
    """Each result's call position in ``assistant``'s ``tool_calls``; None when any pairing is ambiguous."""
    from session_rules.turns import tool_call_id_variants, tool_result_id_variants

    owners: dict[str, set[int]] = {}  # an alias two calls share pairs a result with both
    for index, call in enumerate(assistant.get("tool_calls") or ()):
        for variant in tool_call_id_variants(call):
            owners.setdefault(variant, set()).add(index)
    slots: list[int] = []
    for result in run:
        hits = set().union(*(owners.get(v, ()) for v in tool_result_id_variants(result.get("tool_call_id"))))
        if len(hits) != 1:
            return None
        slots.append(hits.pop())
    return slots if len(set(slots)) == len(slots) else None


def order_tool_results_by_call(messages: list[Any]) -> tuple[list[Any], int]:
    """Sort each assistant's following tool run into call order; returns ``(messages, repairs)``."""
    from session_rules.turns import coalesce_tool_call_id

    ordered: Optional[list[Any]] = None
    repairs = 0
    index = 0
    while index < len(messages):
        msg = messages[index]
        index += 1
        if not (isinstance(msg, dict) and msg.get("role") == "assistant" and msg.get("tool_calls")):
            continue
        start = index
        while index < len(messages) and isinstance(messages[index], dict) and messages[index].get("role") == "tool":
            index += 1
        run = messages[start:index]
        # This pass runs on every request and replay: a run whose ids already read as the calls' own
        # (the common case) skips the alias pairing below.
        if len(run) < 2 or [result.get("tool_call_id") for result in run] == [
                coalesce_tool_call_id(call) for call in msg["tool_calls"][:len(run)]]:
            continue
        slots = _call_slots(msg, run)
        if slots is None or slots == sorted(slots):
            continue
        ordered = list(messages) if ordered is None else ordered
        ordered[start:index] = [result for _slot, result in sorted(zip(slots, run), key=lambda pair: pair[0])]
        repairs += 1
    return (messages if ordered is None else ordered), repairs
