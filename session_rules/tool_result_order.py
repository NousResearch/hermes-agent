"""The tool-run passes of ``session_rules.turns.repair_message_sequence``: pair every result with a call.

Results that a message sent into the chat cut off from their call are first put back behind it. Each later pass reads the contiguous tool run that directly follows one assistant row. A result that answers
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


def _is_sent_row(msg: Any, is_codex_interim) -> bool:
    """An assistant row the model did not write in this turn, e.g. a ``gateway.mirror`` copy of ``hermes send``.
    Mirror metadata is not stored; what tells the row apart is plain assistant text with no finish reason."""
    return (isinstance(msg, dict) and msg.get("role") == "assistant"
            and not msg.get("tool_calls") and not msg.get("finish_reason")
            and not is_codex_interim(msg) and isinstance(msg.get("content"), str))


def rejoin_results_behind_sent_rows(messages: list[dict]) -> tuple[list[dict], int]:
    """Pass 0: move the results a sent row cut off from their batch back in front of that row.

    Another process can store a message while a batch still runs: ``calls(A, B), A, sent, B``. The later
    passes read only the run directly behind the calls, so B would replay as UNKNOWN or vanish with its call.
    The search ends at the first row that is neither a result nor a sent row, and only a result that answers
    a still unanswered call moves. Runs before the batch projection, which would write B's notice."""
    from session_rules.recovery import _run_ownership, is_projected_orphan, tool_run_end
    from session_rules.turns import TOOL_CALL_UIDS, _is_codex_interim, ordered_tool_call_uids

    rejoined: Optional[list[dict]] = None
    repairs = 0
    index = 0
    while index < len(messages):
        msg = messages[index]
        index += 1
        if not (isinstance(msg, dict) and msg.get("role") == "assistant" and msg.get("tool_calls")):
            continue
        start = index
        run_end = index = tool_run_end(messages, start)
        while index < len(messages) and _is_sent_row(messages[index], _is_codex_interim):
            index = tool_run_end(messages, index + 1)
        if not any(row["role"] == "tool" and not is_projected_orphan(row) for row in messages[run_end:index]):
            continue  # nothing was cut off: the usual batch, followed by its reply
        calls = msg["tool_calls"]
        uids = ordered_tool_call_uids(calls, msg.get(TOOL_CALL_UIDS))
        run, behind = messages[start:run_end], []
        answered = _run_ownership(calls, uids, run)[5]
        for row in messages[run_end:index]:
            is_real_tool = row["role"] == "tool" and not is_projected_orphan(row)
            owned = _run_ownership(calls, uids, [*run, row])[5] if is_real_tool else answered
            if len(owned) > len(answered):
                run.append(row)
                answered = owned
            else:
                behind.append(row)
        moved = len(run) - (run_end - start)
        if moved:
            rejoined = list(messages) if rejoined is None else rejoined
            rejoined[start:index] = [*run, *behind]
            repairs += moved
    return (messages if rejoined is None else rejoined), repairs


def drop_stray_tool_results(messages: list[dict]) -> tuple[list[dict], int]:
    """Pass 1: drop tool results not following a known assistant tool call. Consumes the whole
    alias group (call_id/id/response_item_id/composite) so a duplicate keyed on a sibling
    alias is not replayed to strict providers."""
    from session_rules.plain_batches import plain_run_end
    from session_rules.recovery import (
        _matching_call_indices, _run_ownership, accepted_call_hits, is_projected_orphan, tool_run_end,
    )
    from session_rules.turns import (
        TOOL_CALL_UIDS, _retire_dropped_row, _retire_leading_drops, ordered_tool_call_uids,
    )

    repairs = 0
    group_variants: list[frozenset[str]] = []
    group_uids: list[Optional[str]] = []
    group_primary_ids: list[str] = []
    group_names: list[frozenset[str]] = []
    run_start = 0
    proj_group_assign: dict[int, int] = {}
    matched_tool_groups: set[int] = set()
    plain_end = 0
    filtered: list[dict] = []
    leading: list[dict] = []
    for msg_idx, msg in enumerate(messages):
        role = msg.get("role") if isinstance(msg, dict) else None
        if role in ("assistant", "user"):
            # An assistant turn starts a new tool-result run; a user turn closes it (later tool
            # messages are orphans). Share _run_ownership with recovery.py so every pass uses the
            # exact same canonical ownership groups and bipartite projected-notice assignment.
            run_start = msg_idx + 1
            matched_tool_groups = set()
            tcs = (msg.get("tool_calls") or []) if role == "assistant" else []
            plain_end = plain_run_end(messages, msg_idx) if tcs else 0
            if plain_end:
                tcs = []  # its run is kept as it stands; a later tool row finds no call left to answer
            tcs_uids = ordered_tool_call_uids(tcs, msg.get(TOOL_CALL_UIDS)) if tcs else []
            run_end = tool_run_end(messages, run_start) if tcs else run_start
            group_variants, group_uids, group_primary_ids, group_names, _, _, proj_group_assign = (
                _run_ownership(tcs, tcs_uids, messages[run_start:run_end])
            )
        elif role == "tool" and msg_idx >= plain_end:
            if is_projected_orphan(msg):
                assigned = proj_group_assign.get(msg_idx - run_start)
                unmatched = [assigned] if (assigned is not None and assigned not in matched_tool_groups) else []
            else:
                hits = _matching_call_indices(
                    msg, group_variants, group_uids,
                    call_primary_ids=group_primary_ids, call_names=group_names,
                )
                accepted = accepted_call_hits(msg, hits, group_variants, group_uids, call_names=group_names)
                unmatched = [g for g in hits if g not in matched_tool_groups] if accepted else []
            if not unmatched:
                _retire_dropped_row(filtered, msg, leading)
                repairs += 1
                continue
            matched_tool_groups.update(unmatched)
        filtered.append(msg)
    _retire_leading_drops(filtered, leading)
    return filtered, repairs


def prune_unanswered_tool_calls(messages: list[dict]) -> tuple[list[dict], int]:
    """Pass 2: prune tool_calls not answered in the IMMEDIATELY following tool run (a displaced
    result masks the per-call stub pass and strict providers 400). Payload-empty turns are
    dropped; codex interims exempt."""
    from session_rules.plain_batches import plain_run_end
    from session_rules.recovery import answered_call_indices
    from session_rules.turns import (
        TOOL_CALL_UIDS, _DB_PERSISTED_MARKER, _is_codex_interim, _msg_has_payload,
        _retire_dropped_row, _retire_leading_drops, ordered_tool_call_uids, pack_tool_call_uids,
    )

    repairs = 0
    pruned: list[dict] = []
    leading: list[dict] = []
    for i, msg in enumerate(messages):
        if not (
            isinstance(msg, dict) and msg.get("role") == "assistant" and msg.get("tool_calls")
            and not _is_codex_interim(msg) and not plain_run_end(messages, i)
        ):
            pruned.append(msg)
            continue
        tcs = msg["tool_calls"]
        call_uids = ordered_tool_call_uids(tcs, msg.get(TOOL_CALL_UIDS))
        matched_idx, _ = answered_call_indices(messages, i + 1, tcs, call_uids)
        kept_indices = [idx for idx in range(len(tcs)) if idx in matched_idx]
        kept_calls = [tcs[idx] for idx in kept_indices]
        if len(kept_calls) != len(msg["tool_calls"]):
            repairs += 1
            if not kept_calls and not _msg_has_payload({k: v for k, v in msg.items() if k != "tool_calls"}):
                # Pruned calls were the only payload; drop the turn (empty assistant messages 400).
                _retire_dropped_row(pruned, msg, leading)
                continue
            if kept_calls:
                msg["tool_calls"] = kept_calls
                if isinstance(msg.get(TOOL_CALL_UIDS), dict):
                    kept_uids = pack_tool_call_uids(kept_calls, [call_uids[idx] for idx in kept_indices])
                    if kept_uids:
                        msg[TOOL_CALL_UIDS] = kept_uids
                    else:
                        msg.pop(TOOL_CALL_UIDS, None)
            else:
                msg.pop("tool_calls", None)
                msg.pop(TOOL_CALL_UIDS, None)
            # tool_calls is part of the persisted row; rewriting it on a stamped dict stales the
            # marker, so pop it or the flush scan skips the dict and the DB keeps the old calls.
            msg.pop(_DB_PERSISTED_MARKER, None)
        pruned.append(msg)
    _retire_leading_drops(pruned, leading)
    return pruned, repairs


def _call_slots(assistant: dict, run: list[dict]) -> Optional[list[int]]:
    """Each result's call position in ``assistant``'s ``tool_calls``; None when any pairing is ambiguous."""
    from session_rules.recovery import _call_names, _matching_call_indices
    from session_rules.turns import TOOL_CALL_UIDS, coalesce_tool_call_id, ordered_tool_call_uids, tool_call_id_variants

    calls = list(assistant.get("tool_calls") or ())
    call_variants = [frozenset(tool_call_id_variants(call)) for call in calls]
    call_uids = ordered_tool_call_uids(calls, assistant.get(TOOL_CALL_UIDS))
    call_names = [_call_names(call) for call in calls]
    call_primary_ids = [coalesce_tool_call_id(call) for call in calls]
    slots: list[int] = []
    for result in run:
        hits = _matching_call_indices(
            result, call_variants, call_uids, call_names=call_names, call_primary_ids=call_primary_ids,
        )
        if len(hits) != 1:
            return None
        slots.append(hits[0])
    return slots if len(set(slots)) == len(slots) else None


def order_tool_results_by_call(messages: list[Any]) -> tuple[list[Any], int]:
    """Sort each assistant's following tool run into call order; returns ``(messages, repairs)``."""
    from session_rules.recovery import tool_run_end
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
        index = tool_run_end(messages, start)
        run = messages[start:index]
        # This pass runs on every request and replay: a run whose distinct ids already read as the calls'
        # own (the common case) skips the ownership pairing below.
        call_ids = [coalesce_tool_call_id(call) for call in msg["tool_calls"][:len(run)]]
        if len(run) < 2 or (len(set(call_ids)) == len(call_ids)
                            and [result.get("tool_call_id") for result in run] == call_ids):
            continue
        slots = _call_slots(msg, run)
        if slots is None or slots == sorted(slots):
            continue
        ordered = list(messages) if ordered is None else ordered
        ordered[start:index] = [result for _slot, result in sorted(zip(slots, run), key=lambda pair: pair[0])]
        repairs += 1
    return (messages if ordered is None else ordered), repairs
