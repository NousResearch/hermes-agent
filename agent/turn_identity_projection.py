"""Keep the current turn's identity through a context engine's projection.

A context engine may rebuild rows without their ``message_uid``. Binding the result to the turn by content would be
text matching. So when a projection drops the staged row and either ran at turn start (the staged ask is the last
input row) or carries no uid at all (the engine rebuilt every row), the engine is asked again for the history
before the turn alone. Preserve the running turn's rows and IDs, excerpting oversized tool bodies under pressure.
The turn then stays proven by identity: the override, the request context, refusal rollback and the result all
follow its uid. Any other projection is committed unchanged (a mid-turn one that keeps rows' uids is followed by
the uids this turn issued).
"""

from __future__ import annotations

import copy
from typing import Any, Callable, NamedTuple, Optional

from agent.message_metadata import current_turn_token
from session_rules.turns import MESSAGE_UID, turn_row_index


class WorkerSnapshot(list):
    """Private timeout-worker input. Returning this exact object signals no commit to the host."""


class Selected(NamedTuple):
    """A compaction candidate with its own in-place bit: whether it is the very list the engine was handed (an engine
    that compacted its input in place). It travels with that attempt only, never on the agent."""

    candidate: Any
    in_place: bool


def compress_keeping_turn(agent: Any, compress_fn: Callable[..., Any], messages: list, kwargs: dict,
                          snapshot: Optional[list] = None) -> Selected:
    """``compress_fn`` on a copy of ``messages``, retried on the history before the turn when the projection lost the
    turn's identity. Returns the selected candidate and never touches ``messages``: the caller's list stays the
    pre-dispatch history for every guard, and only the commit writes it (``publish_selected_candidate``). Identity is
    read only from ``snapshot`` (the pre-dispatch deep copy, else one taken here), never from what the engine was
    handed, since an engine may edit its input in place. An empty history-only retry for a non-empty prefix is
    returned as the empty candidate, which compaction rejects (the snapshot is restored)."""
    source = snapshot if isinstance(snapshot, list) else copy.deepcopy(messages)
    # The worker sentinel belongs only to the host, never to an engine or its published output.
    handed = copy.deepcopy(list(source) if isinstance(source, WorkerSnapshot) else source)
    compressed = compress_fn(handed, **kwargs)
    first = Selected(compressed, compressed is handed)
    try:
        staged, token = agent._current_turn_message_uid, agent._current_turn_token
    except AttributeError:
        return first
    # Only inside the running turn (its scoped token): idle or between-turn compaction keeps no staged identity.
    if not (isinstance(staged, str) and isinstance(compressed, list) and compressed and token
            and token == current_turn_token()):  # an empty projection is the engine declining, not a projection
        return first
    start = turn_row_index(source, staged)
    if start < 0 or turn_row_index(compressed, staged) >= 0:
        return first
    if start != len(source) - 1 and any(isinstance(m, dict) and m.get(MESSAGE_UID) for m in compressed):
        return first
    prefix = compress_fn(copy.deepcopy(source[:start]), **kwargs) if start else []
    if not isinstance(prefix, list):
        return first
    if start and not prefix:
        return Selected([], False)
    tail = copy.deepcopy(source[start:])
    if len(tail) > 1:
        from agent.compaction.stubs import excerpt_running_turn

        excerpt_running_turn(tail, agent.context_compressor)
    return Selected([*prefix, *tail], False)


def record_selection(attempt: Any, selected: Selected) -> Any:
    """``selected``'s candidate, its in-place bit kept on this attempt's own state (``attempt`` may be None)."""
    if attempt is not None:
        attempt.selected_in_place = selected.in_place
    return selected.candidate


def publish_selected_candidate(messages: list, selected: Any, in_place: bool) -> Any:
    """At commit, the one write of the caller's list: an engine that compacted its input in place gets the in-place
    contract (the returned list IS the input) with the final selected candidate; any other candidate is returned."""
    # The pool must return the committed candidate, not its no-op sentinel.
    if isinstance(messages, WorkerSnapshot) or not in_place or not isinstance(selected, list) or selected is messages:
        return selected
    messages[:] = selected
    return messages


def request_context_row(agent: Any, messages: list, has_context: Any) -> Any:
    """The row that carries this turn's ephemeral context on the wire when no row proves the turn: the request's
    final user message when first chosen, kept for every later iteration while that row is still in the
    projection (a replaced projection chooses again). Request-only: it is never bound, stamped or persisted."""
    row = agent._request_context_row
    if not (has_context and agent._current_turn_message_uid):
        return None
    if not any(m is row for m in messages):
        last = messages[-1] if messages else None
        row = last if isinstance(last, dict) and last.get("role") == "user" else None
    agent._request_context_row = row
    return row
