"""Keep the current turn's identity through a context engine's projection.

A context engine may rebuild rows without their ``message_uid``. Binding the result to the turn by content would be
text matching. So when a projection drops the staged row and either ran at turn start (the staged ask is the last
input row) or carries no uid at all (the engine rebuilt every row), the engine is asked again for the history
before the turn alone, and the turn's own rows (the agent's staged dict and what it produced) are kept unchanged.
The turn then stays proven by identity: the override, the request context, refusal rollback and the result all
follow its uid. Any other projection is committed unchanged (a mid-turn one that keeps rows' uids is followed by
the uids this turn issued).
"""

from __future__ import annotations

import copy
from typing import Any, Callable, Optional

from agent.message_metadata import current_turn_token
from session_rules.turns import MESSAGE_UID, turn_row_index


SELECTED_IN_PLACE = "_compaction_selected_in_place"


def compress_keeping_turn(agent: Any, compress_fn: Callable[..., Any], messages: list, kwargs: dict,
                          snapshot: Optional[list] = None) -> Any:
    """``compress_fn`` on a copy of ``messages``, retried on the history before the turn when the projection lost the
    turn's identity. Returns the selected candidate and never touches ``messages``: the caller's list stays the
    pre-dispatch history for every guard, and only the commit writes it (``publish_selected_candidate``). Identity is
    read only from ``snapshot`` (the pre-dispatch deep copy, else one taken here), never from what the engine was
    handed, since an engine may edit its input in place. An empty history-only retry for a non-empty prefix is
    returned as the empty candidate, which compaction rejects (the snapshot is restored)."""
    source = snapshot if isinstance(snapshot, list) else copy.deepcopy(messages)
    handed = copy.deepcopy(source)
    compressed = compress_fn(handed, **kwargs)
    _select(agent, compressed is handed)  # an engine that compacted its input in place
    try:
        staged, token = agent._current_turn_message_uid, agent._current_turn_token
    except AttributeError:
        return compressed
    # Only inside the running turn (its scoped token): idle or between-turn compaction keeps no staged identity.
    if not (isinstance(staged, str) and isinstance(compressed, list) and compressed and token
            and token == current_turn_token()):  # an empty projection is the engine declining, not a projection
        return compressed
    start = turn_row_index(source, staged)
    if start < 0 or turn_row_index(compressed, staged) >= 0:
        return compressed
    if start != len(source) - 1 and any(isinstance(m, dict) and m.get(MESSAGE_UID) for m in compressed):
        return compressed
    _select(agent, False)  # the first candidate is discarded: a replacement, or a rejection
    if not start:
        return copy.deepcopy(source)
    retried = compress_fn(copy.deepcopy(source[:start]), **kwargs)
    if not isinstance(retried, list):
        return compressed
    return [*retried, *copy.deepcopy(source[start:])] if retried else []


def _select(agent: Any, in_place: bool) -> None:
    """Record whether the selected candidate is the engine's own in-place list (read once, at commit)."""
    setattr(agent, SELECTED_IN_PLACE, in_place)


def publish_selected_candidate(agent: Any, messages: list, selected: Any) -> Any:
    """At commit, the one write of the caller's list: an engine that compacted its input in place gets the in-place
    contract (the returned list IS the input) with the final selected candidate; any other candidate is returned."""
    if not (vars(agent).pop(SELECTED_IN_PLACE, False) if hasattr(agent, "__dict__") else False) or not isinstance(
            selected, list) or selected is messages:
        return selected
    messages[:] = selected
    return messages
