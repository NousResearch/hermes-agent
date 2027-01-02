"""Plan an exact in-place-compaction checkpoint rewind from a single segment's display generation."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional, Sequence

from persistence.conversation.messages import CheckpointRestoreRejected, CONTENT_REFUSED_DISPLAY_KIND
from session_rules.turns import split_user_originated_turn, user_originated_turn_view


@dataclass(frozen=True, slots=True)
class CheckpointPlan:
    # Each source row and whether it is display-only, to preserve physical payloads and ordering.
    survivors: tuple[tuple[int, bool], ...]
    scaffold: Optional[dict[str, Any]]
    row_ids: tuple[int, ...]
    archived_messages: int
    archived_user_turns: int


def plan_checkpoint_restore(displayed: Sequence[dict[str, Any]], target_row_id: int, *,
                            user_ordinal: Optional[int], confirm_empty: bool,
                            confirm_deep: bool, enforce_deep: bool) -> Optional[CheckpointPlan]:
    turns = [i for i, row in enumerate(displayed) if user_originated_turn_view(row) is not None]
    for ordinal, index in enumerate(turns):
        if displayed[index].get("id") == target_row_id:
            break
    else:
        return None

    target = displayed[index]
    if target.get("active") or not target.get("compacted"):
        return None
    if user_ordinal is not None and ordinal != user_ordinal:
        raise CheckpointRestoreRejected("ordinal", "checkpoint user ordinal does not match the durable target")

    scaffold, _ = split_user_originated_turn(target)
    survivors = tuple((int(row["id"]), row.get("display_kind") == CONTENT_REFUSED_DISPLAY_KIND
                       or row.get("role") == "session_meta") for row in displayed[:index])
    count, user_count = len(displayed) - index, len(turns) - ordinal
    if not any(not display_only for _, display_only in survivors) and scaffold is None and not confirm_empty:
        raise CheckpointRestoreRejected("empty", "truncation would erase the entire session transcript")
    if enforce_deep and user_count > 1 and not confirm_deep:
        raise CheckpointRestoreRejected("deep", "truncation would archive later user turns",
                                        archived_messages=count, archived_user_turns=user_count)
    return CheckpointPlan(survivors, scaffold, tuple(int(row["id"]) for row in displayed), count, user_count)
