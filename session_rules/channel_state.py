"""The chat-state snapshot a gateway turn saves on its user row, and keeping it through rewrites.

A platform adapter can report the chat's state (its name, topic and similar) for a turn; the gateway
saves that snapshot in the user row's ``display_metadata``. The newest row with a snapshot is the
state the conversation has acknowledged, so a rewrite that removes that row (a compaction, a merge of
two user turns) must record the snapshot on a row it keeps.
"""

from __future__ import annotations

from collections.abc import Mapping, MutableMapping
from typing import Any, Optional

# The ``display_metadata`` entry in which the gateway saves a snapshot of the chat (its name, topic and
# similar state) on a user row. The newest row with one is the snapshot that the conversation has
# acknowledged, so a rewrite that removes that row must record the snapshot on a row that it keeps.
CHANNEL_STATE_METADATA_KEY = "channel_state"


def _channel_state(msg: Any) -> Optional[dict]:
    metadata = msg.get("display_metadata") if isinstance(msg, Mapping) else None
    state = metadata.get(CHANNEL_STATE_METADATA_KEY) if isinstance(metadata, Mapping) else None
    return state if isinstance(state, dict) else None


def newest_channel_state(messages: list[Any]) -> Optional[dict]:
    """The channel state saved on the newest row of *messages* that has one."""
    return next((state for msg in reversed(messages) if (state := _channel_state(msg)) is not None), None)


def keep_newest_channel_state(
    original: list[Any], rewritten: list[Any], carrier: MutableMapping[str, Any],
) -> None:
    """Record the newest channel state of *original* on *carrier* when *rewritten* no longer has it as
    its newest. *carrier* is the row of *rewritten* that replaces the removed rows (a compaction summary
    or a merge survivor), and every row after it in *rewritten* must be a row of *original*."""
    state = newest_channel_state(original)
    if state is None or newest_channel_state(rewritten) == state:
        return
    carrier["display_metadata"] = {**(carrier.get("display_metadata") or {}), CHANNEL_STATE_METADATA_KEY: state}


def keep_newest_channel_state_on_summary(original: list[Any], compacted: list[Any], summary_key: str) -> list[Any]:
    """``keep_newest_channel_state`` for a compaction: the carrier is the newest row of *compacted* that
    holds the summary (marked by *summary_key*); the rows after it are kept tail rows. Returns *compacted*."""
    carrier = next((row for row in reversed(compacted) if isinstance(row, MutableMapping) and row.get(summary_key)), None)
    if carrier is not None:
        keep_newest_channel_state(original, compacted, carrier)
    return compacted
