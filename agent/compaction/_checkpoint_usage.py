"""Whether a usage anchor still describes a request that holds a native compaction checkpoint.

The same rows cost differently when the route replays the checkpoint and when it sends the plaintext, so an
anchor records which one it priced.
"""

from __future__ import annotations

from typing import Any, Optional


def _checkpoint_view(agent: Any, messages: list[dict[str, Any]]) -> tuple[int, Optional[bool]]:
    from agent.codex_responses_adapter import has_replayable_native_compaction_checkpoint
    from session_rules.checkpoints import newest_checkpoint_carrier

    index = newest_checkpoint_carrier(messages, "codex_reasoning_items")
    return index, has_replayable_native_compaction_checkpoint(agent, [messages[index]]) if index >= 0 else None


def checkpoint_mark(agent: Any, messages: list[dict[str, Any]]) -> dict[str, bool]:
    """The anchor field saying this request sent the plaintext behind its checkpoint; empty otherwise."""
    return {"checkpoint_replayed": False} if agent is not None and _checkpoint_view(agent, messages)[1] is False else {}


def dropped_for_checkpoint_view(agent: Any, messages: list[dict[str, Any]], anchor: dict[str, Any]) -> bool:
    """Whether *anchor* priced the other form; it is then cleared from *agent*. Older readings with a checkpoint
    assumed replay. A route switch can change the wire without changing a row."""
    if agent is None:
        return False
    index, replay = _checkpoint_view(agent, messages)
    if index < 0 or (index < int(anchor["base_count"]) and replay == anchor.get("checkpoint_replayed", True)):
        return False
    from agent.compaction.context_accounting import set_usage_anchor

    set_usage_anchor(agent, None)
    return True
