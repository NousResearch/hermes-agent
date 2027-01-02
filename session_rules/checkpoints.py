"""Native checkpoint selection shared by replay, live compaction and transcript storage."""

from typing import Any


def is_compaction_item(item: Any) -> bool:
    return isinstance(item, dict) and item.get("type") == "compaction"


def is_usable_checkpoint(item: Any) -> bool:
    """An empty marker cannot supersede cumulative context. Issuer checks remain at send time."""
    payload = item.get("encrypted_content") if is_compaction_item(item) else None
    return isinstance(payload, str) and bool(payload) and not payload.isspace()


def has_compaction_checkpoint(items: Any) -> bool:
    return isinstance(items, list) and any(is_usable_checkpoint(item) for item in items)


def without_checkpoints(items: Any) -> list[Any] | None:
    """None means no rewrite. An empty list means remove the entire sidecar."""
    if not isinstance(items, list) or not any(is_compaction_item(item) for item in items):
        return None
    return [item for item in items if not is_compaction_item(item)]


def newest_checkpoint_carrier(messages: list[dict[str, Any]], key: str) -> int:
    """Only a later assistant row with a usable checkpoint can retire earlier checkpoints."""
    for i in range(len(messages) - 1, -1, -1):
        msg = messages[i]
        if isinstance(msg, dict) and msg.get("role") == "assistant" and has_compaction_checkpoint(msg.get(key)):
            return i
    return -1
