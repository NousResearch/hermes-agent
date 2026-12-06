"""Grouped ``deliver_only`` messages (opt-in route ``group`` block).

A monitoring source posts several deliveries about one thing (an incident that triggers, is
acknowledged, then resolves; a deploy that starts and finishes). Without grouping every delivery
is a new chat message, so the channel fills with stale states. A ``group`` block names a
payload-derived key; the first delivery for a key posts the original message and later ones,
per ``action``, reply under it, edit it, or both (the channel shows the latest state and the
reply chain keeps the history). Ported from block/buzz#10009.

The root message id is stored per profile home (``webhook_message_groups.json``) so a gateway
restart mid-incident keeps threading. A root the platform no longer accepts (deleted message,
platform without edits) starts a fresh group instead of failing the delivery.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import time
from typing import Any, Optional

logger = logging.getLogger(__name__)

ACTIONS = ("reply_in_thread", "update_message", "update_message_and_reply_in_thread")
DEFAULT_ACTION = "reply_in_thread"
GROUPS_FILENAME = "webhook_message_groups.json"
GROUP_TTL_SECONDS = 7 * 86400
MAX_GROUPS = 2000


def validate_group_config(route_name: str, route: dict) -> None:
    """Startup validation; raises ValueError so a typo'd route fails fast instead of posting ungrouped."""
    group = route.get("group")
    if group is None:
        return
    if not isinstance(group, dict) or not isinstance(group.get("key"), str) or not group["key"].strip():
        raise ValueError(f"[webhook] Route '{route_name}' has a group block without a non-empty string 'key'. "
                         f"Set group.key to a payload field (e.g. 'event.data.id') or a template.")
    if not route.get("deliver_only"):
        raise ValueError(f"[webhook] Route '{route_name}' sets group without deliver_only. Grouping threads the "
                         f"rendered message itself, so it applies to deliver_only routes only.")
    if route.get("deliver") in ("github_comment", "log", None, ""):
        raise ValueError(f"[webhook] Route '{route_name}' sets group but delivers to '{route.get('deliver')}'. "
                         f"Grouping needs a chat platform target (telegram, discord, slack, ...).")
    action = group.get("action", DEFAULT_ACTION)
    if action not in ACTIONS:
        raise ValueError(f"[webhook] Route '{route_name}' group.action must be one of {', '.join(ACTIONS)}, "
                         f"got {action!r}.")


def _groups_path():
    from hermes_constants import get_hermes_home
    return get_hermes_home() / GROUPS_FILENAME


def _load() -> dict:
    from utils.files import read_json_or_empty
    return read_json_or_empty(_groups_path())  # unreadable/corrupt -> {}: deliveries start new groups


def _save(groups: dict, now: float) -> None:
    from utils.files import atomic_json_write
    live = {k: v for k, v in groups.items()
            if isinstance(v, dict) and now - float(v.get("at", 0)) < GROUP_TTL_SECONDS}
    if len(live) > MAX_GROUPS:
        live = dict(sorted(live.items(), key=lambda kv: kv[1]["at"])[-MAX_GROUPS:])
    atomic_json_write(_groups_path(), live, mode=0o600)


class MessageGroups:
    """Root-message registry. File I/O runs off the event loop (``to_thread`` keeps the routed
    profile's scope); one lock per group orders a group's deliveries so a burst never posts two roots."""

    def __init__(self) -> None:
        self._locks: dict[str, asyncio.Lock] = {}

    async def deliver(self, adapter, chat_id: str, content: str, *, group_key: str, action: str,
                      metadata: Optional[dict[str, Any]] = None):
        group_id = hashlib.sha256(group_key.encode("utf-8", "surrogatepass")).hexdigest()
        lock = self._locks.setdefault(group_id, asyncio.Lock())
        try:
            async with lock:
                groups = await asyncio.to_thread(_load)
                root = groups.get(group_id, {}).get("message_id")
                if root and (result := await self._follow_up(adapter, chat_id, str(root), content, action, metadata)):
                    return result
                result = await adapter.send(chat_id, content, metadata=metadata)
                if result.success and result.message_id:
                    now = time.time()
                    groups[group_id] = {"message_id": str(result.message_id), "at": now}
                    await asyncio.to_thread(_save, groups, now)
                return result
        finally:
            if not lock.locked():
                self._locks.pop(group_id, None)

    @staticmethod
    async def _follow_up(adapter, chat_id: str, root: str, content: str, action: str, metadata):
        """Result of a delivery under an existing root, or None when the root is unusable (new group)."""
        if action != "reply_in_thread":
            # finalize: each delivery is a complete state, never an interim stream preview an adapter may skip.
            edited = await adapter.edit_message(chat_id, root, content, finalize=True)
            if not edited.success:
                logger.info("[webhook] group root %s not editable (%s); posting a new group message", root,
                            edited.error)
                return None
            if action == "update_message":
                return edited
            # The root already shows this state: a failed reply is reported, never re-posted as a new root.
            return await adapter.send(chat_id, content, reply_to=root, metadata=metadata)
        reply = await adapter.send(chat_id, content, reply_to=root, metadata=metadata)
        return reply if reply.success else None
