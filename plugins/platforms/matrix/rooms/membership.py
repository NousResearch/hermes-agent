"""Who is in a Matrix room; importing this module does not require mautrix."""
from __future__ import annotations

import logging
from contextlib import suppress
from typing import Any, Optional

logger = logging.getLogger("plugins.platforms.matrix.adapter")


async def room_member_count(client: Any, room_id: str) -> Optional[int]:
    """state_store first (cached), then a direct joined_members API query."""
    state_store = getattr(client, "state_store", None) if client else None
    if state_store:
        with suppress(Exception):
            members = await state_store.get_members(room_id)
            if members is not None:
                return len(members)
    if client is not None and hasattr(client, "joined_members"):
        with suppress(Exception):
            resp = await client.joined_members(room_id)
            if getattr(resp, "members", None) is not None:
                return len(resp.members)
    return None


async def is_joined_member(client: Any, room_id: str, user_id: str) -> bool:
    """Whether the homeserver lists *user_id* as joined to *room_id*. False when it cannot be read,
    e.g. the bot is not in that room. Asks the server, not the state store: the store holds only
    what this process synced. The whole list, not the one member event: mautrix writes what it reads
    into the store, and a room stored with a single member would count as a DM."""
    if client is None:
        return False
    try:
        return user_id in await client.get_joined_members(room_id)
    except Exception:
        logger.debug("Matrix: could not read the members of %s", room_id, exc_info=True)
        return False
