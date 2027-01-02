"""Group chat counts for the daily install snapshot (``hermes.install.snapshot``).

A gateway keeps the group chats it hosts in its profile's ``state.db``; a standalone ``hermes serve``
keeps its own in the root ``shared-state.db`` until the root profile's gateway takes them over. Each
profile's snapshot counts its gateway's group chats and the root profile's also counts the standalone
ones not yet handed over, so each group chat is counted once. The stores are only read: a missing one
reads zero and is never created, and one that cannot be read leaves the fields out rather than
reporting a false zero. Only four bucketed counts leave the machine; never a room id, name, member,
link target or message text.
"""

from __future__ import annotations

import logging
import time

from hermes_cli.config_backend import ConfigBackendUnavailable

logger = logging.getLogger(__name__)

# The contract builds the closed dimension sets from these names (``SIZE_BUCKETS`` each).
GROUP_CHAT_SNAPSHOT_FIELDS = (
    "group_chat_count_bucket", "group_chat_active_7d_count_bucket",
    "group_chat_created_7d_count_bucket", "group_chat_peer_count_bucket",
)
_WINDOW_SECONDS = 7 * 24 * 3600


def group_chat_snapshot_fields() -> dict[str, str]:
    """Bucketed group chat counts for this profile's snapshot; ``{}`` when a store cannot be read
    (the snapshot then keeps its pre-group-chat shape)."""
    try:
        from gateway.hosted_rooms import default_db_path
        from hermes_constants import get_hermes_home
        from persistence_assembly import open_persistence_reader

        from .shared_metrics_contract import size_bucket

        home = get_hermes_home()
        since = time.time() - _WINDOW_SECONDS
        # The home, not its state.db path: a state.db symlinked elsewhere keeps shared-state.db beside the home.
        with open_persistence_reader(home, patience_s=1, record_init_error=False) as reader:
            profile = reader.hosted_rooms.group_chat_rooms(placement="profile", since=since)
            rooms = {room.room_id: room for room in profile.rooms}
            # The root profile also counts the standalone backend's. A home is the root only when it is one both as
            # given and resolved, so a symlink to a profile, or a symlinked profiles/ folder, never makes a profile root.
            if all(default_db_path(path).parent == path for path in (home, home.resolve())):
                # An upgraded install holds old rooms in both stores; the standalone copy (live, disbanded,
                # or pruned to a retired id) wins until the gateway takes it over (and fences it), so each
                # group chat is counted once.
                standalone = reader.hosted_rooms.group_chat_rooms(placement="shared", since=since)
                rooms.update((room.room_id, room) for room in standalone.rooms)
                for room_id in standalone.retired_ids:
                    rooms.pop(room_id, None)
        live = [(room.active_since, room.created_since, room.linked) for room in rooms.values() if not room.disbanded]
        counts = [len(live), *(sum(flags[i] for flags in live) for i in range(3))]
        return {field: size_bucket(n) for field, n in zip(GROUP_CHAT_SNAPSHOT_FIELDS, counts, strict=True)}
    except (Exception, ConfigBackendUnavailable):  # never cost the rest of the snapshot (a config outage is a SystemExit)
        logger.debug("group chat counts unavailable for the install snapshot", exc_info=True)
        return {}
