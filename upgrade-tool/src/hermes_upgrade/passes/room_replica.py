"""Class (c): fixed replica declarations, never a remote page or replica row.

| Target | Tagged first touch |
| --- | --- |
| 0.21.0 | v2026.8.31:gateway/hosted_room_replicas.py:62-102 |
| 0.22.7 | v0.22.7:gateway/hosted_room_replicas.py:37-62 |
| 1.0.2 | v1.0.2:persistence/sqlite/gateway/hosted_room_replicas.py:50-72,123-129 |

The target's replica transaction and final REPLICA_STEP see the converted
layout. Only existing physical hosted-room files admit this declaration.
"""

from functools import partial

from hermes_upgrade import git_tag
from hermes_upgrade.lib.writers import since
from hermes_upgrade.passes.api import Binding, Group
from hermes_upgrade.passes.plan import PLANS
from hermes_upgrade.passes.room_existing_memory import members, open_work, sidecars
from hermes_upgrade.routines import rooms_replica_schema

VARIANTS = rooms_replica_schema.VARIANTS


def _groups(target: str, slot: str) -> tuple[Group, ...]:
    if since(target, "0.23.3"):
        source = f"{git_tag(target)}:persistence/sqlite/gateway/_hosted_store.py:60-69"
        return (Group(slot, slot, "atomic", source),)
    source = ("v2026.8.31:gateway/hosted_room_replicas.py:96-102" if target == "0.21.0"
              else f"{git_tag(target)}:gateway/hosted_room_replicas.py:54-62")
    return (Group(slot, slot, "autocommit", source),)


BINDING = Binding(
    open_work,
    members=partial(members, component="hosted_room_replicas"),
    writes=sidecars,
    groups={t: _groups(t, slots[0].name) for t, plan in PLANS.items() if (slots := plan.get("room-replica"))},
)
