"""Leave policy synchronization to the selected live room."""

from hermes_upgrade.passes.api import Binding, Group
from hermes_upgrade.passes.plan import PLANS
from hermes_upgrade.passes.room_replay_memory import members, open_work
from hermes_upgrade.routines.rooms_policy_replay import VARIANTS

__all__ = ["BINDING", "VARIANTS"]

ROUTINE = "rooms-policy-replay"
BINDING = Binding(
    open_work,
    members=members,
    groups={
        target: (
            Group(
                ROUTINE,
                ROUTINE,
                "autocommit",
                "v2026.8.31:gateway/hosted_room_policy_checkpoint.py:523-527; "
                "v1.0.2:persistence/sqlite/gateway/hosted_room_policy.py:431-478",
            ),
        )
        for target, passes in PLANS.items()
        if "room-replay" in passes
    },
)
