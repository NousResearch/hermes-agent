"""Class (c): fixed policy checkpoint declarations in existing hosted placements.

| Target | Tagged checkpoint preparation |
| --- | --- |
| 0.21.0 | v2026.8.31:gateway/hosted_room_policy_checkpoint.py:43-134 |
| 0.22.1 | v0.22.1:gateway/hosted_room_policy_checkpoint.py:24-58,111-126 |
| 0.22.6 | v0.22.6:gateway/hosted_room_policy_checkpoint.py:30-64,116-132 |
| 1.0.2 | v1.0.2:persistence/sqlite/gateway/hosted_room_policy.py:42-109,404-430 |

Readers that now see the declarations: the target's checkpoint snapshot/sync and room-replay
(`room_replay_memory.ready`), and at 1.0.2 `SQLiteHostedRoomPolicyRepository._prepare` and its
snapshot. From 0.22.6 the capacity singleton receives the release constant 64 (the direct
constructor's default and the floor of every caller's budget) through the tagged MAX upsert;
a larger configured budget is a caller input (EAGER.md, G14) and is never guessed. No new file,
journal setup, room, cursor or projection row.
"""

from functools import partial

from hermes_upgrade import git_tag
from hermes_upgrade.lib.writers import since
from hermes_upgrade.passes.api import Binding, Group
from hermes_upgrade.passes.plan import PLANS
from hermes_upgrade.passes.room_existing_memory import members, open_work, sidecars
from hermes_upgrade.routines import rooms_policy_schema

VARIANTS = rooms_policy_schema.VARIANTS


# Constructor lines per tag (legacy sqlite3: each CREATE commits by itself; the upsert's
# implicit transaction ends at `with`).
_CONSTRUCTOR = {"0.22.1": "111-115", "0.22.6": "116-130", "0.23.0": "118-132", "0.23.2": "145-159"}


def _source(target: str) -> str:
    if target == "0.21.0":
        return "v2026.8.31:gateway/hosted_room_policy_checkpoint.py:56-58"
    if since(target, "0.23.3"):
        return f"{git_tag(target)}:persistence/sqlite/gateway/_hosted_store.py:143-170"
    lines = "106-110"
    for first, span in _CONSTRUCTOR.items():
        if since(target, first):
            lines = span
    return f"{git_tag(target)}:gateway/hosted_room_policy_checkpoint.py:{lines}"


BINDING = Binding(
    open_work,
    members=partial(members, component="hosted_room_policy_cursors"),
    writes=sidecars,
    groups={t: (Group(slots[0].name, slots[-1].name, "autocommit", _source(t)),)
            for t, plan in PLANS.items() if (slots := plan.get("room-policy"))},
)
