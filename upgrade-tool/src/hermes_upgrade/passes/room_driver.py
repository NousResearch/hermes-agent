"""Class (c): declare driver tables and widen the task CHECK in existing placements.

| Target | Opener, validation, and migration |
| --- | --- |
| 0.21.0 | v2026.8.31:gateway/hosted_room_driver.py:310-473 |
| 0.22.7 | v0.22.7:gateway/hosted_room_driver.py:231-315 |
| 1.0.2 | v1.0.2:persistence/sqlite/gateway/hosted_room_driver.py:136-226 |

Task access and the driver's readiness and validation read these declarations
at the target and at 1.0.2. No live lease, task transition or new file is made.
"""

from functools import partial

from hermes_upgrade import git_tag
from hermes_upgrade.lib.writers import since
from hermes_upgrade.passes.api import Binding, Group, Settings
from hermes_upgrade.passes.plan import PLANS
from hermes_upgrade.passes.room_existing_memory import members, open_work, sidecars
from hermes_upgrade.routines import rooms_driver_schema

VARIANTS = rooms_driver_schema.VARIANTS


def _source(target: str) -> str:
    if target == "0.21.0":
        return "v2026.8.31:gateway/hosted_room_driver.py:447-473"
    if since(target, "0.23.3"):
        return f"{git_tag(target)}:persistence/sqlite/gateway/_hosted_store.py:60-76,134-141"
    return f"{git_tag(target)}:gateway/hosted_rooms_common.py:114-139"


BINDING = Binding(
    open_work,
    members=partial(members, component="hosted_room_driver_tasks"),
    writes=sidecars,
    groups={t: (Group(slots[0].name, slots[-1].name, "autocommit", _source(t)),)
            for t, plan in PLANS.items() if (slots := plan.get("room-driver"))},
    settings={t: Settings(True, _source(t)) for t, plan in PLANS.items() if "room-driver" in plan},
)
