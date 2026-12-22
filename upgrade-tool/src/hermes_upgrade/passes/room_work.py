"""Class (c): bring an existing hosted work-record family to the tagged layout and guards.

| Target | Tagged work storage initializer |
| --- | --- |
| 0.22.1 | v0.22.1:gateway/hosted_room_work_storage.py:11-149,240-247 |
| 1.0.0 | v1.0.0:persistence/sqlite/gateway/_hosted_work.py:46-188 |
| 1.0.1 | v1.0.1:persistence/sqlite/gateway/_hosted_work.py:46-164,204-210 |

Readers that see the converted family: the target's work capture, delivery preparation and
stored-record validation (producer-scoped keys, budget, immutability and authority-transition
guards); at 1.0.1/1.0.2 the source-only budget body and the v3 authority trigger, under which a later
authority change marks only source rows historical and leaves pending rows as they are.
Only a placement whose work family already exists is converted (EAGER.md); a capture creates it
otherwise. No capture, delivery, acknowledgement or authority change is performed. 1.0.1/1.0.2 never
create, upgrade or delete the pending table or its triggers.
"""

from hermes_upgrade import git_tag
from hermes_upgrade.lib.writers import since
from hermes_upgrade.passes.api import Binding, Group, Settings
from hermes_upgrade.passes.plan import PLANS
from hermes_upgrade.passes.room_existing_memory import sidecars
from hermes_upgrade.passes.room_work_memory import members, open_work
from hermes_upgrade.routines import (
    rooms_work_authority_v3,
    rooms_work_pending_schema,
    rooms_work_source_schema,
)

VARIANTS = (*rooms_work_source_schema.VARIANTS, *rooms_work_pending_schema.VARIANTS,
            *rooms_work_authority_v3.VARIANTS)


def _source(target: str) -> str:
    if since(target, "0.23.3"):
        return f"{git_tag(target)}:persistence/sqlite/gateway/_hosted_work.py:46-56"
    return f"{git_tag(target)}:gateway/hosted_room_work_storage.py:11-27"


def _connection(target: str) -> str:
    if since(target, "0.23.3"):
        return f"{git_tag(target)}:persistence/sqlite/gateway/_hosted_store.py:71-76"
    return f"{git_tag(target)}:gateway/hosted_rooms_common.py:114-139"


BINDING = Binding(
    open_work,
    members=members,
    writes=sidecars,
    # Final capture catches outside the initializer rollback unit. Its pass helper
    # owns that transaction so a failed standalone use commits no SQLite header change.
    groups={t: (Group(slots[0].name, slots[-1].name,
                      "autocommit" if since(t, "1.0.1") else "atomic", _source(t)),)
            for t, plan in PLANS.items() if (slots := plan.get("room-work"))},
    settings={t: Settings(True, _connection(t)) for t, plan in PLANS.items() if "room-work" in plan},
)
