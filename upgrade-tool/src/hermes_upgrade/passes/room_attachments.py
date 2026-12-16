"""Class (c): convert an existing attachment family to the tagged columns and indexes.

| Target | Tagged attachment initializer |
| --- | --- |
| 0.22.1 | v0.22.1:gateway/hosted_room_attachments.py:328-330,354-414 |
| 0.23.2 | v0.23.2:gateway/hosted_room_attachments.py:355-415 |
| 1.0.2 | v1.0.2:persistence/sqlite/gateway/hosted_room_attachments.py:57-122,406-425 |

Readers that see the converted metadata: the target's attachment queries and catalog search on
catalog_name, viewer grants on viewer_access, the expiry/room-state/event index scans; at 1.0.2 a
read-only handle refuses tables without both columns (hosted_room_attachments.py:395-404).
Only a placement whose attachment family already exists is converted (EAGER.md); the first
upload creates it otherwise. Not done: the private attachment directory, committed-reference
reconciliation, prune/TTL and blob verification (separate transactions with clock and file inputs).
"""

from hermes_upgrade import git_tag
from hermes_upgrade.lib.writers import since
from hermes_upgrade.passes.api import Binding, Group, Settings
from hermes_upgrade.passes.plan import PLANS
from hermes_upgrade.passes.room_attachments_memory import members, open_work
from hermes_upgrade.passes.room_existing_memory import sidecars
from hermes_upgrade.routines import rooms_attachment_schema

VARIANTS = rooms_attachment_schema.VARIANTS


def _source(target: str) -> str:
    if since(target, "0.23.3"):
        return f"{git_tag(target)}:persistence/sqlite/gateway/_hosted_store.py:143-160"
    lines = "328-330" if target == "0.22.1" else "329-331"
    return f"{git_tag(target)}:gateway/hosted_room_attachments.py:{lines}"


def _connection(target: str) -> str:
    if since(target, "0.23.3"):
        return f"{git_tag(target)}:persistence/sqlite/gateway/_hosted_store.py:71-76"
    lines = "416-428" if target == "0.22.1" else "417-429"
    return f"{git_tag(target)}:gateway/hosted_room_attachments.py:{lines}"


BINDING = Binding(
    open_work,
    members=members,
    writes=sidecars,
    groups={t: (Group(slots[0].name, slots[-1].name, "atomic", _source(t)),)
            for t, plan in PLANS.items() if (slots := plan.get("room-attachments"))},
    settings={t: Settings(True, _connection(t)) for t, plan in PLANS.items() if "room-attachments" in plan},
)
