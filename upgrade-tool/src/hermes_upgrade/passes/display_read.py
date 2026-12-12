"""Leave slot reconciliation to a writable compacted-history read.

Prefilling the index changes the next append's slot even before that read
(v2026.9.11:hermes_state_common.py:565-575; v1.0.2:persistence/sqlite/_schema_ddl.py:634-644).
"""

from hermes_upgrade.passes.api import Binding, Group
from hermes_upgrade.passes.display_read_memory import open_work
from hermes_upgrade.passes.plan import PLANS
from hermes_upgrade.routines.messages_display_slots import VARIANTS as DISPLAY

VARIANTS = DISPLAY
_SLOT = "messages-display-slots"
_SOURCES = {
    "0.21.2": "v2026.9.11:hermes_state_messages.py:710-742",
    "0.21.4": "v2026.9.21:hermes_state_messages.py:828-871",
    "0.21.6": "v0.21.6:hermes_state_messages.py:1225-1277",
    "0.22.3": "v0.22.3:hermes_state_messages.py:1171-1226",
    "0.23.6": "v0.23.6:persistence/sqlite/conversation/_store/messages.py:1192-1270",
    "1.0.0": "v1.0.0:persistence/sqlite/conversation/_store/messages.py:1213-1279",
}
_TARGETS = {
    target: slots["display-read"][0].since for target, slots in PLANS.items() if "display-read" in slots
}
BINDING = Binding(
    open_work,
    groups={
        target: (Group(_SLOT, _SLOT, "autocommit", _SOURCES[since]),) for target, since in _TARGETS.items()
    },
)
