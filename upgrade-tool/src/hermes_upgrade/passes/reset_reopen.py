"""Do not select a parent to reopen offline (the tagged writer always takes one ID)."""

from hermes_upgrade import RELEASES
from hermes_upgrade.passes.api import Binding, Group
from hermes_upgrade.passes.reset_reopen_memory import open_work
from hermes_upgrade.routines.sessions_reset_child_marker import VARIANTS as RESET

VARIANTS = RESET
_SLOT = "sessions-reset-child-marker"


def _source(target: str) -> str:
    n = RELEASES.index(target)
    if n < RELEASES.index("0.21.1"):
        return "v2026.8.13:hermes_state.py:5156-5181"
    if n < RELEASES.index("0.21.2"):
        return "v2026.9.7:hermes_state_sessions.py:449-461"
    if n < RELEASES.index("0.21.4"):
        return "v2026.9.11:hermes_state_sessions.py:449-464"
    if n < RELEASES.index("0.23.3"):
        return "v2026.9.21:hermes_state_sessions.py:481-501"
    return "v0.23.3:persistence/sqlite/conversation/_store/sessions.py:460-483"


BINDING = Binding(
    open_work,
    groups={t: (Group(_SLOT, _SLOT, "autocommit", _source(t)),) for t in RELEASES[1:]},
)
