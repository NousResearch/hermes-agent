"""Desktop plugin-root discovery (root scope). See ``desktop_lift_memory``.

Notices D03 and D06 (PASSES.md §4) need an installation-side Desktop failure report. The tagged Desktop
keeps its secret and draft migrations in Electron storage outside the home and writes no such report
into the home (``git grep -n -i -E "(secret|draft|journal).*(report|diagnos|fail)" v1.0.2 --
apps/desktop/electron`` finds no home writer), so both predicates are false.
"""

from hermes_upgrade.engine.api import HomeView
from hermes_upgrade.passes.api import Binding, NoticePredicate
from hermes_upgrade.passes.desktop_lift_memory import invocation, members, open_work, writes
from hermes_upgrade.routines.desktop_lift_profile_plugins import VARIANTS as VARIANTS

__all__ = ["BINDING", "NOTICES", "VARIANTS"]


# Original: no installation-side Desktop report exists to select a home.
def _no_report(home: HomeView) -> bool:
    return False


BINDING = Binding(open_work, members=members, writes=writes, invocation=invocation)
NOTICES = {
    "home-layout-desktop-secret": NoticePredicate(applies=_no_report),
    "home-layout-desktop-drafts": NoticePredicate(applies=_no_report),
}
