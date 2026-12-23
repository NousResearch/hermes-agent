from hermes_upgrade.passes.api import Deviation, Variant

from . import since_0_21_2 as profiles
from . import since_0_23_4 as unsandboxed

ROUTINE = profiles.ROUTINE
CONFLICT = Deviation(
    "D11",
    "A plugin id that several profiles offer and the app root lacks moves from none of them; reported.",
    "The release moves the copy of the first profile the OS lists; that order is not recoverable offline.",
    "home-layout.md#desktop-lift-profile-plugins",
)
VARIANTS = tuple(
    Variant(m.ROUTINE, m.SINCE, m.pending, run=m.run, deviations=(CONFLICT,)) for m in (profiles, unsandboxed)
)

__all__ = ["ROUTINE", "VARIANTS"]
