from hermes_upgrade.passes.api import Deviation, Variant

from . import since_0_21_6 as adopt

ROUTINE = adopt.ROUTINE
LINK = Deviation(
    "H10",
    "A dangling link at a destination name is left, its profile file is not moved, and it is reported.",
    "os.rename would replace the link; the overlay never replaces an existing entry by a move.",
    "home-layout.md#models-adopt-profile-ggufs",
)
VARIANTS = (Variant(adopt.ROUTINE, adopt.SINCE, adopt.pending, run=adopt.run, deviations=(LINK,)),)

__all__ = ["ROUTINE", "VARIANTS"]
