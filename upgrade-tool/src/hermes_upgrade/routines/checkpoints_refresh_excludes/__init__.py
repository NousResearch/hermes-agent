from hermes_upgrade.passes.api import Deviation, Variant

from . import since_0_23_0 as refresh

ROUTINE = refresh.ROUTINE
UNREPRODUCIBLE = Deviation(
    "checkpoints-refresh-excludes",
    "A dangling excludes link leading out of the home is left and reported.",
    "The tool writes only inside the home.",
    "home-layout.md#checkpoints-refresh-excludes",
)
VARIANTS = (
    Variant(refresh.ROUTINE, refresh.SINCE, refresh.pending, run=refresh.run, deviations=(UNREPRODUCIBLE,)),
)

__all__ = ["ROUTINE", "VARIANTS"]
