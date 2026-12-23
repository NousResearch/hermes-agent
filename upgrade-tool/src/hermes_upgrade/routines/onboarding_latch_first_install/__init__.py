from hermes_upgrade.passes.api import Variant

from . import since_0_22_0, since_0_22_5, since_0_23_6, since_1_0_1

ROUTINE = since_0_22_0.ROUTINE
VARIANTS = tuple(
    Variant(ROUTINE, v.SINCE, v.pending, run=v.run, publishes=True)
    for v in (since_0_22_0, since_0_22_5, since_0_23_6, since_1_0_1)
)

__all__ = ["ROUTINE", "VARIANTS"]
