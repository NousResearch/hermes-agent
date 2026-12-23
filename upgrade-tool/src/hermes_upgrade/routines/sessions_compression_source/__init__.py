from hermes_upgrade.passes.api import Variant

from . import since_0_22_3 as first
from . import since_0_23_6 as guarded

ROUTINE = first.ROUTINE
VARIANTS = (
    Variant(ROUTINE, first.SINCE, first.pending, run=first.run),
    Variant(ROUTINE, guarded.SINCE, guarded.pending, run=guarded.run),
)

__all__ = ["ROUTINE", "VARIANTS"]
