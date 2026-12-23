from hermes_upgrade.passes.api import Variant

from . import since_0_23_6 as first

ROUTINE = first.ROUTINE
VARIANTS = (Variant(ROUTINE, first.SINCE, first.pending, run=first.run),)

__all__ = ["ROUTINE", "VARIANTS"]
