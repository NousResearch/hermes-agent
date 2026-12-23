from hermes_upgrade.passes.api import Variant

from . import since_0_20_0 as repair

ROUTINE = repair.ROUTINE
VARIANTS = (Variant(ROUTINE, repair.SINCE, repair.pending, run=repair.run),)

__all__ = ["ROUTINE", "VARIANTS"]
