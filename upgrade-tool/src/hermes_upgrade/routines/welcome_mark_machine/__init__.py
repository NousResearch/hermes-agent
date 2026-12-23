from hermes_upgrade.passes.api import Variant

from . import since_0_22_0

ROUTINE = since_0_22_0.ROUTINE
VARIANTS = (Variant(ROUTINE, since_0_22_0.SINCE, since_0_22_0.pending, run=since_0_22_0.run),)

__all__ = ["ROUTINE", "VARIANTS"]
