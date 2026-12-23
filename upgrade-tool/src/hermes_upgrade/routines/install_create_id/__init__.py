from hermes_upgrade.passes.api import Variant

from . import since_0_20_4

ROUTINE = since_0_20_4.ROUTINE
VARIANTS = (Variant(ROUTINE, since_0_20_4.SINCE, since_0_20_4.pending, run=since_0_20_4.run),)

__all__ = ["ROUTINE", "VARIANTS"]
