from hermes_upgrade.passes.api import Variant

from . import since_0_21_5

ROUTINE = since_0_21_5.ROUTINE
VARIANTS = (Variant(ROUTINE, since_0_21_5.SINCE, since_0_21_5.pending, run=since_0_21_5.run),)

__all__ = ["ROUTINE", "VARIANTS"]
