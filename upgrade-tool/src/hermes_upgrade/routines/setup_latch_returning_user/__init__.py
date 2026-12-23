from hermes_upgrade.passes.api import Variant

from . import since_0_21_6

ROUTINE = since_0_21_6.ROUTINE
VARIANTS = (Variant(ROUTINE, since_0_21_6.SINCE, since_0_21_6.pending, run=since_0_21_6.run),)

__all__ = ["ROUTINE", "VARIANTS"]
