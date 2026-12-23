from hermes_upgrade.passes.api import Variant

from . import since_0_20_0 as old
from . import since_0_21_0 as new

ROUTINE = old.ROUTINE
VARIANTS = (
    Variant(ROUTINE, old.SINCE, old.pending, run=old.run),
    Variant(ROUTINE, new.SINCE, new.pending, run=new.run),
)

__all__ = ["ROUTINE", "VARIANTS"]
