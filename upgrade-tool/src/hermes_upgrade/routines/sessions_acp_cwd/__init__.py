from hermes_upgrade.passes.api import Variant

from . import since_0_21_4 as acp

ROUTINE = acp.ROUTINE
VARIANTS = (Variant(ROUTINE, acp.SINCE, acp.pending, run=acp.run),)

__all__ = ["ROUTINE", "VARIANTS"]
