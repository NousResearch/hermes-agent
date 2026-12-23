from hermes_upgrade.passes.api import Variant

from . import offline

ROUTINE = offline.ROUTINE
VARIANTS = (Variant(ROUTINE, offline.SINCE, offline.pending, run=offline.run),)

__all__ = ["ROUTINE", "VARIANTS"]
