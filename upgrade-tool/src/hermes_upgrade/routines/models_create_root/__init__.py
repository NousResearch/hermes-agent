from hermes_upgrade.passes.api import Variant

from . import since_0_21_1 as root

ROUTINE = root.ROUTINE
VARIANTS = (Variant(root.ROUTINE, root.SINCE, root.pending, run=root.run),)

__all__ = ["ROUTINE", "VARIANTS"]
