from hermes_upgrade.passes.api import Variant

from . import offline

ROUTINE = "gateway-create-directory"
VARIANTS = (Variant(ROUTINE, "0.20.0", offline.pending, run=offline.run),)
__all__ = ["ROUTINE", "VARIANTS"]
