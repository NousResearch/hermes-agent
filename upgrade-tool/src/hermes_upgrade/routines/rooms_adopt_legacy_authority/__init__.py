from hermes_upgrade.passes.api import Variant

from . import offline

ROUTINE = "rooms-adopt-legacy-authority"
VARIANTS = (Variant(ROUTINE, "0.21.0", offline.pending, run=offline.run),)
__all__ = ["ROUTINE", "VARIANTS"]
