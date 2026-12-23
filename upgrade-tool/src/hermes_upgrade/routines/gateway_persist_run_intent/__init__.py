from hermes_upgrade.passes.api import Variant

from . import offline

ROUTINE = "gateway-persist-run-intent"
VARIANTS = (Variant(ROUTINE, "0.23.6", offline.pending, run=offline.run),)
__all__ = ["ROUTINE", "VARIANTS"]
