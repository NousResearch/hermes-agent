from hermes_upgrade.passes.api import Variant

from . import offline

ROUTINE = "multiplex-persist-default"
VARIANTS = tuple(Variant(ROUTINE, since, offline.pending, run=offline.run) for since in ("0.21.5", "0.23.4"))
__all__ = ["ROUTINE", "VARIANTS"]
