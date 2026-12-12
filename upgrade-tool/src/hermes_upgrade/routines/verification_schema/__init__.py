from hermes_upgrade.passes.api import Variant

from . import offline

ROUTINE = "verification-schema"
VARIANTS = tuple(Variant(ROUTINE, since, offline.pending, run=offline.run)
                 for since in ("0.20.0", "0.21.2", "0.23.2"))
__all__ = ["ROUTINE", "VARIANTS"]
