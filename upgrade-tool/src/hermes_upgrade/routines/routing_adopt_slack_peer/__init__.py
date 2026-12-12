from hermes_upgrade.passes.api import Variant

from . import offline

ROUTINE = "routing-adopt-slack-peer"
VARIANTS = tuple(Variant(ROUTINE, since, offline.pending, run=offline.run)
                 for since in ("0.20.0", "0.21.4", "0.23.3"))
__all__ = ["ROUTINE", "VARIANTS"]
