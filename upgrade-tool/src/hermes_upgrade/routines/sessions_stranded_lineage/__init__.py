from hermes_upgrade.passes.api import Variant

from . import offline

ROUTINE = "sessions-stranded-lineage"
VARIANTS = tuple(Variant(ROUTINE, since, offline.pending, run=offline.run) for since in (
    "0.20.6", "0.21.1", "0.21.2", "0.21.6", "0.22.3", "0.23.6", "1.0.0", "1.0.1",
))

__all__ = ["ROUTINE", "VARIANTS"]
