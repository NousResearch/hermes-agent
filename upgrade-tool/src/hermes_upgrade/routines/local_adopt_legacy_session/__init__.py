from hermes_upgrade.passes.api import Variant

from . import offline

ROUTINE = "local-adopt-legacy-session"
VARIANTS = tuple(Variant(ROUTINE, since, offline.pending, run=offline.run) for since in (
    "0.22.1", "0.22.3", "0.22.6", "0.23.1", "0.23.2", "1.0.0", "1.0.1",
))

__all__ = ["ROUTINE", "VARIANTS"]
