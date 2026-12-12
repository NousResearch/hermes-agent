from hermes_upgrade.passes.api import Variant

from . import offline

ROUTINE = "sessions-project-root"
VARIANTS = tuple(Variant(ROUTINE, since, offline.pending, run=offline.run) for since in ("0.20.1", "0.21.3"))
__all__ = ["ROUTINE", "VARIANTS"]
