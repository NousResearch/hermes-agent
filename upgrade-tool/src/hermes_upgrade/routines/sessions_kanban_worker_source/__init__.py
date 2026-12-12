from hermes_upgrade.passes.api import Variant

from . import offline

ROUTINE = "sessions-kanban-worker-source"
VARIANTS = tuple(Variant(ROUTINE, since, offline.pending, run=offline.run) for since in ("0.20.0", "0.21.6"))
__all__ = ["ROUTINE", "VARIANTS"]
