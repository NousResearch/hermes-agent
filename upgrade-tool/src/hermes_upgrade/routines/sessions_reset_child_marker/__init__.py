from hermes_upgrade.passes.api import Variant

from . import offline
from .reopen import has_excluded_legacy_edge, stamp_for_reopen

ROUTINE = "sessions-reset-child-marker"
# The generated catalogue has two offline slots. The selected-parent SQL library
# additionally changes its lookup at 0.21.2; the no-write gate does not change.
VARIANTS = tuple(
    Variant(ROUTINE, since, offline.pending, run=offline.run)
    for since in (
        "0.20.1",
        "0.21.4",
    )
)

__all__ = ["ROUTINE", "VARIANTS", "has_excluded_legacy_edge", "stamp_for_reopen"]
