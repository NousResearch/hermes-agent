"""fts-narrow-update-triggers variants in data order."""

from hermes_upgrade.passes.api import Variant
from hermes_upgrade.routines.floor_search import narrow, narrow_pending

from . import since_0_21_4, since_0_23_1

VARIANTS = (Variant(since_0_23_1.ROUTINE, since_0_23_1.SINCE, since_0_23_1.pending, run=since_0_23_1.run),)
VARIANTS = (
    Variant(since_0_21_4.ROUTINE, since_0_21_4.SINCE, since_0_21_4.pending, run=since_0_21_4.run),
    *VARIANTS,
)

VARIANTS = (
    Variant("fts-narrow-update-triggers", "0.20.0", narrow_pending, run=narrow),
    Variant("fts-narrow-update-triggers", "0.21.1", narrow_pending, run=narrow),
    Variant("fts-narrow-update-triggers", "0.21.2", narrow_pending, run=narrow),
    *VARIANTS,
)
