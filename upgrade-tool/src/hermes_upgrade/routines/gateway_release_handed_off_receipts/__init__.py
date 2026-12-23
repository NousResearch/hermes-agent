from hermes_upgrade.passes.api import Variant

from . import since_0_22_6 as initial
from . import since_0_23_1 as yuanbao
from . import since_0_23_3 as labels
from . import since_0_23_6 as retired
from .release import unresolved_lane_receipts

ROUTINE = initial.ROUTINE
VARIANTS = (
    Variant(ROUTINE, initial.SINCE, initial.pending, run=initial.run),
    Variant(ROUTINE, yuanbao.SINCE, yuanbao.pending, run=yuanbao.run),
    Variant(ROUTINE, labels.SINCE, labels.pending, run=labels.run),
    Variant(ROUTINE, retired.SINCE, retired.pending, run=retired.run),
)

__all__ = ["ROUTINE", "VARIANTS", "unresolved_lane_receipts"]
