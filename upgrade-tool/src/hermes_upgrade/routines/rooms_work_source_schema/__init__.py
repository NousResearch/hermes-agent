from hermes_upgrade.passes.api import Variant

from . import since_0_22_1 as early
from . import since_1_0_1 as final

VARIANTS = (
    Variant(early.ROUTINE, early.SINCE, early.pending, run=early.run, publishes=True,
            convergence="coordinated", requires=("rooms-work-pending-schema",)),
    Variant(final.ROUTINE, final.SINCE, final.pending, run=final.run, publishes=True,
            convergence="coordinated", requires=("rooms-work-authority-v3",)),
)
