from hermes_upgrade.passes.api import Deviation, Variant

from . import since_0_22_6 as early
from . import since_0_23_0 as late

G11 = Deviation(
    "G11",
    "Require the forward-import receipt before fencing; use the literal overlay source.",
    "An opener failure or URI metacharacter does not prove a different source was empty.",
    "docs/catalogue/gateway.md#rooms-handoff-standalone",
)
G13 = Deviation(
    "G13",
    "Never rebind a room to a replacement installation identity.",
    "A former installation cannot be reconstructed from a room or fence name.",
    "docs/catalogue/gateway.md#rooms-handoff-standalone",
)

VARIANTS = (
    Variant(
        early.ROUTINE,
        early.SINCE,
        early.pending,
        phases={"start": early.transfer, "ready": early.transfer},
        publishes=True,
        deviations=(G11, G13),
    ),
    Variant(
        late.ROUTINE,
        late.SINCE,
        late.pending,
        phases={"start": late.transfer, "ready": late.transfer},
        publishes=True,
        deviations=(G11, G13),
    ),
)
