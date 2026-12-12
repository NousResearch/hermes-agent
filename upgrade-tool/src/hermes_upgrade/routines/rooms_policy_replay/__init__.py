from hermes_upgrade.passes.api import Deviation, Variant

from . import since_0_21_0 as v0
from . import since_0_21_1 as v1
from . import since_0_22_1 as v2
from . import since_0_22_6 as v3
from . import since_0_22_7 as v4
from . import since_0_23_0 as v5
from . import since_0_23_1 as v6

ROUTINE = "rooms-policy-replay"
G15 = Deviation(
    "G15",
    "Report a stalled or invalid projection without inventing log entries.",
    "A damaged cursor is not proof of missing history; preserve each committed page.",
    "docs/catalogue/gateway.md#rooms-policy-replay",
)
VARIANTS = (
    Variant(ROUTINE, v0.SINCE, v0.needs, run=v0.apply, publishes=True, deviations=(G15,)),
    Variant(ROUTINE, v1.SINCE, v1.needs, run=v1.apply, publishes=True, deviations=(G15,)),
    Variant(ROUTINE, v2.SINCE, v2.needs, run=v2.apply, publishes=True, deviations=(G15,)),
    Variant(ROUTINE, v3.SINCE, v3.needs, run=v3.apply, publishes=True, deviations=(G15,)),
    Variant(ROUTINE, v4.SINCE, v4.needs, run=v4.apply, publishes=True, deviations=(G15,)),
    Variant(ROUTINE, v5.SINCE, v5.needs, run=v5.apply, publishes=True, deviations=(G15,)),
    Variant(ROUTINE, v6.SINCE, v6.needs, run=v6.apply, publishes=True, deviations=(G15,)),
)
