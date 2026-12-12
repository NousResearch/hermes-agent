from hermes_upgrade.passes.api import Deviation, Variant

from . import since_0_21_4 as v0
from . import since_0_23_0 as v1

G11 = Deviation(
    "G11",
    "Leave a failed source unreceipted and report damage.",
    "A non-file, dangling link or unreadable source is not proof of absence.",
    "docs/catalogue/gateway.md#rooms-import-pre-isolation",
)

VARIANTS = (
    Variant(v0.ROUTINE, v0.SINCE, v0.pending, run=v0.run, publishes=True, deviations=(G11,)),
    Variant(v1.ROUTINE, v1.SINCE, v1.pending, run=v1.run, publishes=True, deviations=(G11,)),
)
