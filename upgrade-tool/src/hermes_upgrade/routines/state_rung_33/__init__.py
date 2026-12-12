"""state-rung-33 variants in data order."""

from hermes_upgrade.passes.api import Deviation, Variant

from . import since_0_23_1, since_0_23_6

VARIANTS = (
    Variant(
        since_0_23_1.ROUTINE,
        since_0_23_1.SINCE,
        since_0_23_1.pending,
        run=since_0_23_1.run,
    ),
    Variant(
        since_0_23_1.ROUTINE, "0.23.6", since_0_23_6.pending, run=since_0_23_6.run,
        deviations=(Deviation("S11", "Preserve malformed and non-object delegate configuration",
                              "The stamp would close the repair", "state-schema.md S11"),),
    ),
)
