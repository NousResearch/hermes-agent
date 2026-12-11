"""state-rung-33 variants in data order."""

from hermes_upgrade.passes.api import Deviation, Variant

from . import since_0_23_1

VARIANTS = (
    Variant(
        since_0_23_1.ROUTINE,
        since_0_23_1.SINCE,
        since_0_23_1.pending,
        run=since_0_23_1.run,
        deviations=(
            Deviation(
                "S11",
                "Keep non-object delegate JSON; withhold stamp",
                "Preserve ambiguous metadata",
                "state-schema.md S11",
            ),
        ),
    ),
)
