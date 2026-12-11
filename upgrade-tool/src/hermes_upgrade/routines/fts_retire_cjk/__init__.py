"""fts-retire-cjk variants in data order."""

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
                "F06",
                "Refuse occupied trash destinations",
                "Never overwrite prior recovery data",
                "state-fts.md F06",
            ),
        ),
    ),
)
