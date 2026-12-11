"""fts-stamp-layout variants in data order."""

from hermes_upgrade.passes.api import Deviation, Variant

from . import since_0_22_3

VARIANTS = (
    Variant(
        since_0_22_3.ROUTINE,
        since_0_22_3.SINCE,
        since_0_22_3.pending,
        phases={"initial": since_0_22_3.run_initial, "reprobe": since_0_22_3.run_reprobe},
        publishes=True,
        deviations=(
            Deviation(
                "F04",
                "Preserve newer layout stamps",
                "Avoid downgrading later evidence",
                "state-fts.md fts-stamp-layout",
            ),
        ),
    ),
)
