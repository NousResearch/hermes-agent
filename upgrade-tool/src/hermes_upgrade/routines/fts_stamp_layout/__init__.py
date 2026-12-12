"""fts-stamp-layout variants in data order."""

from functools import partial

from hermes_upgrade.passes.api import Deviation, Variant
from hermes_upgrade.routines.floor_search import layout_pending, stamp

from . import since_0_21_4, since_0_22_3

VARIANTS = (
    Variant(
        since_0_21_4.ROUTINE, since_0_21_4.SINCE, since_0_21_4.pending,
        phases={"initial": since_0_21_4.run}, publishes=True,
    ),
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

VARIANTS = (
    Variant("fts-stamp-layout", "0.20.0", layout_pending, phases={"initial": stamp}, publishes=True),
    Variant(
        "fts-stamp-layout", "0.21.1", partial(layout_pending, desired=2),
        phases={"initial": partial(stamp, desired=2)}, publishes=True,
    ),
    *VARIANTS,
)
