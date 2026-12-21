"""state-version-advance variants in data order."""

from functools import partial

from hermes_upgrade.passes.api import Variant
from hermes_upgrade.routines.floor_open import advance_26, advance_26_pending, never_pending, no_work
from hermes_upgrade.routines.state_ladder import advance, advance_pending

from . import since_0_21_1, since_0_21_6, since_0_22_3, since_0_23_1

VARIANTS = (
    Variant(
        since_0_21_1.ROUTINE, since_0_21_1.SINCE, since_0_21_1.pending,
        run=since_0_21_1.run, publishes=True,
    ),
    Variant(
        since_0_21_6.ROUTINE, since_0_21_6.SINCE, since_0_21_6.pending,
        run=since_0_21_6.run, publishes=True,
    ),
    Variant(
        since_0_22_3.ROUTINE, since_0_22_3.SINCE, since_0_22_3.pending, run=since_0_22_3.run, publishes=True
    ),
    Variant(
        since_0_23_1.ROUTINE, since_0_23_1.SINCE, since_0_23_1.pending, run=since_0_23_1.run, publishes=True
    ),
    Variant(since_0_23_1.ROUTINE, "0.23.6", partial(advance_pending, stamp=34),
            run=partial(advance, stamp=34), publishes=True),
    Variant(
        since_0_23_1.ROUTINE, "1.0.0", partial(advance_pending, stamp=35),
        run=partial(advance, stamp=35), publishes=True,
    ),
)

VARIANTS = (
    Variant("state-version-advance", "0.20.0", never_pending, run=no_work, publishes=True),
    Variant("state-version-advance", "0.20.2", advance_26_pending, run=advance_26, publishes=True),
    *VARIANTS,
)
