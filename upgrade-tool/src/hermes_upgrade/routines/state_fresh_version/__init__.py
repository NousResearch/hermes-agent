"""state-fresh-version variants in data order."""

from functools import partial

from hermes_upgrade.passes.api import Variant
from hermes_upgrade.routines.floor_open import fresh as floor_fresh
from hermes_upgrade.routines.floor_open import fresh_26, fresh_26_with_provenance, fresh_pending
from hermes_upgrade.routines.state_ladder import fresh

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
    Variant(
        since_0_23_1.ROUTINE, "0.23.6", since_0_23_1.pending, run=partial(fresh, stamp=34), publishes=True
    ),
    Variant(
        since_0_23_1.ROUTINE, "1.0.0", since_0_23_1.pending, run=partial(fresh, stamp=35), publishes=True
    ),
)

VARIANTS = (
    Variant("state-fresh-version", "0.20.0", fresh_pending, run=floor_fresh, publishes=True),
    Variant("state-fresh-version", "0.20.2", fresh_pending, run=fresh_26, publishes=True),
    Variant("state-fresh-version", "0.21.0", fresh_pending, run=fresh_26_with_provenance, publishes=True),
    *VARIANTS,
)
