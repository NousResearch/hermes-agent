"""messages-uid-backfill variants in data order."""

from hermes_upgrade.passes.api import Variant

from . import since_0_21_6, since_0_22_3

VARIANTS = (
    Variant(
        since_0_21_6.ROUTINE, since_0_21_6.SINCE, since_0_21_6.pending,
        run=since_0_21_6.run, publishes=True,
    ),
    Variant(
        since_0_22_3.ROUTINE, since_0_22_3.SINCE, since_0_22_3.pending, run=since_0_22_3.run, publishes=True
    ),
)
