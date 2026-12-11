"""fts-finish-rebuild variants in data order."""

from hermes_upgrade.passes.api import Variant

from . import since_0_22_6

VARIANTS = (
    Variant(
        since_0_22_6.ROUTINE, since_0_22_6.SINCE, since_0_22_6.pending, run=since_0_22_6.run, publishes=True
    ),
)
