"""fts-align-word-source variants in data order."""

from hermes_upgrade.passes.api import Variant

from . import since_0_21_4, since_0_22_3, since_0_23_3

VARIANTS = (
    Variant(
        since_0_21_4.ROUTINE, since_0_21_4.SINCE, since_0_21_4.pending,
        run=since_0_21_4.run,
    ),
    Variant(since_0_22_3.ROUTINE, since_0_22_3.SINCE, since_0_22_3.pending, run=since_0_22_3.run),
    Variant(since_0_22_3.ROUTINE, "0.23.3", since_0_23_3.pending, run=since_0_23_3.run),
)
