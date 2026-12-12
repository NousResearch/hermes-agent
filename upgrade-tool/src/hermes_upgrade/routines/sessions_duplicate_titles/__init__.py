"""sessions-duplicate-titles variants in data order."""

from hermes_upgrade.passes.api import Variant

from . import since_0_20_0, since_0_21_6

VARIANTS = (
    Variant(
        since_0_20_0.ROUTINE, since_0_20_0.SINCE, since_0_20_0.pending,
        run=since_0_20_0.run, convergence="coordinated", requires=("state-title-unique/retry",),
    ),
    Variant(
        since_0_21_6.ROUTINE,
        since_0_21_6.SINCE,
        since_0_21_6.pending,
        run=since_0_21_6.run,
        convergence="coordinated",
        requires=("state-title-unique/retry",),
    ),
)
