"""state-rung-30 variants in data order."""

from hermes_upgrade.passes.api import Variant

from . import since_0_21_2

VARIANTS = (
    Variant(
        since_0_21_2.ROUTINE,
        since_0_21_2.SINCE,
        since_0_21_2.pending,
        run=since_0_21_2.run,
        convergence="coordinated",
        requires=("state-version-advance",),
    ),
)
