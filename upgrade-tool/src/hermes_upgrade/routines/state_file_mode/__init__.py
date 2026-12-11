"""state-file-mode variants in data order."""

from hermes_upgrade.passes.api import Variant

from . import since_0_21_3

VARIANTS = (
    Variant(
        since_0_21_3.ROUTINE,
        since_0_21_3.SINCE,
        since_0_21_3.pending,
        phases={"before": since_0_21_3.run_before, "sidecars": since_0_21_3.run_sidecars},
    ),
)
