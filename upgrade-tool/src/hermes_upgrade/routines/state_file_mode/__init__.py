"""state-file-mode variants in data order."""

from hermes_upgrade.passes.api import Variant

from . import since_0_21_3, since_0_23_2
from .since_0_23_2 import refuse_links

__all__ = ("VARIANTS", "refuse_links")

VARIANTS = (
    Variant(
        since_0_21_3.ROUTINE,
        since_0_21_3.SINCE,
        since_0_21_3.pending,
        phases={"before": since_0_21_3.run_before, "sidecars": since_0_21_3.run_sidecars},
    ),
    Variant(
        since_0_21_3.ROUTINE,
        "0.23.2",
        since_0_23_2.pending,
        phases={"before": since_0_23_2.run_before, "sidecars": since_0_23_2.run_sidecars},
    ),
)
