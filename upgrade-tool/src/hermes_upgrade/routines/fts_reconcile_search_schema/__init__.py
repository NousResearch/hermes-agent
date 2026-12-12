"""fts-reconcile-search-schema variants in data order."""

from hermes_upgrade.passes.api import Deviation, Variant

from . import since_0_21_4
from .since_0_21_4 import prepare

__all__ = ("VARIANTS", "prepare")

VARIANTS = (
    Variant(
        since_0_21_4.ROUTINE,
        since_0_21_4.SINCE,
        since_0_21_4.pending,
        phases={"detach": since_0_21_4.run_detach, "ensure": since_0_21_4.run_ensure},
        deviations=(
            Deviation(
                "F04",
                "Preserve unknown index families",
                "Unknown collisions cannot be safely rebuilt",
                "state-fts.md F04",
            ),
        ),
    ),
)
