"""Registered pool-prune-borrowed-grants variants."""

from hermes_upgrade.passes.api import Deviation, Variant

from . import since_0_20_0 as entry

VARIANTS = (
    Variant(
        entry.ROUTINE,
        entry.SINCE,
        entry.pending,
        run=entry.run,
        deviations=(
            Deviation(
                "A10",
                "Keep disk-safe source references when live backing cannot be decided offline.",
                "Absence of external credentials is not an authoritative negative lookup.",
                "docs/catalogue/credentials.md#pool-reconcile-seeds",
            ),
        ),
    ),
)
