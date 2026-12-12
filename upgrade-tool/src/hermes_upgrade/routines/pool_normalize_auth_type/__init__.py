"""Registered pool-normalize-auth-type variants."""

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
                "A03",
                "Stop the pool open for invalid auth rather than using the empty load fallback.",
                "An empty fallback does not authorize replacing an existing credential store.",
                "docs/catalogue/credentials.md#auth-normalize-envelope",
            ),
        ),
    ),
)
