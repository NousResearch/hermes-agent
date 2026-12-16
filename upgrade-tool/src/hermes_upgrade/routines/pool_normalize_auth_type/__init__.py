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
            Deviation(
                "A03",
                "Stop a member on a stored value of an unsupported type; keep its committed raw heal.",
                "Where the tagged opener raises it stops the same way; where it would tolerate the value,"
                " a stop is conservative and a rollback of the release pair is never acceptable.",
                "docs/catalogue/credentials.md#auth-normalize-envelope",
            ),
        ),
    ),
)
