"""Registered pool-normalize-priorities variants."""

from hermes_upgrade.passes.api import Deviation, Variant

from . import since_0_20_0 as entry
from .since_0_20_0 import rank_of

__all__ = ["VARIANTS", "rank_of"]

VARIANTS = (
    Variant(
        entry.ROUTINE,
        entry.SINCE,
        entry.pending,
        run=entry.run,
        deviations=(
            Deviation(
                "A30",
                "Leave a duplicate-ID Anthropic slice unchanged when ranking cannot settle.",
                "Repeated publication can overwrite an owned credential row.",
                "docs/catalogue/credentials.md#pool-normalize-priorities",
            ),
        ),
    ),
)
