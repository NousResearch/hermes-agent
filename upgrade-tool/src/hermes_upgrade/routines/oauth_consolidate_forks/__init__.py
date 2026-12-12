"""Registered fork consolidation variants."""

from hermes_upgrade.passes.api import Deviation, Variant

from . import since_0_21_1 as entry
from .since_0_21_1 import SINGLE_USE, project, publish, rows

__all__ = ["SINGLE_USE", "VARIANTS", "project", "publish", "rows"]

VARIANTS = (
    Variant(
        "oauth-consolidate-forks",
        "0.21.1",
        entry.pending,
        run=entry.run,
        deviations=(
            Deviation(
                "A08",
                "Require source-era evidence for broad inference of shared lineage.",
                "Unrelated sign-ins can have no account claims or matching token material.",
                "docs/catalogue/credentials.md#oauth-consolidate-forks",
            ),
        ),
    ),
    Variant("oauth-consolidate-forks", "0.21.2", entry.pending, run=entry.run),
)
