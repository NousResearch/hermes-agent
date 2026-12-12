"""Registered fork consolidation variants."""

from hermes_upgrade.passes.api import Deviation, Variant

from . import since_0_21_1 as entry
from .since_0_21_1 import SINGLE_USE, identity, oauth, project, publish, rows, same_file, singleton_row, visit

__all__ = [
    "SINGLE_USE", "VARIANTS", "identity", "oauth", "project", "publish", "rows", "same_file", "singleton_row",
    "visit",
]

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
    # v2026.9.21 auth_oauth_grants.py:387-395 changes only the clean cache signature (A07).
    Variant("oauth-consolidate-forks", "0.21.4", entry.pending, run=entry.run),
)
