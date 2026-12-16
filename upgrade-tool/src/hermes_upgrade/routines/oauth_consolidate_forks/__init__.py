"""Registered fork consolidation variants."""

from hermes_upgrade.passes.api import Deviation, Variant

from . import since_0_21_1 as entry
from .since_0_21_1 import SINGLE_USE, identity, oauth, project, publish, rows, same_file, singleton_row, visit

__all__ = [
    "SINGLE_USE", "VARIANTS", "identity", "oauth", "project", "publish", "rows", "same_file", "singleton_row",
    "visit",
]

# A33: the order of home starts is not stored. pool_open.py proves order independence per
# connected grant component (identical-clone witness, else every once-only order of at most
# five profiles); otherwise it holds that component's cross-home writes and names the provider
# and homes once. Its coupling is deliberately coarse (whole provider slice for anthropic, any
# block/singleton, broad 0.21.1 matching, or any non-manual row).
ORDER_HOLD = Deviation(
    "A33",
    "Hold the cross-home writes of a grant component whose visit order is not proved irrelevant.",
    "Profile start order is not a stored fact; a non-unique one-round result is not determined.",
    "docs/catalogue/credentials.md#pool-reconcile-seeds",
)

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
            ORDER_HOLD,
        ),
    ),
    Variant("oauth-consolidate-forks", "0.21.2", entry.pending, run=entry.run, deviations=(ORDER_HOLD,)),
    # v2026.9.21 auth_oauth_grants.py:387-395 changes only the clean cache signature (A07).
    Variant("oauth-consolidate-forks", "0.21.4", entry.pending, run=entry.run, deviations=(ORDER_HOLD,)),
)
