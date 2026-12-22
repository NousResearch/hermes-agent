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
# and the homes once, root first. Edges are only the dependencies the tag acts on: row ID and
# token material, a block or Anthropic singleton with its home's rows, borrower write-through
# seeds on root rows of the same source, stored or introduced by the root's own seed this round
# (unless every writer applies one payload from data no visit changes), a borrower's seedless or
# seeded borrowed-root save on a root row whose ID, token material or OAuth kind it can change
# while another profile's strict match reads it (disk-safe projection, adoption then strip, seed
# upsert; derived by replaying the borrower's own load on the stored image), the stored root
# rows one root seed upserts or deduplicates, and root reseeds with OAuth material. A borrower
# is a profile whose strict heal can empty its slice in some order; a profile with a row no
# reachable root material matches never borrows, writes no root row, and every order trial
# carries that row. A borrowed-root save that changes only what no match reads (priorities, labels,
# status, fingerprints), or a row no other profile matches, is no edge. An API-key or OAuth
# row of any source with none of these edges (a seeded OAuth reference no profile row matches
# included) joins nothing: the heal pairs rows by ID or token material only. The component
# stays coarser than the interactions (the whole provider slice) where a provider block or
# Anthropic singleton, 0.21.1 broad matching or an unusual auth type is present; rows of
# different IDs that share token material are joined even when both match by ID. These widen a
# hold; they never publish an unproved order.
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
