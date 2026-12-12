"""fts-reconcile-search-schema variants in data order."""

from functools import partial

from hermes_upgrade.passes.api import Deviation, Variant
from hermes_upgrade.routines.floor_search import detach, ensure, search_pending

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

VARIANTS = (
    Variant(
        "fts-reconcile-search-schema", "0.20.1", search_pending, phases={"detach": detach, "ensure": ensure},
    ),
    Variant(
        "fts-reconcile-search-schema", "0.20.6", search_pending,
        phases={"detach": detach, "ensure": partial(ensure, enabled_gap_only=True)},
    ),
    Variant(
        "fts-reconcile-search-schema", "0.21.0", search_pending,
        phases={"detach": detach, "ensure": partial(ensure, enabled_gap_only=True, probe_trigram=True)},
    ),
    Variant(
        "fts-reconcile-search-schema", "0.21.1", search_pending,
        phases={"detach": detach, "ensure": partial(ensure, enabled_gap_only=True, probe_trigram=True)},
    ),

    *VARIANTS,
)
