"""fts-finish-rebuild variants in data order."""

from hermes_upgrade.passes.api import Deviation, Variant
from hermes_upgrade.routines.floor_search import finish, finish_pending

from . import since_0_21_4, since_0_22_6

__all__ = ["RUNG_30_TRIGRAM", "VARIANTS"]

RUNG_30_TRIGRAM = Deviation(
    "F07", "Skip trigram chunk insertion when this open's rung 30 already rebuilt trigram.",
    "Draining the claimed worker offline must not insert duplicate postings; retain the terminal sweep.",
    "state-fts.md §3 fts-finish-rebuild",
)

VARIANTS = (
    Variant(
        since_0_21_4.ROUTINE, since_0_21_4.SINCE, since_0_21_4.pending, run=since_0_21_4.run, publishes=True,
        deviations=(Deviation(
            "F06", "Hold on persistent or malformed progress instead of retrying indefinitely.",
            "The staged store has no competing process to make progress.",
            "state-fts.md §3 fts-finish-rebuild",
        ), RUNG_30_TRIGRAM),
    ),
    Variant(
        since_0_22_6.ROUTINE, since_0_22_6.SINCE, since_0_22_6.pending, run=since_0_22_6.run, publishes=True,
        deviations=(RUNG_30_TRIGRAM,),
    ),
)

VARIANTS = (
    Variant("fts-finish-rebuild", "0.20.0", finish_pending, run=finish),
    *VARIANTS,
)
