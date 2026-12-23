from hermes_upgrade.passes.api import Deviation, Variant

from . import since_0_20_4 as utf8
from . import since_0_21_6 as sig

ROUTINE = utf8.ROUTINE
NAME = utf8.NAME
LINK = Deviation(
    "H17",
    "A dangling destination link whose target lies outside the home (or cannot be resolved) is "
    "left and reported; one leading inside the home is written through as the release writes.",
    "Owner ruling C3 = A (2026-12-16): the release's write_text follows the link wherever it leads; "
    "the tool writes only inside the home.",
    "home-layout.md#achievements-relocate-state",
)
VARIANTS = tuple(Variant(m.ROUTINE, m.SINCE, m.pending, run=m.run, deviations=(LINK,)) for m in (utf8, sig))

__all__ = ["NAME", "ROUTINE", "VARIANTS"]
