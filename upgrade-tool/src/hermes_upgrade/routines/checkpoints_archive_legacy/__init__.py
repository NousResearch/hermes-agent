from hermes_upgrade.passes.api import Deviation, Variant

from . import since_0_20_0 as process_home
from . import since_0_21_3 as routed_home

ROUTINE = process_home.ROUTINE
UNSAFE = Deviation(
    "H16",
    "A child whose name the archive already holds, or on another filesystem, is left and reported.",
    "shutil.move would nest into or overwrite that member, or copy then delete across devices.",
    "home-layout.md#checkpoints-archive-legacy",
)
VARIANTS = tuple(
    Variant(m.ROUTINE, m.SINCE, m.pending, run=m.run, deviations=(UNSAFE,))
    for m in (process_home, routed_home)
)

__all__ = ["ROUTINE", "VARIANTS"]
