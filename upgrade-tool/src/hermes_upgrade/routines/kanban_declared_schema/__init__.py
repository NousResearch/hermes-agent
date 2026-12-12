from hermes_upgrade.passes.api import Deviation, Variant

from . import since_0_20_1, since_0_21_1, since_0_21_4, since_1_0_0

_PARTIAL_REINDEX = Deviation(
    "K11", "Discard partial REINDEX changes when the board is still damaged",
    "Do not publish a staged store that failed its integrity recheck; retain its diagnostic backup",
    "kanban.md K11",
)
_PRIVATE_BACKUP = Deviation(
    "K12", "Copy the post-probe image from a private SQLite family",
    "Recover and checkpoint without opening the installation's original store for writing",
    "kanban.md K12",
)

VARIANTS = tuple(
    Variant(
        v.ROUTINE, v.SINCE, v.pending, phases=v.PHASES, publishes=True,
        deviations=(_PARTIAL_REINDEX, _PRIVATE_BACKUP),
    )
    for v in (since_0_20_1, since_0_21_1, since_0_21_4, since_1_0_0)
)
