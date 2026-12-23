from hermes_upgrade.passes.api import Deviation, Variant

from . import since_0_22_3 as initial
from . import since_0_22_6 as selected
from . import since_0_23_1 as moved
from . import since_0_23_3 as typed
from . import since_0_23_6 as guarded

ROUTINE = initial.ROUTINE
_G18 = Deviation(
    "G18",
    "All receipts of one start are adopted in the slot's single transaction; a statement failure in a "
    "later receipt also undoes the adoptions of the earlier ones and the member stops",
    "The release commits one transaction per receipt and then fails the start; a routine issues no "
    "transaction control (docs/ROUTINES.md section 4 item 5), and the next Hermes start repeats the "
    "adoptions that were undone",
    "docs/catalogue/gateway.md#local-adopt-untracked-compression (step 3; Left for Hermes G18)",
)
VARIANTS = (
    Variant(ROUTINE, initial.SINCE, initial.pending, run=initial.run, deviations=(_G18,)),
    Variant(ROUTINE, selected.SINCE, selected.pending, run=selected.run, deviations=(_G18,)),
    Variant(ROUTINE, moved.SINCE, moved.pending, run=moved.run, deviations=(_G18,)),
    Variant(ROUTINE, typed.SINCE, typed.pending, run=typed.run, deviations=(_G18,)),
    Variant(ROUTINE, guarded.SINCE, guarded.pending, run=guarded.run, deviations=(_G18,)),
)

__all__ = ["ROUTINE", "VARIANTS"]
