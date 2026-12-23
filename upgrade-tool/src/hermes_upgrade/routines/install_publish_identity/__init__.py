from hermes_upgrade.passes.api import Deviation, Variant

from . import since_0_21_0, since_0_21_1, since_0_21_3, since_0_21_4, since_0_21_6

ROUTINE = since_0_21_0.ROUTINE
# v2026.9.14 utils.py:154-168 resolves links even when the destination does not exist.
_DANGLING = Deviation(
    "H22-dangling",
    "Report a dangling install_id instead of creating the missing link target",
    "The destination of a broken link need not belong to this installation",
    "docs/catalogue/home-layout.md:421",
)
VARIANTS = (
    Variant(ROUTINE, since_0_21_0.SINCE, since_0_21_0.pending, run=since_0_21_0.run),
    Variant(ROUTINE, since_0_21_1.SINCE, since_0_21_1.pending, run=since_0_21_1.run),
    Variant(
        ROUTINE, since_0_21_3.SINCE, since_0_21_3.pending, run=since_0_21_3.run,
        deviations=(_DANGLING,),
    ),
    Variant(
        ROUTINE, since_0_21_4.SINCE, since_0_21_4.pending, run=since_0_21_4.run,
        deviations=(_DANGLING,),
    ),
    Variant(
        ROUTINE, since_0_21_6.SINCE, since_0_21_6.pending, run=since_0_21_6.run,
        deviations=(_DANGLING,),
    ),
)

__all__ = ["ROUTINE", "VARIANTS"]
