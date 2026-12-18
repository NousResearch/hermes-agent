from hermes_upgrade.passes.api import Variant
from hermes_upgrade.passes.left_core_memory import OFFLINE, SPLIT, reported, unreadable

from . import (
    since_0_21_6,
    since_0_21_7,
    since_0_22_0,
    since_0_22_5,
    since_0_22_6,
    since_0_23_1,
    since_0_23_5,
    since_0_23_6,
    since_1_0_0,
)

VARIANTS = tuple(
    Variant(
        m.ROUTINE,
        m.SINCE,
        unreadable(m.pending),
        run=reported(m.run),
        publishes=True,
        deviations=(OFFLINE, SPLIT) if "camofox" in m.ROWS else (OFFLINE,),
    )
    for m in (
        since_0_21_6,
        since_0_21_7,
        since_0_22_0,
        since_0_22_5,
        since_0_22_6,
        since_0_23_1,
        since_0_23_5,
        since_0_23_6,
        since_1_0_0,
    )
)
