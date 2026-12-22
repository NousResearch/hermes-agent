from hermes_upgrade.passes.api import Variant

from . import since_0_20_1, since_0_21_1, since_0_21_4

VARIANTS = tuple(
    Variant(v.ROUTINE, v.SINCE, v.pending, run=v.run, publishes=True)
    for v in (since_0_20_1, since_0_21_1, since_0_21_4)
)
