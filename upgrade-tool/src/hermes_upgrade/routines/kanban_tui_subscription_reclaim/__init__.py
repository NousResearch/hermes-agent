from hermes_upgrade.passes.api import Variant

from . import since_0_23_1, since_0_23_6

VARIANTS = tuple(Variant(v.ROUTINE, v.SINCE, v.pending, run=v.run) for v in (since_0_23_1, since_0_23_6))
