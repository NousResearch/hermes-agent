from hermes_upgrade.passes.api import Variant

from . import since_0_21_0 as first
from . import since_0_22_1 as user_thread
from . import since_0_22_6 as capacity

VARIANTS = tuple(
    Variant(v.ROUTINE, v.SINCE, v.pending, run=v.run, publishes=True) for v in (first, user_thread, capacity)
)
