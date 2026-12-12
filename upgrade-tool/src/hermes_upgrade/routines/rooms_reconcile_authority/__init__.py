from hermes_upgrade.passes.api import Variant

from . import connection as connection
from . import since_0_21_0 as v0
from . import since_0_21_2 as v1
from . import since_0_22_1 as v2
from . import since_0_22_7 as v3
from . import since_0_23_1 as v4

VARIANTS = (
    Variant(v0.ROUTINE, v0.SINCE, v0.pending, run=v0.run, publishes=True),
    Variant(v1.ROUTINE, v1.SINCE, v1.pending, run=v1.run, publishes=True),
    Variant(v2.ROUTINE, v2.SINCE, v2.pending, run=v2.run, publishes=True),
    Variant(v3.ROUTINE, v3.SINCE, v3.pending, run=v3.run, publishes=True),
    Variant(v4.ROUTINE, v4.SINCE, v4.pending, run=v4.run, publishes=True),
)
