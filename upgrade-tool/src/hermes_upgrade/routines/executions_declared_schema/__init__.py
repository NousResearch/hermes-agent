"""Release-specific execution and incident schema declarations."""

from hermes_upgrade.passes.api import Variant
from hermes_upgrade.passes.executions_open_memory import READONLY_COPY

from . import since_0_20_0 as floor
from . import since_0_20_6 as incident
from . import since_0_21_1 as handoff
from . import since_0_21_2 as outcome
from . import since_0_21_4 as alerted
from . import since_0_21_6 as progress
from . import since_0_22_6 as widened

VARIANTS = tuple(
    Variant(item.ROUTINE, item.SINCE, item.PENDING, phases=item.PHASES, deviations=(READONLY_COPY,))
    for item in (floor, incident, handoff, outcome, alerted, progress, widened)
)
