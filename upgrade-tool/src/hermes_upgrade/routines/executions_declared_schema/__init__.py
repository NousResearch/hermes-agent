"""Release-specific execution and incident schema declarations."""

from hermes_upgrade.passes.api import Variant
from hermes_upgrade.passes.executions_open_memory import PREEXISTING_DAMAGE, READONLY_COPY, State

from . import since_0_20_0 as floor
from . import since_0_20_6 as incident
from . import since_0_21_1 as handoff
from . import since_0_21_2 as outcome
from . import since_0_21_4 as alerted
from . import since_0_21_6 as progress
from . import since_0_22_6 as widened


# Original: stop before executing the first tagged statement on a damaged original.
def _guard_base(base):
    # Original: convert the pre-write probe result into a member-local report.
    def run(db, state: State) -> None:
        if state.extra.damage:
            state.stop("executions-open", f"{state.key}: {state.extra.damage}")
        base(db, state)

    return run


VARIANTS = tuple(
    Variant(
        item.ROUTINE,
        item.SINCE,
        item.PENDING,
        phases=item.PHASES | {"base": _guard_base(item.PHASES["base"])},
        deviations=(READONLY_COPY, PREEXISTING_DAMAGE),
    )
    for item in (floor, incident, handoff, outcome, alerted, progress, widened)
)
