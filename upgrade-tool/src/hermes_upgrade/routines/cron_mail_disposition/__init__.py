"""Report unreadable pending mail; disposition needs a scheduler invocation."""

from hermes_upgrade.passes.api import Variant
from hermes_upgrade.passes.mail_drain_memory import Record, State


# Original: identify J17 without running housekeeping.
def pending(record: Record, state: State) -> bool:
    return record.damaged


# Original: read-only J17 diagnostic; never copy payload or parser error text to the report.
def report(record: Record, state: State) -> None:
    state.stop("J17", f"{state.key}: unreadable record or unorderable queue")


# The live gates are v2026.9.21:cron/scheduler_tick.py:33-54,
# v0.22.1:cron/scheduler_tick.py:75-89,114-125 and v1.0.2:cron/scheduler_tick.py:118-133.
VARIANTS = tuple(
    Variant("cron-mail-disposition", version, pending, report)
    for version in ("0.21.4", "0.21.6", "0.22.1", "1.0.0")
)
