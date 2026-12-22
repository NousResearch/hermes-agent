from hermes_upgrade.lib.writers import since
from hermes_upgrade.passes.api import Variant

from . import ddl
from . import since_0_21_0 as first
from . import since_0_22_1 as user_thread
from . import since_0_22_6 as capacity

__all__ = ["VARIANTS", "preparation"]

VARIANTS = tuple(
    Variant(v.ROUTINE, v.SINCE, v.pending, run=v.run, publishes=True) for v in (first, user_thread, capacity)
)


# The target's tagged unit: declarations, then from 0.22.6 the capacity upsert.
# Original: shared so room-replay admits and proves the same unit room-policy prepares.
def preparation(target: str) -> tuple[tuple[str, ...], str | None]:
    if since(target, capacity.SINCE):
        return capacity.STATEMENTS, ddl.UPSERT
    if since(target, user_thread.SINCE):
        return user_thread.STATEMENTS, None
    return ddl.FIRST if target == "0.21.0" else ddl.COMPACT, None
