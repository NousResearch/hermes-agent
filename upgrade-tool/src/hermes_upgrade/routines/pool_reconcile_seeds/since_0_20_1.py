from hermes_upgrade.passes.pool_open_memory import State, Work, reconcile


# Original: dry-run the same source reconciliation without clock or UUID allocation.
def pending(work: Work, state: State) -> bool:
    return not work.is_custom and reconcile(work, state, apply=False)


# Original: the release takes only this source branch; shared upsert is pass-local.
def run(work: Work, state: State) -> None:
    if not work.is_custom:
        work.dirty |= reconcile(work, state, apply=True)


ROUTINE = "pool-reconcile-seeds"
SINCE = "0.20.1"
