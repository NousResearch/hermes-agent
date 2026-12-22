from hermes_upgrade.passes.pool_open_memory import State, Work, reconcile


# Original: the binding supplies post-heal effective singleton evidence.
def pending(work: Work, state: State) -> bool:
    return not work.is_custom and reconcile(work, state, apply=False, fingerprint_rotation=True)


# Original: upsert determinable sources without allocating an owner for inherited rows.
def run(work: Work, state: State) -> None:
    if not work.is_custom:
        work.dirty |= reconcile(work, state, apply=True, fingerprint_rotation=True)


ROUTINE = "pool-reconcile-seeds"
SINCE = "0.21.1"
