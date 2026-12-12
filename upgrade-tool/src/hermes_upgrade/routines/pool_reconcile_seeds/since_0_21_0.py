from hermes_upgrade.passes.pool_open_memory import State, Work, reconcile


# Original: project available sources without assigning new IDs.
def pending(work: Work, state: State) -> bool:
    return not work.is_custom and reconcile(work, state, apply=False, fingerprint_rotation=True)


# Original: apply the pass-local upsert with the tagged 0.21.0 fingerprint guard.
def run(work: Work, state: State) -> None:
    if not work.is_custom:
        work.dirty |= reconcile(work, state, apply=True, fingerprint_rotation=True)


ROUTINE = "pool-reconcile-seeds"
SINCE = "0.21.0"
