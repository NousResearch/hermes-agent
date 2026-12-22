from hermes_upgrade.passes.pool_open_memory import State, Work, reconcile


# Original: the target source view includes numbered and persisted dotenv names.
def pending(work: Work, state: State) -> bool:
    return not work.is_custom and reconcile(work, state, apply=False, fingerprint_rotation=True)


# Original: use the same release-scoped sources for probe and upsert.
def run(work: Work, state: State) -> None:
    if not work.is_custom:
        work.dirty |= reconcile(work, state, apply=True, fingerprint_rotation=True)


ROUTINE = "pool-reconcile-seeds"
SINCE = "0.21.4"
