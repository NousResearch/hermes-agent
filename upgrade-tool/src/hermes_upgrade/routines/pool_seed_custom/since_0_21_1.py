from dataclasses import replace

from hermes_upgrade.passes.pool_open_memory import State, Work, reconcile


# Original: probe the target's candidate lookup without mutating the pass memory.
def pending(work: Work, state: State) -> bool:
    probe = replace(state, extra=replace(state.extra, custom_candidates=True))
    return work.is_custom and reconcile(work, probe, apply=False, fingerprint_rotation=True)


# Original: retain the candidate lookup for the following prune slot.
def run(work: Work, state: State) -> None:
    state.extra.custom_candidates = True
    if work.is_custom:
        work.dirty |= reconcile(work, state, apply=True, fingerprint_rotation=True)


ROUTINE = "pool-seed-custom"
SINCE = "0.21.1"
