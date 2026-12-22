from hermes_upgrade.passes.pool_open_memory import State, Work, mapping, sanitize


# The test runs on the rows the load actually read (v2026.9.21 P:2991-2996): a profile whose
# slice the strict heal emptied reads the root's rows (A:870-894), so those are tested, whatever
# the rank does (P:3043-3051); its changed load is saved to the root by ID (P:857-922) (P4-03a).
# Original: the raw rows the typed opener loaded (own slice, else the healed root fallback).
def loaded(work: Work, state: State) -> list:
    fork = state.extra.fork
    if state.extra.fallback_update_only and fork is not None and not fork.damaged:
        rows = mapping(fork.root.get("credential_pool")).get(work.provider)
        return rows if isinstance(rows, list) else []
    return work.raw_rows


# Copied from hermes-agent v2026.8.13 agent/credential_pool.py:3123-3127; changes: rows as loaded.
def pending(work: Work, state: State) -> bool:
    return any(isinstance(row, dict) and sanitize(row, work.provider) != row for row in loaded(work, state))


# Original: schedule the target disk projection; retain values in RAM for the subsequent upsert.
def run(work: Work, state: State) -> None:
    work.dirty |= pending(work, state)


ROUTINE = "pool-strip-borrowed-secrets"
SINCE = "0.20.0"
