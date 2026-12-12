from hermes_upgrade.passes.pool_open_memory import State, Work, sanitize


# Copied from hermes-agent v2026.8.13 agent/credential_pool.py:3123-3127; changes: owned rows only.
def pending(work: Work, state: State) -> bool:
    return any(sanitize(row, work.provider) != row for row in work.raw_rows)


# Original: schedule the target disk projection; retain values in RAM for the subsequent upsert.
def run(work: Work, state: State) -> None:
    work.dirty |= pending(work, state)


ROUTINE = "pool-strip-borrowed-secrets"
SINCE = "0.20.0"
