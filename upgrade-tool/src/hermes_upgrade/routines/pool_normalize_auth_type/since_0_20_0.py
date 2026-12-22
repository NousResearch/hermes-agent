from hermes_upgrade.passes.pool_open_memory import State, Work, auth_type, stage_diagnostic, stop_damaged


# A profile loading the root's rows does not count their type normalization as a change
# (v2026.8.13 P:3136-3142; v2026.9.21 P:3000-3011).
# Copied from hermes-agent v2026.8.13 agent/credential_pool.py:3128-3144; changes: owned rows only.
def pending(work: Work, state: State) -> bool:
    if state.extra.damage:
        return True
    return not state.extra.borrowed_copy and any(
        auth_type(work.provider, row) != row.get("auth_type", "api_key") for row in work.raw_rows
    )


# Original: project type before disk-boundary sanitization.
def run(work: Work, state: State) -> None:
    if state.extra.damage:
        if state.extra.diagnostic:
            stage_diagnostic(state)
        stop_damaged(state)
    work.dirty |= pending(work, state)
    for row in work.rows:
        row["auth_type"] = auth_type(work.provider, row)


ROUTINE = "pool-normalize-auth-type"
SINCE = "0.20.0"
