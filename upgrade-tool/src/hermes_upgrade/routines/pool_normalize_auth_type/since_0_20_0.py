from hermes_upgrade.passes.pool_open_memory import State, Work, auth_type, stage_diagnostic


# Copied from hermes-agent v2026.8.13 agent/credential_pool.py:3128-3144; changes: owned rows only.
def pending(work: Work, state: State) -> bool:
    return state.extra.damage or any(
        auth_type(work.provider, row) != row.get("auth_type", "api_key") for row in work.raw_rows
    )


# Original: project type before disk-boundary sanitization.
def run(work: Work, state: State) -> None:
    if state.extra.damage:
        if state.extra.diagnostic:
            stage_diagnostic(state)
        state.stop("A03", "Credential store could not be opened safely; pool changes withheld.")
    work.dirty |= pending(work, state)
    for row in work.rows:
        row["auth_type"] = auth_type(work.provider, row)


ROUTINE = "pool-normalize-auth-type"
SINCE = "0.20.0"
