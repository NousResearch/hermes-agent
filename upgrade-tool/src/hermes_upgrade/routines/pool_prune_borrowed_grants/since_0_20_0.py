from hermes_upgrade.passes.pool_open_memory import State, Work, borrowed, manual, sources


# Caller: v2026.8.13 agent/credential_pool.py:3146-3168.
# Copied from hermes-agent v2026.8.13 agent/credential_pool.py:3007-3039; changes: retain unknown A10 sources.
def retained(work: Work, state: State) -> list[dict]:
    seeds, protected, deleted = sources(work, state)
    keep = {seed["source"] for seed in seeds} | protected
    return [
        row
        for row in work.rows
        if row.get("source") not in deleted
        and (
            manual(row.get("source"))
            or row.get("source") in keep
            or (
                not work.is_custom
                if str(row.get("source") or "").startswith("env:")
                else not (borrowed(row.get("source"), work.provider) or row.get("source") == "hermes_pkce")
            )
        )
    ]


# Original: read-only projection of releases' pruning result.
def pending(work: Work, state: State) -> bool:
    return len(retained(work, state)) != len(work.rows)


# Original: remove only the rows identified by the tagged filter.
def run(work: Work, state: State) -> None:
    rows = retained(work, state)
    work.dirty |= len(rows) != len(work.rows)
    work.rows[:] = rows


ROUTINE = "pool-prune-borrowed-grants"
SINCE = "0.20.0"
