from hermes_upgrade.passes.pool_open_memory import State, Work, manual


# Separate read-only projection; missing dry-run IDs identify original row slots.
# Copied from hermes-agent v2026.8.3 agent/credential_pool.py:2303-2334; changes: return replacements.
def replacements(work: Work) -> list[tuple[int, dict]]:
    if work.provider != "anthropic":
        return []
    rank = {
        name: i
        for i, name in enumerate(
            (
                "env:ANTHROPIC_TOKEN",
                "env:CLAUDE_CODE_OAUTH_TOKEN",
                "hermes_pkce",
                "claude_code",
                "env:ANTHROPIC_API_KEY",
            )
        )
    }
    rows = list(enumerate(work.rows))
    manuals = sorted(
        (item for item in rows if manual(item[1]["source"])), key=lambda item: item[1]["priority"]
    )
    seeds = sorted(
        (item for item in rows if not manual(item[1]["source"])),
        key=lambda item: (rank.get(item[1]["source"], len(rank)), item[1]["priority"], item[1]["label"]),
    )
    index = {row.get("id", (i,)): i for i, row in rows}
    return [
        (index[row.get("id", (i,))], {**row, "priority": priority})
        for priority, (i, row) in enumerate([*manuals, *seeds])
        if row["priority"] != priority
    ]


# Original: probe for a rank change without reordering raw rows.
def pending(work: Work, state: State) -> bool:
    return bool(replacements(work))


# Original: apply the same indexed rank replacements as the tagged opener.
def run(work: Work, state: State) -> None:
    for i, row in replacements(work):
        work.rows[i] = row
        work.dirty = True


ROUTINE = "pool-normalize-priorities"
SINCE = "0.20.0"
