from dataclasses import replace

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


# Original: compare the row multiset modulo the one field this routine can change.
def without_priority(row: dict) -> dict:
    return {key: value for key, value in row.items() if key != "priority"}


# Original: apply the same indexed rank replacements as the tagged opener.
def run(work: Work, state: State) -> None:
    updates = replacements(work)
    ids = [row.get("id", (i,)) for i, row in enumerate(work.rows)]
    if updates and len(set(ids)) != len(ids):
        trial = work.rows.copy()
        for i, row in updates:
            trial[i] = row
        ordered = sorted(trial, key=lambda row: row["priority"])
        originals = list(map(without_priority, work.rows))
        losing = False
        for row in map(without_priority, trial):
            if row not in originals:
                losing = True
                break
            originals.remove(row)
        if losing or replacements(replace(work, rows=ordered)):
            state.stop("A13", "Duplicate Anthropic credential IDs prevent stable priority normalization.")
    for i, row in updates:
        work.rows[i] = row
        work.dirty = True


ROUTINE = "pool-normalize-priorities"
SINCE = "0.20.0"
