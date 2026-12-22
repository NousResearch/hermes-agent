from dataclasses import replace

from hermes_upgrade.passes.pool_open_memory import State, Work, manual, stop_damaged

# Copied from hermes-agent v2026.8.3 agent/credential_pool.py:2303-2334 (unchanged through
# v2026.9.24 P:2445-2451); changes: a lookup function.
RANK = {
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


# Original: the source rank of a seeded Anthropic row; unknown sources sort last together.
def rank_of(source: object) -> int:
    return RANK.get(source, len(RANK)) if isinstance(source, str) else len(RANK)


# Separate read-only projection; missing dry-run IDs identify original row slots.
# Copied from hermes-agent v2026.8.3 agent/credential_pool.py:2303-2334; changes: return replacements.
def replacements(work: Work) -> list[tuple[int, dict]]:
    if work.provider != "anthropic":
        return []
    rows = list(enumerate(work.rows))
    manuals = sorted(
        (item for item in rows if manual(item[1]["source"])), key=lambda item: item[1]["priority"]
    )
    seeds = sorted(
        (item for item in rows if not manual(item[1]["source"])),
        key=lambda item: (RANK.get(item[1]["source"], len(RANK)), item[1]["priority"], item[1]["label"]),
    )
    index = {row.get("id", (i,)): i for i, row in rows}
    return [
        (index[row.get("id", (i,))], {**row, "priority": priority})
        for priority, (i, row) in enumerate([*manuals, *seeds])
        if row["priority"] != priority
    ]


# The tagged pool is constructed after every load, saved or not, and its constructor sorts the
# entries by priority (v2026.8.13 P:633-636; v2026.9.7 P:919-922; v2026.9.21 P:982-985; the
# save path sorts first, v2026.9.21 P:3045-3051). Incomparable stored priorities (an integer
# and a string, or None) raise out of load_pool after the raw heal has committed (P4-04 (a)).
# Original: the sort the constructor performs, as a predicate.
def sortable(rows: list[dict]) -> bool:
    try:
        sorted(rows, key=lambda row: row["priority"])
    except TypeError:
        return False
    return True


# Original: probe for a rank change without reordering raw rows, or a load that cannot complete.
def pending(work: Work, state: State) -> bool:
    return bool(replacements(work)) or not sortable(work.rows)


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
            state.stop("A30", "Duplicate Anthropic credential IDs prevent stable priority normalization.")
    for i, row in updates:
        work.rows[i] = row
        work.dirty = True
    if not sortable(work.rows):
        stop_damaged(state)  # No typed save; the committed raw heal stays (N3).


ROUTINE = "pool-normalize-priorities"
SINCE = "0.20.0"
